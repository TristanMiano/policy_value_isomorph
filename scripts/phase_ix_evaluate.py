"""Exact whole-game evaluation, vectorized over independent readouts and rewards."""

import numpy as np
import torch
from phase_ix_fit import DEVICE, tensor
from phase_ix_game import solve, starts

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None

if triton is not None:

    @triton.jit
    def _backwards(
        v,
        policy,
        target,
        prize,
        win,
        edges,
        legal,
        terminal,
        ncol: tl.constexpr,
        ntarget: tl.constexpr,
        offset: tl.constexpr,
        rows: tl.constexpr,
        focal: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        loc = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        p = loc % ncol
        b = offset + loc // ncol
        valid = loc < rows * ncol
        ch = tl.program_id(1)
        is_end = tl.load(terminal + b, mask=valid, other=1)
        target_id = tl.load(target + p)
        a = tl.load(policy + b * ncol + p, mask=valid, other=0).to(tl.int32)
        chosen = tl.load(edges + b * 9 + a, mask=valid, other=0)
        av = tl.load(
            v + ((chosen * 6 + focal * 3 + ch) * ncol + p),
            mask=valid & (is_end == 0),
            other=0.0,
        )
        other = 1 - focal
        total = tl.full((BLOCK,), 0, tl.float32)
        count = tl.full((BLOCK,), 0, tl.int32)
        for j in tl.static_range(9):
            use = tl.load(legal + b * 9 + j, mask=valid, other=0)
            child = tl.load(edges + b * 9 + j, mask=valid, other=0)
            total += tl.load(
                v + ((child * 6 + other * 3 + ch) * ncol + p),
                mask=valid & (is_end == 0) & (use != 0),
                other=0.0,
            )
            count += use.to(tl.int32)
        ov = total / tl.maximum(1, count)
        wf = tl.load(win + b, mask=valid, other=0) * (1 - 2 * focal)
        pf = tl.load(
            prize + (b * 2 + focal) * ntarget + target_id,
            mask=valid & (is_end != 0),
            other=0.0,
        )
        po = tl.load(
            prize + (b * 2 + other) * ntarget + target_id,
            mask=valid & (is_end != 0),
            other=0.0,
        )
        tf = tl.where(ch == 0, pf, tl.where(ch == 1, wf > 0, wf == 0))
        to = tl.where(ch == 0, po, tl.where(ch == 1, wf < 0, wf == 0))
        tl.store(
            v + ((b * 6 + focal * 3 + ch) * ncol + p),
            tl.where(is_end != 0, tf, av),
            mask=valid,
        )
        tl.store(
            v + ((b * 6 + other * 3 + ch) * ncol + p),
            tl.where(is_end != 0, to, ov),
            mask=valid,
        )


class Evaluator:
    def __init__(self, g, r, part, common=None):
        self.g = g
        self.r = r
        self.weights = starts(g, part)
        if common is not None:
            w = np.zeros_like(self.weights[1])
            keep = np.isin(g.ids, common)
            for s in range(2):
                ids = keep & (g.ply % 2 == s)
                w[ids, s] = 0.5 / ids.sum()
            self.weights = np.concatenate([self.weights, w[None]])
        self.q, self.opt = solve(g, r)
        _, self.uniform = solve(g, r, random=True)
        self.reference = np.stack(
            [
                np.einsum("rbs,pbs->rp", a, self.weights)
                for a in (self.uniform, self.opt)
            ],
            -1,
        )
        self.prize = tensor(r.transpose(1, 2, 0).copy())
        self.win = tensor(r[0, :, 0], torch.int8)
        self.edges = tensor(g.child, torch.int32)
        self.legal = tensor(g.legal, torch.bool)
        self.end = tensor(g.end, torch.int8)
        self.w = tensor(self.weights.transpose(0, 2, 1).copy())
        self.spans = [
            (int(ids[0]), len(ids))
            for d in range(10)
            if len(ids := np.flatnonzero(g.ply == d))
        ]

    def evaluate(self, policies, targets):
        """Input [player,board], result [player,start population,return/win/draw]."""
        if DEVICE == "cpu" or triton is None:
            return self.cpu(policies.cpu().numpy(), np.asarray(targets))
        n = len(policies)
        g = self.g
        pick = policies.T.to(torch.uint8).contiguous()
        ids = tensor(targets, torch.int32)
        values = torch.empty((len(g.cells), 2, 3, n), device=DEVICE)
        for ply in reversed(range(len(self.spans))):
            off, rows = self.spans[ply]
            _backwards[(triton.cdiv(rows * n, 128), 3)](
                values,
                pick,
                ids,
                self.prize,
                self.win,
                self.edges,
                self.legal,
                self.end,
                n,
                len(self.r),
                off,
                rows,
                ply % 2,
                128,
            )
        return torch.einsum("psb,bscn->npc", self.w, values).cpu().numpy()

    def cpu(self, moves, targets):
        g = self.g
        pay = self.r[targets]
        w = self.r[0, :, 0]
        vals = np.stack(
            [
                pay,
                np.broadcast_to(np.stack([w > 0, w < 0], -1), pay.shape),
                np.broadcast_to((w == 0)[:, None], pay.shape),
            ],
            -1,
        )
        b = np.arange(len(moves))[:, None]
        for d in reversed(range(9)):
            i = np.flatnonzero((g.ply == d) & ~g.end)
            s = d % 2
            selected = g.child[i, moves[:, i]]
            vals[:, i, s] = vals[b, selected, s]
            vals[:, i, 1 - s] = (
                vals[:, g.child[i], 1 - s] * g.legal[i][None, :, :, None]
            ).sum(2) / g.legal[i].sum(1)[None, :, None]
        return np.einsum("pbs,nbsj->npj", self.weights, vals)
