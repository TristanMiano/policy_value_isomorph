"""A scalar value head shared across candidate boards, with a learned stopping auxiliary."""

from copy import deepcopy
from functools import lru_cache
from time import perf_counter

import numpy as np
import torch
from torch import nn

EXTRA = ("line_V", "line_Q", "line_frequency", "line_teacher")


@lru_cache(maxsize=2)
def lines(game):
    h, w, k = (3, 3, 3) if game == "tictactoe" else (6, 7, 4)
    patterns = []
    for r in range(h):
        for c in range(w):
            for dr, dc in ((1, 0), (0, 1), (1, 1), (1, -1)):
                if 0 <= r + (k - 1) * dr < h and 0 <= c + (k - 1) * dc < w:
                    indices = [(r + j * dr, c + j * dc) for j in range(k)]
                    patterns.append(
                        [
                            y * w + x if game == "tictactoe" else x * h + y
                            for y, x in indices
                        ]
                    )
    return np.asarray(patterns), 3 ** np.arange(k)


def features(inputs, game, with_action):
    """One legal placement only. Read the same unlabelled pattern counts on every board."""
    n = len(inputs)
    cells = 9 if game == "tictactoe" else 42
    a = 9 if game == "tictactoe" else 7
    me, other = np.split(inputs[:, : 2 * cells], 2, axis=1)
    me = np.repeat(me, a, axis=0).copy()
    other = np.repeat(other, a, axis=0)
    actions = np.tile(np.arange(a), n)
    if game == "tictactoe":
        put = actions
    else:
        heights = (
            (inputs[:, :cells] + inputs[:, cells : 2 * cells])
            .reshape(n, a, 6)
            .sum(2)
            .astype(int)
        )
        put = actions * 6 + np.minimum(heights.ravel(), 5)
    me[np.arange(n * a), put] = 1 - other[np.arange(n * a), put]
    groups, powers = lines(game)
    pattern = (me + 2 * other).astype(np.int16)[:, groups] @ powers
    bins = 3 ** len(powers)
    hist = np.bincount(
        (pattern + bins * np.arange(n * a)[:, None]).ravel(), minlength=n * a * bins
    ).reshape(n * a, bins)
    parts = [me, other, np.repeat(inputs[:, -1:], a, axis=0), hist / 3]
    if with_action:
        parts.append(np.eye(a)[actions])
    return np.column_stack(parts).reshape(n, a, -1).astype(np.float32)


class Afterstate(nn.Module):
    def __init__(self, game, with_action, seed):
        super().__init__()
        self.game = game
        self.with_action = with_action
        cells, a = (9, 9) if game == "tictactoe" else (42, 7)
        width = cells * 2 + 1 + 3 ** len(lines(game)[1]) + (a if with_action else 0)
        torch.manual_seed(int(seed))
        self.readout = nn.Sequential(
            nn.Linear(width, 64),
            nn.ReLU(),
            nn.Linear(64, 64),
            nn.ReLU(),
            nn.Linear(64, 2),
        )

    def forward(self, x):
        outputs = []
        for batch in torch.split(x, 128):
            xf = features(batch.detach().numpy(), self.game, self.with_action)
            outputs.append(self.readout(torch.from_numpy(xf))[..., 0])
        return torch.cat(outputs)


def train_afterstate(g, method, game, init, tr, va, tr_edges, va_edges):
    start = perf_counter()
    with_action = method in ("line_Q", "line_frequency")
    net = Afterstate(game, with_action, init)
    x = torch.cat(
        [
            torch.from_numpy(features(batch.numpy(), game, with_action))
            for batch in g.x[g.root].split(128)
        ]
    )
    target = {
        "line_V": g.path,
        "line_Q": g.path,
        "line_frequency": g.frequency,
        "line_teacher": g.teacher,
        "line_constant": g.constant,
    }[method]
    stop = (~g.legal[g.child].any(-1)).float()
    tr_mask = (tr_edges if not with_action else g.legal[g.root].numpy()) & np.isin(
        np.arange(len(x)), tr
    )[:, None]
    va_mask = (va_edges if not with_action else g.legal[g.root].numpy()) & np.isin(
        np.arange(len(x)), va
    )[:, None]
    tr_ids = np.flatnonzero(tr_mask.any(1))

    def evaluate(mask):
        i, a = np.where(mask)
        with torch.no_grad():
            pred = net.readout(x[i, a])
            squared = (pred[:, 0] - target[i, a]).square()
            aux = nn.functional.binary_cross_entropy_with_logits(
                pred[:, 1], stop[i, a], reduction="none"
            )
            weight = torch.as_tensor(1 / mask.sum(1)[i])

            def measure(v):
                return float(weight @ v.double() / mask.any(1).sum())

            return measure(squared + 0.1 * aux), measure(squared), measure(aux)

    opt = torch.optim.Adam(net.parameters(), lr=0.002)
    rng = np.random.default_rng(init)
    best = None
    curve = []
    for step in range(1, 801):
        i = rng.choice(tr_ids, 256)
        a = np.where(tr_mask[i], rng.random(tr_mask[i].shape), -1).argmax(1)
        out = net.readout(x[i, a])
        loss = (
            out[:, 0] - target[i, a]
        ).square().mean() + 0.1 * nn.functional.binary_cross_entropy_with_logits(
            out[:, 1], stop[i, a]
        )
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 5)
        opt.step()
        if step in (160, 400, 800):
            val, _, _ = evaluate(va_mask)
            curve.append((step, val))
            if best is None or val < best[0]:
                best = (val, step, deepcopy(net.state_dict()))
    val, best_step, params = best
    net.load_state_dict(params)
    loss, mse, aux = evaluate(tr_mask)
    return net.requires_grad_(False), dict(
        step=best_step,
        training_loss=loss,
        training_value_mse=mse,
        training_stop_loss=aux,
        validation_loss=val,
        curve=curve,
        training_seconds=perf_counter() - start,
        actual_fit_roots=len(tr_ids),
        actual_fit_edges=int(tr_mask.sum()),
        actual_validation_edges=int(va_mask.sum()),
    )
