"""Matched reward-trained encoders and their independent weight archives."""

from __future__ import annotations
import argparse
import json
import os
import numpy as np
import torch
from torch import nn
from phase_ix_game import OUT, graph, rewards, solve, rng

DEVICE = os.getenv("PVI_IX_DEVICE", "cuda" if torch.cuda.is_available() else "cpu")


def tensor(x, dtype=torch.float32):
    return torch.as_tensor(x, device=DEVICE, dtype=dtype)


def seed(*keys):
    return int(rng(*keys).integers(1, 2**31 - 1))


class Bank(nn.Module):
    """Independent neural nets evaluated together. Each starts with the same hidden weights."""

    def __init__(self, n, widths, start):
        super().__init__()
        generator = torch.Generator().manual_seed(start)
        self.w = nn.ParameterList()
        self.b = nn.ParameterList()
        for left, right in zip(widths, widths[1:]):
            w = torch.empty(1, left, right).uniform_(
                -(left**-0.5), left**-0.5, generator=generator
            )
            b = torch.empty(1, 1, right).uniform_(
                -(left**-0.5), left**-0.5, generator=generator
            )
            self.w.append(nn.Parameter(w.expand(n, -1, -1).clone().to(DEVICE)))
            self.b.append(nn.Parameter(b.expand(n, -1, -1).clone().to(DEVICE)))

    def forward(self, x, hidden=False):
        hs = []
        for w, b in zip(self.w, self.b):
            x = torch.baddbmm(b, x.expand(len(w), -1, -1), w)
            if w is not self.w[-1]:
                x = x.relu()
                hs.append(x)
        return hs if hidden else x


def archive(path, model):
    out = {}
    for j, (w, b) in enumerate(zip(model.w, model.b)):
        out[f"w{j}"] = w.detach().cpu().numpy()
        out[f"b{j}"] = b.detach().cpu().numpy()
    tmp = path.with_suffix(".part.npz")
    np.savez_compressed(tmp, **out)
    tmp.replace(path)


def restore(path):
    with np.load(path) as z:
        widths = [z["w0"].shape[1]] + [
            z[f"w{i}"].shape[2] for i in range(len(z.files) // 2)
        ]
        model = Bank(z["w0"].shape[0], widths, 0)
        with torch.no_grad():
            for i, (w, b) in enumerate(zip(model.w, model.b)):
                w.copy_(tensor(z[f"w{i}"]))
                b.copy_(tensor(z[f"b{i}"]))
    return model


def folder(block, k, f, fixed=False):
    return OUT / ("nine" if fixed else "ordinary") / f"b{block:03d}_s{k}_i{f}"


def sourcefit(g, q, part, block, k, f, mode, width=64, steps=640, selected=None):
    """Equal mean squared error per board on legal scores. Choice models learn optimal ties."""
    ids = np.flatnonzero((part == 0) & ~g.end)
    valid = np.flatnonzero((part == 1) & ~g.end)
    n = len(q)
    x = tensor(g.x)[None]
    tgt = tensor(q)
    mask = tensor(g.legal)
    den = mask.sum(1).clamp_min(1)
    choice = (
        (np.abs(q - np.where(g.legal, q, -np.inf).max(2)[:, :, None]) < 1e-9) & g.legal
    ).astype("f")
    choice /= choice.sum(2, keepdims=True).clip(1)
    choice = tensor(choice)
    multi = mode.startswith("shared")
    outputs = {"reconstruct": 10, "joint": 18}.get(mode, 9 * n if multi else 9)
    model = Bank(
        1 if multi or mode == "reconstruct" else n,
        [10, *[width] * 4, outputs],
        seed(block, k, f, 108),
    )
    opt = torch.optim.Adam(
        model.parameters(),
        lr=0.002,
        fused=(DEVICE == "cuda"),
        capturable=(DEVICE == "cuda"),
    )
    draws = rng(block, k, f, 110).choice(ids, (steps, 128))
    batches = torch.as_tensor(draws, device=DEVICE)

    def loss(i, sampled=False):
        z = model(x[:, i])
        m = mask[i]
        if mode == "reconstruct":
            return (z - x[:, i]).square().mean((1, 2))
        if multi:
            z = z[0].reshape(len(i), n, 9).transpose(0, 1)
        pred = z[:, :, -9:]
        mse = (((pred - tgt[:, i]).square() * m).sum(2) / den[i]).mean(1)
        if mode == "shared_matched" and sampled:
            # Each of 16 rewards labels exactly eight of the 128 sampled roots.
            byroot = ((pred - tgt[:, i]).square() * m).sum(2) / den[i]
            j = torch.arange(len(i), device=DEVICE)
            return byroot[j % n, j].mean().reshape(1)
        if mode in ("choice", "joint"):
            logp = z[:, :, :9].masked_fill(m == 0, -1e5).log_softmax(2)
            ce = -(choice[:, i] * logp).sum(2).mean(1)
            return ce if mode == "choice" else ce + mse
        return mse

    history = {}
    dst = folder(block, k, f, g.fixed)
    dst.mkdir(parents=True, exist_ok=True)
    use_graph = DEVICE == "cuda" and os.getenv("PVI_IX_EAGER") != "1"
    captured = None
    for step, i in enumerate(batches, 1):
        if use_graph and step >= 5:
            if captured is None:
                static = i.clone()
                captured = torch.cuda.CUDAGraph()
                opt.zero_grad(set_to_none=True)
                with torch.cuda.graph(captured):
                    loss(static, sampled=True).sum().backward()
                    opt.step()
            static.copy_(i)
            captured.replay()
        else:
            opt.zero_grad(set_to_none=True)
            loss(i, sampled=True).sum().backward()
            opt.step()
        if step in {64, 256, 640, steps}:
            with torch.no_grad():
                history[step] = [
                    loss(tensor(a, torch.long)).cpu().tolist() for a in (ids, valid)
                ]
            if mode == "q" or step == steps:
                archive(dst / f"{mode}{width}_{step}.npz", model)
    (dst / f"{mode}{width}.json").write_text(json.dumps(history))
    return model


def train_slot(block, k, f, fixed=False, extra=False):
    dst = folder(block, k, f, fixed)
    dst.mkdir(exist_ok=True, parents=True)
    g = graph(fixed)
    names, groups, r = rewards(g)
    q, _ = solve(g, r)
    part = g.split(block, k)
    modes = [
        ("q", 64, 1280),
        ("reconstruct", 64, 640),
        ("shared", 64, 640),
        ("shared_equal", 64, 640 * len(names)),
        ("shared_matched", 64, 640),
    ]
    if fixed:
        modes = [("q", 64, 640)]
    if extra:
        modes = [("choice", 64, 640), ("joint", 64, 640), ("q", 8, 640)]
    for mode, width, steps in modes:
        if not (dst / f"{mode}{width}.json").exists():
            sourcefit(g, q, part, block, k, f, mode, width, steps)
    np.savez_compressed(dst / "split.npz", partition=part, board_ids=g.ids)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("first", type=int)
    parser.add_argument("count", type=int)
    parser.add_argument("--fixed", action="store_true")
    parser.add_argument("--extra", action="store_true")
    parser.add_argument("--one", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    for b in range(args.first, args.first + args.count):
        for k in range(1 if args.one else 2):
            for f in range(1 if args.one else 2):
                train_slot(b, k, f, args.fixed, args.extra)
                print("fitted", b, k, f, flush=True)
