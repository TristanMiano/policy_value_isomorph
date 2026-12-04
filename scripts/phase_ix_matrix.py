"""Publish complete directed transfer matrices, storing the raw result for every fitted reader."""

import argparse
import json
import time
import numpy as np
import torch
from phase_ix_game import NAMES, rng, graph, rewards
from phase_ix_fit import DEVICE, Bank, folder, restore, seed, tensor
from phase_ix_evaluate import Evaluator
from phase_ix_readout import train_readers, pack


def inputs(block, k, f, fixed=False, panel=None, extra=False):
    g = graph(fixed)
    part = g.split(block, k)
    ids = np.flatnonzero((part == 0) & ~g.end)
    train = rng(block, k, 171).permutation(ids)
    test = np.flatnonzero((part == 2) & ~g.end)
    n, groups, r = rewards(g, panel, development_extra=extra)
    ev = Evaluator(g, r, part)
    return g, part, train, test, n, groups, ev


def model_rows(block, k, f, fixed=False):
    g = graph(fixed)
    dst = folder(block, k, f, fixed)
    x = tensor(g.x)
    with torch.no_grad():
        net = restore(dst / "q64_640.npz")
        acts = net(x[None], hidden=True)
        for i, name in enumerate(NAMES):
            yield name, [v[i] for v in acts]
        yield "cells", [x]
        yield "menu", [torch.zeros_like(x[:, :1])]
        rand = Bank(1, [10, 64, 64, 64, 64, 9], seed(block, k, f, 108))
        yield "untrained", [v[0] for v in rand(x[None], hidden=True)]
        for name, tag in (
            ("reconstruct", "reconstruct64_640"),
            ("shared", "shared64_640"),
            ("shared_equal", "shared_equal64_10240"),
            ("shared_matched", "shared_matched64_640"),
        ):
            if (dst / (tag + ".npz")).exists():
                model = restore(dst / (tag + ".npz"))
                yield name, [v[0] for v in model(x[None], hidden=True)]


def one(block, k, f, stage):
    dst = folder(block, k, f)
    cache = dst / ("matrix_" + stage)
    cache.mkdir(exist_ok=True)
    confirm = stage == "confirm"
    panel = 1000 + block if confirm else None
    g, part, train, test, names, groups, ev = inputs(block, k, f, panel=panel)
    opts = dict(targets=np.arange(len(names)), block=block, k=k, f=f)
    begin = time.monotonic()
    np.savez_compressed(
        cache / "reference.npz",
        names=names,
        groups=groups,
        reference=ev.reference,
        train=train,
        test=test,
        budgets=[32, 128, 512, len(train)],
        panel=-1 if panel is None else panel,
    )
    for name, hidden in model_rows(block, k, f):
        path = cache / (name + ".npz")
        if path.exists():
            continue
        results = []
        for l, x in enumerate(hidden):
            # Each readout's input is detached from the frozen encoder and contains only activations.
            save = None
            if block == (100 if confirm else 1) and k == f == 0 and l == 0:
                weights = cache / "weights"
                weights.mkdir(exist_ok=True)
                save = weights / name
            row, _ = train_readers(x, ev, train, test, **opts, save=save)
            results.append(row)
        temp = path.with_suffix(".part.npz")
        pack(temp, **{key: np.array([r[key] for r in results]) for key in results[0]})
        temp.replace(path)
    assert all(
        (cache / (n + ".npz")).exists()
        for n in [
            *NAMES,
            "cells",
            "menu",
            "untrained",
            "reconstruct",
            "shared",
            "shared_matched",
            "shared_equal",
        ]
    )
    (cache / "complete.json").write_text(
        json.dumps(
            dict(
                seconds=time.monotonic() - begin,
                device=DEVICE,
                boards=len(g.cells),
                targets=len(names),
                train=len(train),
                test=len(test),
            )
        )
    )
    print(stage, block, k, f, round(time.monotonic() - begin, 1), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["pilot", "confirm"])
    parser.add_argument("first", type=int)
    parser.add_argument("count", type=int)
    parser.add_argument("--one", action="store_true")
    a = parser.parse_args()
    for b in range(a.first, a.first + a.count):
        for k in range(1 if a.one else 2):
            for f in range(1 if a.one else 2):
                one(b, k, f, a.stage)
