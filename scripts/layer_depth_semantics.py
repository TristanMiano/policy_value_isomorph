"""Read next moves and consequences from whole layers on separately grouped evaluation folds."""

from concurrent.futures import ProcessPoolExecutor
import gzip, json

import numpy as np
import torch
from layer_depth_data import source, board_data, load_weights, OUT, METHODS
from layer_depth_summary import load
from phase_viii_fit import stack
from phase_viii_analyze import numeric
from policy_value_isomorph.hidden_units import linear
from policy_value_isomorph.phase_v import seed
from phase_viii_statistics import stat, holm


def measure(d, hs, ids, groups, chance, returns, arrival):
    """Every prediction is made on an entire withheld symmetry group."""
    outputs = np.column_stack([np.eye(d.a)[d.picks[ids]], chance, returns, arrival])
    pred = np.zeros_like(outputs)
    null = np.zeros_like(outputs)
    global_pred = np.zeros_like(outputs)
    for f in (0, 1):
        train = groups != f
        test = ~train
        pred[test] = linear(hs[train], outputs[train], hs[test], penalty=0.10)
        null[test] = outputs[train].mean(0)
        x = hs[train].astype("d")
        y = outputs[train]
        center = x.mean(0)
        x -= center
        gram = x.T @ x
        penalty = 0.10 * max(np.trace(gram) / len(gram), 1e-10)
        co = np.linalg.solve(gram + penalty * np.eye(len(gram)), x.T @ (y - y.mean(0)))
        global_pred[test] = np.clip(
            (hs[test] - center) @ co + y.mean(0), y.min(0), y.max(0)
        )
    values = pred[:, -3:].clip([0, -1, -1], [1, 1, 1])
    denom = np.mean((null[:, -3:] - outputs[:, -3:]) ** 2, axis=0)
    ev = 1 - np.mean((values - outputs[:, -3:]) ** 2, axis=0) / denom.clip(1e-12)
    robust = 1 - np.mean(
        (global_pred[:, -3:] - outputs[:, -3:]) ** 2, axis=0
    ) / denom.clip(1e-12)
    pick = np.where(d.legal[ids], pred[:, : d.a], -np.inf).argmax(1)
    return np.array([np.mean(pick == d.picks[ids]), *ev, *robust])


def run(job):
    family, g, b = job
    torch.set_num_threads(1)
    p = source(g, b, family)
    for k in (0, 1):
        d = board_data(g, b, k, family, p)
        dest = d.folder / f"semantic_{k}.json.gz"
        ids = d.held
        salt = seed(g, b, 1699, k)
        if g == "tictactoe":
            env = d.env
            orbits = env.orbit[ids]
            wdl = env.endings(env.uniform, env.uniform)[ids]
            values = d.terminal[ids]
        else:
            with np.load(d.folder / f"collection_{k}.npz") as a:
                states = [tuple(s) for s in a["states"].tolist()]
            boards = [states[i] for i in ids]
            orbits = [d.env.canonical(s) for s in boards]
            wdl = d.env.ending_chances(boards, salt, 96)[:, 3:]
            values = d.env.terminal_returns(
                boards,
                salt + 1,
                96,
                1,
                [states[i] for i in d.roots],
                d.picks[d.roots].tolist(),
            )
        returns = np.where(d.legal[ids], values, -np.inf).max(1)
        arrival = -0.9 * (values * d.legal[ids]).sum(1) / d.legal[ids].sum(1)
        chance = wdl[np.arange(len(ids)), (d.x[ids, -1] == -1).astype(int) * 2]
        orbit, rank = np.unique(orbits, return_inverse=True)
        folds = np.random.default_rng(salt).permutation(len(orbit))[rank] % 2
        assert set(np.asarray(orbits)[folds == 0]).isdisjoint(
            np.asarray(orbits)[folds == 1]
        )
        estimates = {}
        path = d.folder / f"fits_{k}.npz"
        for name in ["source", *[name + str(f) for name in METHODS for f in (0, 1)]]:
            model = load_weights(path, name, len(p) - 1)
            estimates[name] = [
                measure(d, h, ids, folds, chance, returns, arrival)
                for h in stack(d.x[ids], model)[0]
            ]
        estimates["cells"] = [
            measure(d, d.x[ids], ids, folds, chance, returns, arrival)
        ]
        with gzip.open(dest, "wt") as fp:
            json.dump(
                dict(
                    rows=estimates,
                    n=len(ids),
                    fold=folds,
                    ids=ids,
                    chance=chance,
                    terminal=returns,
                    arrival=arrival,
                ),
                fp,
                default=numeric,
                separators=(",", ":"),
                allow_nan=False,
            )
    return job


def summary(ids):
    summary = {}
    contrasts = []
    for family, g in (
        ("deep", "tictactoe"),
        ("deep", "connect4"),
        ("native", "tictactoe"),
    ):
        blocks = {}
        for b in ids:
            parts = [
                load(OUT / family / g / f"block_{b}" / f"semantic_{k}.json.gz")["rows"]
                for k in (0, 1)
            ]
            for m in ("source", "cells", *METHODS):
                series = [
                    p[n]
                    for p in parts
                    for n in ([m] if m in ("source", "cells") else [m + "0", m + "1"])
                ]
                blocks.setdefault(m, []).append(np.mean(series, 0))
        summary[family + "/" + g] = {
            m: [
                [stat(col, g) for col in layer.T]
                for layer in np.array(v).swapaxes(0, 1)
            ]
            for m, v in blocks.items()
        }
        for name in METHODS[1:]:
            delta = np.array(blocks[name]) - np.array(blocks["source"])
            for i, l in enumerate(delta.swapaxes(0, 1)):
                for j, col in enumerate(l.T):
                    contrasts.append(
                        dict(
                            family=family,
                            game=g,
                            method=name,
                            layer=i + 1,
                            metric=j,
                            **stat(col, g),
                        )
                    )
    holm(contrasts)
    with gzip.open(OUT / "semantics.json.gz", "wt") as f:
        json.dump(
            dict(summary=summary, paired=contrasts),
            f,
            separators=(",", ":"),
            allow_nan=False,
        )


if __name__ == "__main__":
    ids = json.loads((OUT / "plan.json").read_text())["blocks"]
    with ProcessPoolExecutor(4) as pool:
        for j in pool.map(
            run,
            [
                (family, g, b)
                for b in ids
                for family, g in (
                    ("deep", "tictactoe"),
                    ("deep", "connect4"),
                    ("native", "tictactoe"),
                )
            ],
        ):
            print(j, flush=True)
    summary(ids)
