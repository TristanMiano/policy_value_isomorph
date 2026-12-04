"""Match fitting boards as well as inputs, and remove linear board features from layer comparisons."""

from concurrent.futures import ProcessPoolExecutor
from collections import defaultdict
import gzip
import json
import numpy as np
import torch
from torch import nn
from layer_depth_data import (
    METHODS,
    OUT,
    source,
    board_data,
    network,
    weights,
    load_weights,
    save_weights,
)
from layer_depth_study import embed, pairing, STEPS, evaluate
from layer_depth_summary import load
from phase_viii_fit import stack
from phase_viii_analyze import numeric
from policy_value_isomorph.hidden_units import linear
from policy_value_isomorph.phase_v import seed
from phase_viii_statistics import stat, holm


def shared_training(d):
    # Average incoming labels on the exact same stored board. No policy query or
    # evaluation transition is used. Each legal training edge counts once here.
    tr = d.roots
    parent, action = np.where(d.legal[tr] & (d.part[d.child[tr]] == 0))
    parent = tr[parent]
    child = d.child[parent, action]
    n = len(d.x)
    inc = np.bincount(child, minlength=n)
    count = np.bincount(child, weights=d.freq[parent, action], minlength=n) / inc.clip(
        min=1
    )
    ret = np.bincount(
        child, weights=d.terminal[parent, action], minlength=n
    ) / inc.clip(min=1)
    common = tr[inc[tr] > 0]
    return common, count, ret


def refit(d, name, idx, yt, start):
    value = name.endswith("V")
    net = network(d.x.shape[1], [64] * 4, 1 if value else d.a, start)
    opt = torch.optim.Adam(net.parameters(), lr=0.002)
    x = torch.from_numpy(d.x[idx])
    y = torch.as_tensor(yt[idx], dtype=torch.float32)
    mask = torch.tensor(d.legal[idx])
    rng = np.random.default_rng(start)

    def loss(rows):
        z = net(x[rows])
        if name == "policy":
            return nn.functional.cross_entropy(
                z.masked_fill(~mask[rows], -torch.inf), y[rows].argmax(1)
            )
        if value:
            return (z[:, 0] - y[rows]).square().mean()
        return (((z - y[rows]).square() * mask[rows]).sum(1) / mask[rows].sum(1)).mean()

    for step in range(STEPS[-1]):
        rows = rng.integers(len(idx), size=128)
        opt.zero_grad()
        value_loss = loss(rows)
        value_loss.backward()
        opt.step()
    with torch.no_grad():
        training = float(loss(np.arange(len(idx))))
    return weights(net), training


def controlled_embeddings(d, models, tr, te):
    def controls(x):
        n = x.shape[1] - 1
        ply = (x[:, :n] != 0).sum(1)
        return np.column_stack([np.eye(n + 1)[ply], x[:, -1]])

    out = {}
    for key, (c, z) in {
        "raw": (None, None),
        "ply_turn": (controls(d.x[tr]), controls(d.x[te])),
        "cells_turn": (d.x[tr], d.x[te]),
    }.items():
        emb = {}
        for name, p in models.items():
            h = stack(d.x[te], p)[0]
            if c is not None:
                train = stack(d.x[tr], p)[0]
                h = [q - linear(c, t, z) for t, q in zip(train, h)]
            emb[name] = embed(h)
        out[key] = pairing(emb)
    return out


def pooled(pairs):
    out = {}
    for name, row in pairs.items():
        for m in (
            "source",
            "source_policy",
            "independent",
            "policy_twin",
            "value_twin",
            "same_start",
            "distance",
        ):
            out[name + "/" + m] = np.diag(row[m])
        out[name + "/gap"] = (
            out[name + "/policy_twin"] + out[name + "/value_twin"]
        ) / 2 - out[name + "/independent"]
    return out


def examples(d, models):
    out = {}
    for name in ("frequencyQ", "frequencyV"):
        p = models[name + "0"]
        from layer_depth_study import legal_scores

        for cls, ids in (
            ("fitted", d.roots),
            ("withheld", np.flatnonzero((d.part[: d.n] == 2) & (d.count.sum(1) > 0))),
        ):
            if name.endswith("V") and cls == "fitted":
                ids = ids[((d.part[d.child[ids]] == 0) | ~d.legal[ids]).all(1)]
            z = legal_scores(d.x[ids], d.g, name, p)
            move = np.where(d.legal[ids], z, -np.inf).argmax(1)
            which = np.flatnonzero(move != d.picks[ids])
            if not len(which):
                continue
            i = which[0]
            board = ids[i]
            legal = d.legal[board]
            n = int(d.count[board].sum())
            out[name + "/" + cls] = dict(
                board=d.x[board].astype(int),
                moves=np.flatnonzero(legal),
                total=n,
                observed=d.count[board, legal],
                predicted=n * z[i, legal],
                choice=move[i],
                original=d.picks[board],
            )
    return out


def run(job):
    g, b = job
    torch.set_num_threads(1)
    p = source(g, b, "deep")
    for k in (0, 1):
        d = board_data(g, b, k, "deep", p)
        dest = d.folder / f"control_{k}.json.gz"
        if dest.exists():
            continue
        base = load(d.folder / f"result_{k}.json.gz")
        tr = np.array(base["train_views"])
        te = np.array(base["views"])
        path = d.folder / f"fits_{k}.npz"
        models = {
            name: load_weights(path, name, 4)
            for name in ["source", *[m + str(f) for m in METHODS for f in (0, 1)]]
        }
        out = {
            "natural/" + key: pooled(v)
            for key, v in controlled_embeddings(d, models, tr, te).items()
        }
        # Paired roles see identical common decision boards in the exact same batches.
        common, inc, ret = shared_training(d)
        matched = {"source": p}
        metrics = {}
        for name, target in (
            ("policy", d.freq),
            ("frequencyQ", d.freq),
            ("frequencyV", inc),
            ("terminalQ", d.terminal),
            ("terminalV", ret),
        ):
            for f in (0, 1):
                ident = name + str(f)
                params, loss = refit(d, name, common, target, seed(g, b, 1696, k, f))
                matched[ident] = params
                metrics[ident] = dict(loss=loss, **evaluate(d, name, params, f))
        for key, v in controlled_embeddings(d, matched, tr, te).items():
            out["matched/" + key] = pooled(v)
        if b == 220:
            save_weights(d.folder / f"shared_fits_{k}.npz", matched)
        info = dict(
            geometry=out,
            common=len(common),
            metrics=metrics,
            examples=examples(d, models) if b == 220 and k == 0 else {},
        )
        tmp = dest.with_suffix(".tmp")
        with gzip.open(tmp, "wt") as fp:
            json.dump(info, fp, default=numeric, separators=(",", ":"), allow_nan=False)
        tmp.replace(dest)
    return job


def summary(ids):
    total = {}
    pairs = []
    for g in ("tictactoe", "connect4"):
        data = defaultdict(list)
        for b in ids:
            parts = [
                load(OUT / "deep" / g / f"block_{b}" / f"control_{k}.json.gz")
                for k in (0, 1)
            ]
            for panel, geo in parts[0]["geometry"].items():
                for name in geo:
                    avg = np.mean([p["geometry"][panel][name] for p in parts], 0)
                    data[panel + "/" + name].append(avg)
            data["common"].append(np.mean([p["common"] for p in parts]))
        total[g] = {
            k: [stat(col, g) for col in np.array(v).reshape(len(ids), -1).T]
            for k, v in data.items()
        }
        for name in METHODS[1:]:
            for context, ref in (
                ("matched/raw", "natural/raw"),
                ("natural/cells_turn", "natural/raw"),
            ):
                key = "/" + name + "/gap"
                for i, col in enumerate(
                    (np.array(data[context + key]) - data[ref + key]).T
                ):
                    pairs.append(
                        dict(
                            game=g,
                            context=context,
                            reference=ref,
                            method=name,
                            layer=i + 1,
                            **stat(col, g),
                        )
                    )
    holm(pairs)
    with gzip.open(OUT / "controls.json.gz", "wt") as f:
        json.dump(
            dict(summary=total, paired=pairs), f, separators=(",", ":"), allow_nan=False
        )


if __name__ == "__main__":
    ids = json.loads((OUT / "plan.json").read_text())["blocks"]
    with ProcessPoolExecutor(5) as pool:
        for job in pool.map(
            run, [(g, b) for b in ids for g in ("tictactoe", "connect4")]
        ):
            print(job, flush=True)
    summary(ids)
