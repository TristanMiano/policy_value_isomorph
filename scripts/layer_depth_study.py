"""Fit architecture-matched reconstructions and measure complete layers on identical boards."""

import argparse
import gzip
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch
from torch import nn
from scipy.spatial.distance import pdist
from layer_depth_data import (
    OUT,
    METHODS,
    source,
    board_data,
    weights,
    network,
    save_weights,
    absolute,
    candidate_boards,
)
from phase_viii_fit import stack
from phase_viii_analyze import numeric
from policy_value_isomorph.hidden_units import linear
from policy_value_isomorph.phase_v import seed
from run_inverse_value import play_panel

STEPS = (0, 64, 256, 640)


def train(d, name, widths, start):
    value = name.endswith("V")
    net = network(d.x.shape[1], widths, 1 if value else d.a, start)
    opt = torch.optim.Adam(net.parameters(), lr=0.002)
    x = torch.from_numpy(d.x)
    mask = d.legal[: d.n].copy()
    target = d.terminal if name.startswith("terminal") else d.freq
    if value:
        mask &= d.part[d.child] == 0
    roots = d.roots[mask[d.roots].any(1)]
    m = torch.tensor(mask)
    y = torch.tensor(target, dtype=torch.float32)
    pick = torch.tensor(d.count.argmax(1))
    rng = np.random.default_rng(start)
    child = torch.from_numpy(d.child)

    def error(ids):
        if value:
            scores = net(x[child[ids]]).squeeze(-1)
        else:
            scores = net(x[ids])
        if name == "policy":
            return nn.functional.cross_entropy(
                scores.masked_fill(~m[ids], -torch.inf), pick[ids]
            )
        return (((scores - y[ids]).square() * m[ids]).sum(1) / m[ids].sum(1)).mean()

    trail = {0: weights(net)}
    for step in range(1, STEPS[-1] + 1):
        ids = rng.choice(roots, 128)
        opt.zero_grad()
        loss = error(ids)
        loss.backward()
        opt.step()
        if step in STEPS:
            trail[step] = weights(net)
    with torch.no_grad():
        total = sum(
            error(ids).item() * len(ids)
            for ids in np.array_split(roots, 16)
            if len(ids)
        )
    return trail, dict(
        loss=total / len(roots),
        roots=len(roots),
        edges=int(mask[roots].sum()),
        visits=int(d.count[roots].sum()),
    )


def legal_scores(x, g, name, p):
    if name.endswith("V"):
        return stack(candidate_boards(x, g), p)[1][:, :, 0]
    return stack(x, p)[1]


def evaluate(d, name, p, f):
    scores = legal_scores(d.x[d.held], d.g, name, p)
    moves = np.where(d.legal[d.held], scores, -np.inf).argmax(1)
    if d.g == "tictactoe":
        law = d.env.greedy(legal_scores(d.x, d.g, name, p))
        wdl = d.ev.outcomes(law).mean(0)[:-1].T @ d.ev.weights
        own = d.env.endings(law, law)[0, 1]
    else:

        def apply(inputs):
            return torch.from_numpy(
                legal_scores(absolute(inputs.numpy()), d.g, name, p)
            )

        wdl, own, _ = play_panel(d.env, apply, d.panels[f])
        own = own[1]
    return dict(
        agreement=float(np.mean(moves == d.picks[d.held])), wdl=wdl, self_draw=own
    )


def embed(h):
    """Unit-length board-similarity and distance vectors, one row per hidden layer."""
    geom = []
    dist = []
    for acts in h:
        z = acts.astype("d") - acts.mean(0, dtype="d")
        kernel = (z @ z.T).ravel()
        geom.append(kernel / max(np.linalg.norm(kernel), 1e-20))
        dx = pdist(z)
        dx -= dx.mean()
        dist.append(dx / max(np.linalg.norm(dx), 1e-20))
    return np.array(geom), np.array(dist)


def pairing(emb):
    def compare(a, b):
        return emb[a][0] @ emb[b][0].T

    result = {}
    for name in METHODS[1:]:
        p0, p1 = "policy0", "policy1"
        v0, v1 = name + "0", name + "1"
        result[name] = dict(
            source=(compare("source", v0) + compare("source", v1)) / 2,
            source_policy=(compare("source", p0) + compare("source", p1)) / 2,
            same_start=(compare(p0, v0) + compare(p1, v1)) / 2,
            independent=(compare(p0, v1) + compare(p1, v0)) / 2,
            policy_twin=compare(p0, p1),
            value_twin=compare(v0, v1),
            distance=sum((emb[a][1] @ emb[b][1].T for a, b in ((p0, v1), (p1, v0))))
            / 2,
        )
    return result


def maps(d, models, train, held):
    acts = {
        name: tuple(stack(d.x[idx], p)[0] for idx in (train, held))
        for name, p in models.items()
    }
    allrows = {}
    action = d.picks
    # Target is the highest available trajectory score on this board. Perspective is the next mover.
    target = np.where(d.legal[: d.n], d.terminal, -np.inf).max(1)
    y = np.column_stack([np.eye(d.a)[action[train]], target[train]])
    for name, (tr, te) in acts.items():
        stats = []
        for a, b in zip(tr, te):
            pred = linear(a, y, b)
            move = np.where(d.legal[held], pred[:, :-1], -np.inf).argmax(1)
            denom = np.mean((target[held] - target[train].mean()) ** 2)
            stats.append(
                [
                    float(np.mean(move == action[held])),
                    1
                    - float(np.mean((pred[:, -1] - target[held]) ** 2))
                    / max(denom, 1e-12),
                ]
            )
        allrows[name] = stats
    pairs = {}
    for name in METHODS[1:]:
        rows = []
        for i in (0, 1):
            recipient = "policy" + str(i)
            refs = (name + str(1 - i), "policy" + str(1 - i), "source")
            other = name + str(i)
            for sender, receiver in [
                *((ref, recipient) for ref in refs),
                (recipient, other),
                (name + str(1 - i), other),
            ]:
                trA, teA = acts[sender]
                trB, teB = acts[receiver]
                p = models[receiver]
                base = stack(d.x[held], p)[1]
                cols = []
                for j in range(len(trA)):
                    pred = linear(trA[j], trB[j], teA[j])
                    logits = stack(pred, p[j + 1 :])[1]
                    error = float(
                        np.mean((pred - teB[j]) ** 2)
                        / max(1e-12, np.mean((teB[j] - trB[j].mean(0)) ** 2))
                    )
                    if base.shape[1] > 1:
                        orig = np.where(d.legal[held], base, -np.inf).argmax(1)
                        new = np.where(d.legal[held], logits, -np.inf).argmax(1)
                        change = float(np.mean(orig != new))
                    else:
                        change = float(np.mean(abs(logits - base)))
                    cols.append([error, change])
                rows.append(dict(sender=sender, receiver=receiver, metrics=cols))
        pairs[name] = rows
    return dict(probes=allrows, maps=pairs)


def run(job):
    g, b, family = job
    torch.set_num_threads(1)
    p = source(g, b, family)
    widths = [w.shape[1] for w, _ in p[:-1]]
    for k in (0, 1):
        d = board_data(g, b, k, family, p)
        dest = d.folder / f"result_{k}.json.gz"
        if dest.exists():
            continue
        rng = np.random.default_rng(seed(g, b, 1695, k))
        held = rng.choice(d.held, min(len(d.held), 256), replace=False)
        tr = rng.choice(d.roots, min(768, len(d.roots)), replace=False)
        models = {"source": p}
        evaluated = {}
        emb = {s: {"source": embed(stack(d.x[held], p)[0])} for s in STEPS}
        for f in (0, 1):
            for name in METHODS:
                trail, meta = train(d, name, widths, seed(g, b, 1696, k, f))
                runname = name + str(f)
                trained = models[runname] = trail[STEPS[-1]]
                evaluated[runname] = {**meta, **evaluate(d, name, trained, f)}
                for step, params in trail.items():
                    emb[step][runname] = embed(stack(d.x[held], params)[0])
        evaluated["source"] = [evaluate(d, "source", p, f) for f in (0, 1)]
        history = {s: pairing(emb[s]) for s in STEPS}
        for rec in history[0].values():
            np.testing.assert_allclose(np.diag(rec["same_start"]), 1, atol=1e-6)
        # Board-identity negative control for the actual matched depths.
        perm = rng.permutation(len(held))
        null = {}
        for name, params in models.items():
            e = embed(stack(d.x[held[perm]], params)[0])[0]
            null[name] = np.diag(emb[STEPS[-1]]["source"][0] @ e.T)
        row = dict(
            boards=len(held),
            test_roots=len(d.held),
            distinct_observed=int((d.count.sum(1) > 0).sum()),
            views=held,
            train_views=tr,
            evaluated=evaluated,
            history=history,
            shuffled=null,
            **maps(d, models, tr, held),
        )
        if b == 200 or b >= 220:
            save_weights(d.folder / f"fits_{k}.npz", models)
        tmp = dest.with_suffix(".tmp")
        with gzip.open(tmp, "wt") as fp:
            json.dump(row, fp, default=numeric, allow_nan=False, separators=(",", ":"))
        tmp.replace(dest)
    return job


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("stage", choices=("pilot", "confirm"))
    ap.add_argument("--family", choices=("deep", "native"), default="deep")
    ap.add_argument("--workers", type=int, default=5)
    args = ap.parse_args()
    ids = (
        range(200, 204)
        if args.stage == "pilot"
        else json.loads((OUT / "plan.json").read_text())["blocks"]
    )
    games = ("tictactoe",) if args.family == "native" else ("tictactoe", "connect4")
    with ProcessPoolExecutor(args.workers) as pool:
        for result in pool.map(run, [(g, b, args.family) for b in ids for g in games]):
            print(result, flush=True)
