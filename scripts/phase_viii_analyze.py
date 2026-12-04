"""Measure individual units, pathways, representation maps and predictions on unseen boards."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import gzip
import json

import numpy as np
import torch

from phase_viii_data import data, concepts
from phase_viii_fit import OUT, configs, key, stack, jobs
from policy_value_isomorph.hidden_units import corr, characterize, gradients, intervention, trace
from policy_value_isomorph.phase_v import seed


def load_params(file, name, depth):
    return [(file[f"{name}_w{j}"], file[f"{name}_b{j}"]) for j in range(depth + 1)]


def numeric(x):
    if isinstance(x, np.generic):
        return x.item()
    if isinstance(x, np.ndarray):
        return x.tolist()
    raise TypeError(type(x).__name__)


def intervention_panel(d):
    rng = np.random.default_rng(seed(d.game, d.block, 820, d.split))
    ids = rng.choice(d.test, min(192, len(d.test)), replace=False)
    a = np.array([rng.choice(np.flatnonzero(d.legal[i])) for i in ids])
    flat = ids * d.actions + a
    seat = d.input[ids, -1]
    load = d.input[ids, :-1].sum(1)
    donor = []
    for i in range(len(ids)):
        possible = np.flatnonzero((seat == seat[i]) & (np.arange(len(ids)) != i))
        cost = np.abs(load[possible] - load[i]) + rng.random(len(possible)) * 0.1
        donor.append(possible[cost.argmin()])
    return ids, a, flat, np.array(donor)


def measure(d, cfg, p, cache, rank):
    role, width, depth, fixed = cfg
    xf = d.fx if role == "frequencyQ" else d.fx[:, :, : -d.actions]
    xt = xf.reshape(-1, xf.shape[-1])
    tr, te = d.probes
    h, _ = stack(xt[tr], p)
    t, _ = stack(xt[te], p)
    names, y, z, ids, a, flat, donor, ic = cache
    hi, _ = stack(xt[flat], p)
    scores = stack(xf[ids], p)[1][:, :, 0]
    base = scores[np.arange(len(ids)), a]
    grad = gradients(hi, p)
    training_grad = gradients(h, p)
    random = np.random.default_rng(seed(d.game, d.block, 816, d.split, rank))
    layer = []
    paths = []
    truth = {"pathV": d.path, "constantV": d.constant}.get(role, d.freq)[ids, a]
    for j in range(depth):
        item, col, slope = characterize(h[j], t[j], y, z, names)
        assoc = corr(h[j], y)
        semantic = (ic[donor][:, col] - ic[:, col]) * slope
        effect = intervention(
            j,
            hi[j],
            hi[j][donor],
            grad[j],
            p[j + 1 :],
            scores,
            d.legal[ids],
            a,
            semantic,
            d.input[ids, -1],
            h[j],
            training_grad[j],
            assoc,
            random,
        )
        item["intervention"] = effect
        # Value-only squared loss and deployment derivative in the same hidden coordinate.
        item["negative_loss_gradient"] = (-2 * (base - truth)[:, None] * grad[j]).mean(0)
        item["deployment_gradient"] = grad[j].mean(0)
        item["gradient_same_direction"] = (
            float(((truth > base)[np.linalg.norm(grad[j], axis=1) > 0]).mean())
            if np.any(grad[j])
            else 0.0
        )
        if j:
            paths.append(
                trace(
                    h[j - 1],
                    hi[j - 1],
                    h[j],
                    hi[j],
                    p,
                    j - 1,
                    effect["anchor"],
                    donor,
                    scores,
                    d.legal[ids],
                    a,
                    base,
                    random,
                )
            )
        layer.append(item)
    w = p[-1][0][:, 0]
    b = float(p[-1][1][0])
    np.testing.assert_allclose(hi[-1] @ w + b, base, atol=2e-5)
    last = layer[-1]
    anchor = last["intervention"]["anchor"]
    targets = corr(t[-1], z)
    main = dict(
        stop_r=abs(targets[int(np.abs(corr(h[-1], y)[:, 9]).argmax()), 9]),
        favorite_r=abs(targets[int(np.abs(corr(h[-1], y)[:, 8]).argmax()), 8]),
        anchor_flip=last["intervention"]["flips"][anchor],
        anchor_abs=last["intervention"]["mean_abs"][anchor],
        anchor_control=last["intervention"]["control_flips"][anchor],
        inactive=np.mean(np.array(last["active"]) == 0),
        active_fraction=np.mean(last["active"]),
        effective_units=float(
            np.sum(t[-1].std(0) * abs(w)) ** 2 / np.maximum(np.sum((t[-1].std(0) * w) ** 2), 1e-16)
        ),
        concept_score=float(np.mean(last["unit_r2"])),
    )
    # Rankings where the original favorite and the uniform chance of the mover winning favor different choices.
    prob = d.outcomes[d.child[ids]]
    pick = np.where(d.legal[ids], scores, -np.inf).argmax(1)
    r = np.arange(len(ids))
    side = d.input[ids, -1].astype(int)
    mover = prob[r, :, 3 + 2 * side]
    source = d.pick[ids]
    prefer = np.where(d.legal[ids], mover, -np.inf).max(1)
    conflict = prefer > mover[r, source] + 1e-7
    counter = dict(
        n=int(conflict.sum()),
        source_matches=int(np.sum((pick == source) & conflict)),
        win_chance_matches=int(np.sum((mover[r, pick] >= prefer - 1e-7) & conflict)),
    )
    return dict(
        main=main, layers=layer, paths=paths, readout=dict(bias=b, weights=w), divergent=counter
    )


def evaluate(job):
    game, block, split, stage, force = job
    torch.set_num_threads(1)
    dst = OUT / "units" / game / f"{block}_{split}.json.gz"
    if dst.exists() and not force:
        return job
    dst.parent.mkdir(exist_ok=True, parents=True)
    d = data(game, block, split)
    tr, te = d.probes
    names, y = concepts(d, tr)
    _, z = concepts(d, te)
    ids, a, flat, donor = intervention_panel(d)
    _, ic = concepts(d, flat)
    cache = names, y, z, ids, a, flat, donor, ic
    folder = OUT / "fits" / game / f"{block}_{split}"
    rows = {}
    for f in (0, 1):
        with np.load(folder / f"weights_{f}.npz") as file:
            for cfg in configs(stage):
                name = key(*cfg)
                p = load_params(file, name, cfg[2])
                rows[f"{f}_{name}"] = measure(d, cfg, p, cache, f)
    output = dict(names=names, probe_edges=[len(tr), len(te)], patch_boards=len(ids), rows=rows)
    temp = dst.with_suffix(".tmp")
    with gzip.open(temp, "wt", encoding="utf8") as f:
        json.dump(output, f, default=numeric, allow_nan=False, separators=(",", ":"))
    temp.replace(dst)
    return job


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("pilot", "confirm"))
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    with ProcessPoolExecutor(args.workers) as pool:
        for row in pool.map(evaluate, [(*job, args.force) for job in jobs(args.stage)]):
            print(row, flush=True)
