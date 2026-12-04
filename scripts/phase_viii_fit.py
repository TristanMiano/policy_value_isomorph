"""Fit interpretable width/depth variants, preserving the training and deployment rules."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
import json
from itertools import product

import numpy as np
import torch
from torch import nn

from phase_viii_data import data
from phase_viii_sources import OUT, GAMES
from run_inverse_value import play_panel
from policy_value_isomorph.inverse_afterstate import features
from policy_value_isomorph.phase_v import seed

ROLES = ("frequencyQ", "constantV", "pathV", "frequencyV")
ARCH = (
    (2, 2, False),
    (8, 2, False),
    (1, 2, False),
    (32, 2, False),
    (8, 1, False),
    (8, 3, False),
    (8, 2, True),
)


def configs(stage):
    return [
        (r, w, depth, fixed)
        for r in ROLES
        for w, depth, fixed in (ARCH[:2] if stage == "pilot" else ARCH)
    ]


def key(role, width, depth, fixed):
    return f"{role}_{width}_{depth}_{int(fixed)}"


def stack(x, params):
    activations = []
    for weight, bias in params[:-1]:
        x = np.maximum(0, x @ weight + bias)
        activations.append(x)
    return activations, x @ params[-1][0] + params[-1][1]


def fit(d, role, width, depth, fixed, init, initial_offset=0.0):
    q = role == "frequencyQ"
    x = torch.from_numpy(d.fx if q else d.fx[:, :, : -d.actions])
    target = {"frequencyQ": d.freq, "frequencyV": d.freq, "constantV": d.constant, "pathV": d.path}[
        role
    ]
    y = torch.tensor(np.stack([target, d.stop], -1), dtype=torch.float32)
    tr, va = (d.tr, d.va) if q else (d.trV, d.vaV)
    widths = {1: [width], 2: [64, width], 3: [64, 64, width]}[depth]
    torch.manual_seed(init)
    modules = []
    prev = x.shape[-1]
    for w in widths:
        modules.extend((nn.Linear(prev, w), nn.ReLU()))
        prev = w
    modules.append(nn.Linear(prev, 2))
    net = nn.Sequential(*modules)
    if initial_offset:
        with torch.no_grad():
            net[-3].bias.add_(initial_offset)
    if fixed:
        net[:-1].requires_grad_(False)
    opt = torch.optim.Adam([p for p in net.parameters() if p.requires_grad], lr=0.002)
    rng = np.random.default_rng(init)
    train_ids = np.flatnonzero(tr.any(1))

    def losses(z, t):
        return (z[..., 0] - t[..., 0]).square(), nn.functional.binary_cross_entropy_with_logits(
            z[..., 1], t[..., 1], reduction="none"
        )

    def measure(mask):
        i, a = np.where(mask)
        with torch.no_grad():
            err, aux = losses(net(x[i, a]), y[i, a])
        w = 1 / mask.sum(1)[i] / mask.any(1).sum()
        return float(w @ err.numpy()), float(w @ aux.numpy())

    best = float("inf")
    for step in range(1, 801):
        i = rng.choice(train_ids, 256)
        a = np.where(tr[i], rng.random((len(i), d.actions)), -1).argmax(1)
        err, aux = losses(net(x[i, a]), y[i, a])
        loss = (err + 0.1 * aux).mean()
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 5)
        opt.step()
        if step in (160, 400, 800):
            e, u = measure(va)
            if e + 0.1 * u < best:
                best = e + 0.1 * u
                selected = deepcopy(net.state_dict())
                chosen = step
    net.load_state_dict(selected)
    err, aux = measure(tr)
    params = [
        (l.weight.detach().numpy().T.copy(), l.bias.detach().numpy().copy())
        for l in net
        if isinstance(l, nn.Linear)
    ]
    z = stack(x.numpy(), params)[1][..., 0]
    idx = d.test
    test_target = (
        (d.pick[idx, None] == np.arange(d.actions)) if role.startswith("frequency") else target[idx]
    )
    picks = np.where(d.legal, z, -np.inf).argmax(1)
    tr_ids = np.flatnonzero(tr.any(1))
    meta = dict(
        training_loss=err + 0.1 * aux,
        value_mse=err,
        stop_loss=aux,
        step=chosen,
        validation_loss=best,
        training_roots=len(tr_ids),
        training_edges=int(tr.sum()),
        training_visits=int(d.count[tr_ids].sum()),
        agreement=float((picks[idx] == d.pick[idx]).mean()),
        fitted_agreement=float((picks[tr_ids] == d.pick[tr_ids]).mean()),
        test_boards=len(idx),
        held_mse=float(
            np.mean(((z[idx] - test_target) ** 2 * d.legal[idx]).sum(1) / d.legal[idx].sum(1))
        ),
    )
    if d.game == "tictactoe":
        law = d.b.greedy(z)
        meta["wdl"] = (d.ev.outcomes(law).mean(0)[:-1].T @ d.ev.weights).tolist()
        meta["self_draw"] = float(d.b.endings(law, law)[0, 1])
        meta["equal_guarantee"] = float(
            np.mean(d.guarantee[idx, picks[idx]] == d.guarantee[idx, d.pick[idx]])
        )
    else:

        def deploy(inputs):
            xf = features(inputs.numpy(), d.game, q)
            return torch.from_numpy(stack(xf, params)[1][..., 0])

        rates, self_rates, _ = play_panel(d.e, deploy, d.pairs[d.fit])
        meta["wdl"] = rates.tolist()
        meta["self_draw"] = float(self_rates[1])
    return params, meta


def run(job):
    game, block, split, stage = job
    torch.set_num_threads(1)
    dest = OUT / "fits" / game / f"{block}_{split}"
    dest.mkdir(exist_ok=True, parents=True)
    if (dest / "meta.json").exists():
        return job
    d = data(game, block, split)
    meta = {}
    for f in (0, 1):
        d.fit = f
        arrays = {}
        for role, w, depth, fixed in configs(stage):
            params, metrics = fit(d, role, w, depth, fixed, seed(game, block, 815, split, f))
            name = key(role, w, depth, fixed)
            for j, (weight, bias) in enumerate(params):
                arrays[f"{name}_w{j}"] = weight
                arrays[f"{name}_b{j}"] = bias
            meta[f"{f}_{name}"] = metrics
        np.savez_compressed(dest / f"weights_{f}.npz", **arrays)
    tmp = dest / "meta.tmp"
    tmp.write_text(json.dumps(meta))
    tmp.replace(dest / "meta.json")
    return job


def jobs(stage):
    ids = (
        list(range(200, 204))
        if stage == "pilot"
        else json.loads((OUT / "confirmation.json").read_text())["blocks"]
    )
    return list(product(GAMES, ids, (0, 1), [stage]))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("pilot", "confirm"))
    p.add_argument("--workers", type=int, default=6)
    args = p.parse_args()
    with ProcessPoolExecutor(args.workers) as pool:
        for result in pool.map(run, jobs(args.stage)):
            print(result, flush=True)
