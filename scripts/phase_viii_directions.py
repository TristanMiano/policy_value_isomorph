"""Seat hypotheses, conditional unit explanations, changed losses and source-network steering."""

from concurrent.futures import ProcessPoolExecutor
import gzip
import json
from itertools import permutations

import numpy as np
import torch

from phase_viii_analyze import numeric, load_params
from phase_viii_data import data, concepts
from phase_viii_fit import OUT, key, stack, jobs, ROLES
from policy_value_isomorph.hidden_units import corr, linear, centered, r2
from policy_value_isomorph.phase_v import seed


def seat_roles(d, p, role, tr, te, y, z, names):
    x = d.fx if role == "frequencyQ" else d.fx[:, :, : -d.actions]
    x = x.reshape(-1, x.shape[-1])
    h, _ = stack(x[tr], p)
    t, v = stack(x[te], p)
    controls = [9, 10, 11, 12, 13, 14, 15]
    ans = {}
    for j, (ht, tt) in enumerate(zip(h, t)):
        out = {}
        for label, axes in (("random", [3, 5]), ("copies", [0, 2])):
            yp, zp = y[:, axes], z[:, axes]
            calibration = corr(ht, yp)
            a, b = max(
                permutations(range(ht.shape[1]), 2),
                key=lambda k: abs(calibration[k[0], 0]) + abs(calibration[k[1], 1]),
            )
            slot = np.array([a, b])
            preds = np.column_stack(
                [
                    linear(ht[:, i : i + 1], yp[:, s : s + 1], tt[:, i : i + 1])[:, 0]
                    for s, i in enumerate(slot)
                ]
            )
            nuisance = linear(y[:, controls], yp, z[:, controls])
            combo = linear(
                np.column_stack([y[:, controls], ht[:, slot]]),
                yp,
                np.column_stack([z[:, controls], tt[:, slot]]),
            )
            only = linear(ht, yp, tt)
            routed = only.copy()
            seat_only = np.zeros_like(routed)
            for seat in (0, 1):
                train = y[:, 10] == seat
                held = z[:, 10] == seat
                routed[held] = linear(ht[train], yp[train], tt[held])
                seat_only[held] = yp[train].mean(0)
            out[label] = dict(
                slots=slot,
                signed_corr=corr(tt, zp)[slot, [0, 1]],
                single_error=np.mean((preds - zp) ** 2, axis=0),
                layer_error=np.mean((only - zp) ** 2, axis=0),
                single_r2=r2(preds, zp, yp.mean(0)),
                layer_r2=r2(only, zp, yp.mean(0)),
                routed_r2=r2(routed, zp, yp.mean(0)),
                routed_error=np.mean((routed - zp) ** 2, axis=0),
                seat_only_r2=r2(seat_only, zp, yp.mean(0)),
                seat_only_error=np.mean((seat_only - zp) ** 2, axis=0),
                conditional_gain=np.mean((nuisance - zp) ** 2 - (combo - zp) ** 2, axis=0),
            )
        train = y[:, 9] == 0
        held = z[:, 9] == 0
        target = y[train, 6:7]
        public = linear(y[train][:, controls], target, z[held][:, controls])
        full = linear(
            np.column_stack([y[train][:, controls], ht[train]]),
            target,
            np.column_stack([z[held][:, controls], tt[held]]),
        )
        out["continuing"] = dict(
            n=int(held.sum()),
            public_mse=float(np.mean((public[:, 0] - z[held, 6]) ** 2)),
            full_mse=float(np.mean((full[:, 0] - z[held, 6]) ** 2)),
        )
        ans[j] = out
    raw = v[:, 0]
    i, a = np.divmod(te, d.actions)
    target = {"frequencyQ": d.freq, "frequencyV": d.freq, "constantV": d.constant, "pathV": d.path}[
        role
    ]
    observed = d.pick[i] == a
    orig = observed if role.startswith("frequency") else target[i, a]
    other = d.constant[i, a] if role.startswith("frequency") else observed
    g = np.broadcast_to(p[-1][0][:, 0], t[-1].shape)
    first = -2 * (raw - orig)[:, None] * g
    second = -2 * (raw - other)[:, None] * g
    ans["gradient"] = dict(
        change_abs=float(np.abs(second - first).mean()),
        reverse=float(np.mean((raw - orig) * (raw - other) < 0)),
        second_fit_mse=float(np.mean((raw - other) ** 2)),
    )
    return ans


def original(d):
    rng = np.random.default_rng(seed(d.game, d.block, 826, d.split))
    tr = np.flatnonzero(d.tr.any(1))
    te = d.test
    if d.game == "tictactoe":
        layers = d.policy
        w = torch.load(OUT / "sources" / d.game / f"block_{d.block}" / "source.pt", weights_only=True)
        params = [(w[f"{i}.weight"].numpy().T, w[f"{i}.bias"].numpy()) for i in (2, 4)]

        def forward(j, h):
            if j == 0:
                h = np.maximum(h @ params[0][0] + params[0][1], 0)
            return h @ params[1][0] + params[1][1]
    else:
        codes = d.e.features(d.roots, True, 0)
        with np.load(OUT / "sources" / d.game / f"block_{d.block}" / "source.npz") as weights:
            h = np.where(codes >= 0, weights["source"][codes.clip(min=0)], 0).reshape(len(codes), -1)
        layers = [h]

        def forward(j, h):
            return h.reshape(-1, d.actions, 12).sum(-1)

    side = d.input[:, -1].astype(int)
    y = d.outcomes[d.child, 3 + 2 * side[:, None]]
    base = np.where(d.legal, d.logits, 0)

    def soft(z, m):
        e = np.where(m, np.exp(z - np.where(m, z, -np.inf).max(1, keepdims=True)), 0)
        return e / e.sum(1, keepdims=True)

    probs = soft(base[te], d.legal[te])
    a = np.array([rng.choice(np.flatnonzero(d.legal[i])) for i in te])
    groups = side[tr] * 4 + np.minimum((3 * d.input[tr, :-1].sum(1) / (d.cells + 1)).astype(int), 2)
    result = {}
    for name, h in [(f"hidden{j}", h) for j, h in enumerate(layers)] + [
        ("scores", base),
        ("cells", d.input),
    ]:
        mean = h[tr].mean(0)
        scale = h[tr].std(0).clip(min=0.001)
        coeff = np.zeros((h.shape[1], d.actions))
        pred = np.zeros_like(y[te])
        shuffle = pred.copy()
        for act in range(d.actions):
            ok = d.legal[tr, act]
            xx = (h[tr][ok] - mean) / scale
            yy = y[tr, act][ok]
            uniform = yy.copy()
            for g in np.unique(groups[ok]):
                eligible = np.flatnonzero(groups[ok] == g)
                uniform[eligible] = rng.permutation(uniform[eligible])
            matrix = centered(xx).T @ centered(xx) + np.eye(xx.shape[1]) * 0.01 * len(xx)
            co = np.linalg.solve(matrix, centered(xx).T @ centered(np.column_stack([yy, uniform])))
            estimates = ((h[te] - mean) / scale - xx.mean(0)) @ co + np.array(
                [yy.mean(), uniform.mean()]
            )
            pred[:, act], shuffle[:, act] = estimates.T
            coeff[:, act] = co[:, 0] / scale
        mask = d.legal[te]
        row = dict(
            mse=float(np.mean((pred[mask] - y[te][mask]) ** 2)),
            shuffled_mse=float(np.mean((shuffle[mask] - y[te][mask]) ** 2)),
        )
        if name.startswith("hidden"):
            j = int(name[-1])
            direction = coeff[:, a].T
            norm = np.linalg.norm(direction, axis=1, keepdims=True)
            direction = direction / norm.clip(min=1e-12)
            random = rng.normal(size=direction.shape)
            random /= np.linalg.norm(random, axis=1, keepdims=True).clip(min=1e-12)
            amplitude = np.median(np.linalg.norm(h[tr] - mean, axis=1))
            for label, unit in (("concept", direction), ("random", random)):
                displacement = amplitude * unit
                logit = forward(j, h[te])
                near = forward(j, h[te] + 1e-4 * displacement)
                slope = (near - logit) / 1e-4
                r = np.arange(len(te))
                tangent = probs[r, a] * (slope[r, a] - (probs * slope).sum(1))
                for dose in (-0.25, 0.25, 0.5):
                    new = forward(j, h[te] + dose * displacement)
                    q = soft(np.where(mask, new, 0), mask)
                    shift = q[r, a] - probs[r, a]
                    row[f"{label}_{dose}"] = dict(
                        probability_shift=float(shift.mean()),
                        other_abs=float((np.abs(q - probs).sum(1) - abs(shift)).mean()),
                        flip=float(np.mean(np.where(mask, new, -np.inf).argmax(1) != d.pick[te])),
                        predicted_shift=float(dose * tangent.mean()),
                        prediction_mae=float(np.mean(abs(shift - dose * tangent))),
                    )
        result[name] = row
    return result


def run(job):
    game, block, k, _ = job
    torch.set_num_threads(1)
    dest = OUT / "directions" / game / f"{block}_{k}.json.gz"
    if dest.exists():
        with gzip.open(dest, "rt") as fp:
            existing = json.load(fp)
        if "seat_only_r2" in next(iter(existing["rows"].values()))["1"]["random"]:
            return job
    dest.parent.mkdir(exist_ok=True, parents=True)
    d = data(game, block, k)
    tr, te = d.probes
    names, y = concepts(d, tr)
    _, z = concepts(d, te)
    out = dict(original=original(d), rows={})
    for f in (0, 1):
        with np.load(OUT / "fits" / game / f"{block}_{k}" / f"weights_{f}.npz") as file:
            for role in ROLES:
                for width in (2, 8):
                    name = key(role, width, 2, False)
                    p = load_params(file, name, 2)
                    out["rows"][f"{f}_{name}"] = seat_roles(d, p, role, tr, te, y, z, names)
    tmp = dest.with_suffix(".tmp")
    with gzip.open(tmp, "wt") as file:
        json.dump(out, file, default=numeric, allow_nan=False, separators=(",", ":"))
    tmp.replace(dest)
    return job


if __name__ == "__main__":
    with ProcessPoolExecutor(4) as pool:
        for result in pool.map(run, jobs("confirm")):
            print(result, flush=True)
