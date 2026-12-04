"""Training-selected unit interpretations and held-out interventions on actual hidden activity."""

import numpy as np


def centered(x: np.ndarray) -> np.ndarray:
    return x - x.mean(0)


def corr(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    x = centered(x.astype("d"))
    y = centered(y.astype("d"))
    return (x.T @ y) / (np.linalg.norm(x, axis=0)[:, None] * np.linalg.norm(y, axis=0)).clip(min=1e-12)


def linear(x: np.ndarray, y: np.ndarray, test: np.ndarray, penalty: float = 0.01) -> np.ndarray:
    x = np.asarray(x, dtype="d")
    mean = x.mean(0)
    scale = x.std(0).clip(min=0.0001)
    z = (x - mean) / scale
    gram = z.T @ z
    gram.flat[:: len(gram) + 1] += penalty * len(z)
    coef = np.linalg.solve(gram, z.T @ centered(y))
    return ((test - mean) / scale) @ coef + y.mean(0)


def mse(p: np.ndarray, y: np.ndarray) -> np.ndarray:
    return np.mean((p - y) ** 2, axis=0)


def r2(p: np.ndarray, y: np.ndarray, baseline: np.ndarray) -> np.ndarray:
    return 1 - mse(p, y) / np.maximum(mse(np.broadcast_to(baseline, y.shape), y), 1e-9)


def family(name: str) -> str:
    if name.startswith("own_cell") or name.startswith("other_cell"):
        return "cell"
    if name.startswith("move_") or name == "center_move":
        return "location"
    if name.startswith("copy_"):
        return "selfplay_outcome"
    if name.startswith("uniform_"):
        return "random_outcome"
    if name in ("own_complete", "stop"):
        return "ending"
    if name in ("own_open_line", "other_open_line"):
        return "threat"
    return name


def characterize(h, t, y, z, names):
    association = corr(h, y)
    col = np.abs(association).argmax(1)
    row = np.arange(len(col))
    slope = (centered(y[:, col]) * centered(h)).mean(0) / y[:, col].var(0).clip(min=1e-12)
    pred = h.mean(0) + (z[:, col] - y[:, col].mean(0)) * slope
    var = t.var(0)
    testcorr = corr(t, z)[row, col]
    groups = {}
    for group, ids in {
        "X_O_random": [3, 5],
        "X_O_copy": [0, 2],
        "end_seat": [9, 10, 11, 14],
        "choice_location": [8, 15, *[j for j, k in enumerate(names) if k.startswith("move_")]],
        "cells": [j for j, k in enumerate(names) if "_cell_" in k],
    }.items():
        g = linear(y[:, ids], h, z[:, ids])
        groups[group] = r2(g, t, h.mean(0)).tolist()
    pred_y = linear(h, y[:, :16], t)
    best = np.abs(association[:, :16]).argmax(0)
    single = np.column_stack(
        [linear(h[:, j : j + 1], y[:, c : c + 1], t[:, j : j + 1])[:, 0] for c, j in enumerate(best)]
    )
    meta = dict(
        labels=[names[j] for j in col],
        categories=[family(names[j]) for j in col],
        train_r=association[row, col].tolist(),
        test_r=testcorr.tolist(),
        unit_r2=r2(pred, t, h.mean(0)).tolist(),
        active=(t > 0).mean(0).tolist(),
        sd=np.sqrt(var).tolist(),
        groups=groups,
        concept_mse=mse(pred_y, z[:, :16]).tolist(),
        concept_r2=r2(pred_y, z[:, :16], y[:, :16].mean(0)).tolist(),
        single_concept_r2=r2(single, z[:, :16], y[:, :16].mean(0)).tolist(),
        concept_unit=best.tolist(),
    )
    return meta, col, slope


def tail(x, params):
    for w, b in params[:-1]:
        x = np.maximum(x @ w + b, 0)
    return (x @ params[-1][0] + params[-1][1])[..., 0]


def gradients(hs, params):
    grad = np.broadcast_to(params[-1][0][:, 0], hs[-1].shape)
    result = [grad]
    for j in range(len(hs) - 1, 0, -1):
        grad = (grad * (hs[j] > 0)) @ params[j][0].T
        result.append(grad)
    return result[::-1]


def choices(
    scores: np.ndarray, mask: np.ndarray, a: np.ndarray, new: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    n = len(a)
    work = scores.copy()
    work[np.arange(n), a] = new
    original = np.where(mask, scores, -np.inf)
    changed = np.where(mask, work, -np.inf)

    def rank(x):
        v = x[np.arange(n), a, None]
        before = np.arange(x.shape[1])[None, :] < a[:, None]
        return ((x > v) | ((x == v) & before)).sum(1)

    return changed.argmax(1) != original.argmax(1), rank(changed) - rank(original)


def intervention(
    layer,
    h,
    donor,
    grad,
    params,
    scores,
    mask,
    a,
    semantic_delta,
    seat,
    training_h,
    training_grad,
    assoc,
    rng,
):
    n, w = h.shape
    base = scores[np.arange(n), a]
    predicted = grad * (donor - h)
    semantic = grad * semantic_delta
    changes = np.zeros((n, w))
    flips = np.zeros((n, w))
    ranks = np.zeros((n, w))
    projected_flips = np.zeros((n, w))
    control = np.zeros((n, w))
    control_flips = np.zeros((n, w))
    mapping = np.roll(rng.permutation(w), 1)
    # Cyclic succession in a shuffled order gives every unit a distinct control when w>1.
    perm = np.empty(w, int)
    perm[mapping] = np.roll(mapping, 1)
    for j in range(w):
        edited = h.copy()
        edited[:, j] = donor[:, j]
        value = tail(edited, params)
        changes[:, j] = value - base
        flips[:, j], ranks[:, j] = choices(scores, mask, a, value)
        projected_flips[:, j], _ = choices(scores, mask, a, base + semantic[:, j])
        c = perm[j]
        delta = donor[:, j] - h[:, j]
        edited = h.copy()
        edited[:, c] += np.where(h[:, c] + delta >= 0, delta, np.abs(delta))
        other = tail(edited, params)
        control[:, j] = np.abs(other - base)
        control_flips[:, j], _ = choices(scores, mask, a, other)
    influence = np.mean(np.abs(training_grad), 0) * training_h.std(0)
    best = int(influence.argmax())
    units = list(dict.fromkeys([best, *np.abs(assoc[:, [0, 2, 3, 5]]).argmax(0).tolist()]))
    group = h.copy()
    group[:, units] = donor[:, units]
    group_value = tail(group, params)
    group_flip, group_rank = choices(scores, mask, a, group_value)
    out = dict(
        mean_abs=np.abs(changes).mean(0).tolist(),
        signed=changes.mean(0).tolist(),
        predicted_signed=predicted.mean(0).tolist(),
        semantic_signed=semantic.mean(0).tolist(),
        semantic_abs=np.abs(semantic).mean(0).tolist(),
        semantic_flips=projected_flips.mean(0).tolist(),
        semantic_same_sign=(np.sign(semantic) == np.sign(changes)).mean(0).tolist(),
        flips=flips.mean(0).tolist(),
        rank_change=np.abs(ranks).mean(0).tolist(),
        gradient_mae=np.abs(changes - predicted).mean(0).tolist(),
        semantic_mae=np.abs(changes - semantic).mean(0).tolist(),
        semantic_flip_error=np.abs(flips - projected_flips).mean(0).tolist(),
        control_abs=control.mean(0).tolist(),
        control_flips=control_flips.mean(0).tolist(),
        anchor=best,
        group=units,
        group_abs=float(np.abs(group_value - base).mean()),
        group_flips=float(group_flip.mean()),
        group_rank=float(np.abs(group_rank).mean()),
        cases=n,
    )
    for side in (0, 1):
        sel = seat == side
        if sel.any():
            out[f"seat{side}"] = dict(
                n=int(sel.sum()),
                signed=changes[sel].mean(0).tolist(),
                abs=np.abs(changes[sel]).mean(0).tolist(),
                flips=flips[sel].mean(0).tolist(),
            )
    return out


def trace(h, t, ht, tt, params, index, recipient, donor, rank_scores, mask, actions, base, random):
    """All incoming paths from a unit group to one downstream candidate; gate is recomputed."""
    w, b = params[index + 1]
    j = recipient
    impact = np.abs(w[:, j]) * h.std(0)
    selected = np.argsort(-impact)[: min(3, len(impact))]
    ref = random.choice(len(impact), len(selected), replace=False)
    delta = (t[donor] - t) * w[:, j]
    pre = t @ w[:, j] + b[j]
    result = {}
    for name, ids in (("selected", selected), ("control", ref)):
        dz = np.maximum(pre + delta[:, ids].sum(1), 0) - tt[:, j]
        altered = tt.copy()
        altered[:, j] += dz
        value = tail(altered, params[index + 2 :])
        flip, rank = choices(rank_scores, mask, actions, value)
        predicted = (pre > 0) * delta[:, ids].sum(1)
        result[name] = dict(
            units=ids.tolist(),
            recipient_change=float(np.abs(dz).mean()),
            predicted_mae=float(np.abs(predicted - dz).mean()),
            score_change=float(np.abs(value - base).mean()),
            flip=float(flip.mean()),
            rank=float(np.abs(rank).mean()),
        )
    result.update(
        recipient=int(j),
        population=len(impact),
        weights=w[:, j].tolist(),
        train_influence=impact.tolist(),
        cancellation=float((np.abs(delta).sum(1) - np.abs(delta.sum(1))).mean()),
    )
    return result
