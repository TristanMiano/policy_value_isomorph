"""Recover next-token scores from explicitly different observation channels."""

from __future__ import annotations

from itertools import combinations, product

import numpy as np
from scipy.special import softmax

from .pendulum import ridge
from .sequence_policy import ColorSource

PAIRS = tuple(combinations(range(4), 2))

EYE = np.eye(4)


def features() -> np.ndarray:
    rows = []
    for first, second in product(range(4), repeat=2):
        for wording in range(2):
            for prefix in range(5):
                # Position identifies which printed request applies at the current step.
                rows.append(
                    np.r_[
                        EYE[first],
                        EYE[second],
                        EYE[second if prefix else first],
                        wording,
                        np.eye(5)[prefix],
                    ]
                )
    return np.array(rows).reshape(16, 2, 5, -1)


def partition(seed: int) -> tuple[np.ndarray, ...]:
    return tuple(np.split(np.random.default_rng(seed).permutation(16), [10, 12]))


def law(weights: np.ndarray) -> np.ndarray:
    return weights / weights.sum(-1, keepdims=True)


def joint(p: np.ndarray) -> np.ndarray:
    """Branch rows must be conditional on the first token at the same prompt."""
    return p[..., 0, :, None] * p[..., 1:, :]


def tv(p: np.ndarray, q: np.ndarray) -> np.ndarray:
    """Total variation is half the absolute mass difference summed over the final axis."""
    return 0.5 * abs(p - q).sum(axis=-1)


def observations(p: np.ndarray, mode: str, rng: np.random.Generator) -> np.ndarray:
    if mode == "native":
        target = p
    elif mode in ("draws", "draws6"):
        counts = rng.multinomial(6 if mode == "draws6" else 32, p.reshape(-1, 4)).reshape(p.shape)
        target = law(counts + 0.5)
    elif mode == "pairs":
        counts = np.ones_like(p)
        for a, b in PAIRS:
            choose_a = p[..., a] >= p[..., b]
            counts[..., a] += choose_a
            counts[..., b] += ~choose_a
        target = law(counts)
    elif mode in ("favorite", "one_wording"):
        target = law(0.5 + EYE[p.argmax(axis=-1)])
    else:
        raise ValueError(mode)
    logs = np.log(target)
    return logs - logs.mean(-1, keepdims=True)


def random_design(x: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    width = 24
    h = np.tanh(x @ rng.normal(0, 0.65, (x.shape[-1], width)) + rng.normal(0, 0.5, width))
    return np.concatenate((np.ones_like(x[..., :1]), x, h), axis=-1)


def regress(design: np.ndarray, target: np.ndarray, split, one_wording=False):
    train, validation, _ = split

    def flat(ids):
        d, y = design[ids], target[ids]
        if one_wording:
            d, y = d[:, :1], y[:, :1]
        return d.reshape(-1, d.shape[-1]), y.reshape(-1, y.shape[-1])

    x, y = flat(train)
    xv, yv = flat(validation)
    candidates = [ridge(x, y, penalty) for penalty in (0.01, 0.3, 3.0)]
    w = min(candidates, key=lambda v: np.mean((xv @ v - yv) ** 2))
    return design @ w, float(np.mean((x @ w - y) ** 2))


def token_scores(p, mode, data_seed, init_seed):
    split = partition(data_seed)
    design = random_design(features(), np.random.default_rng(init_seed))
    # Independent observation streams by request keep unseen histories out of fitting.
    target = np.zeros_like(p)
    for group in np.r_[split[0], split[1]]:
        rng = np.random.default_rng(np.random.SeedSequence([data_seed, int(group), 31]))
        seen = slice(0, 1) if mode == "one_wording" else slice(None)
        target[group, seen] = observations(p[group, seen], mode, rng)
    return regress(design, target, split, mode == "one_wording")


def ordering(scores, native):
    # Equal native weights have the same lower-ID tie convention as recovered scores.
    return np.mean(
        [(scores[..., a] >= scores[..., b]) == (native[..., a] >= native[..., b]) for a, b in PAIRS]
    )


def metrics(logits, p, test):
    q = softmax(logits[test], axis=-1)
    actual = p[test]
    favorite = actual.argmax(-1)
    removed = EYE[favorite].astype(bool)
    next_actual = np.where(removed, -np.inf, actual).argmax(-1)
    next_copy = np.where(removed, -np.inf, q).argmax(-1)
    change_error = 0.5 * abs((q[:, 1] - q[:, 0]) - (actual[:, 1] - actual[:, 0])).sum(-1)
    return dict(
        token_tv=float(tv(q, actual).mean()),
        favorite=float((q.argmax(-1) == favorite).mean()),
        next_choice=float((next_actual == next_copy).mean()),
        token_order=float(ordering(q, actual)),
        wording_change_error=float(change_error.mean()),
        sequence_tv=float(tv(joint(q).reshape(-1, 16), joint(actual).reshape(-1, 16)).mean()),
    )


def access_block(seed: int, modes=("one_wording", "favorite", "pairs", "draws", "native")) -> dict:
    p = law(ColorSource(seed).table())
    rows = []
    for split_id in range(2):
        data_seed = seed + 100 + 10 * split_id
        test = partition(data_seed)[2]
        for init in range(2):
            init_seed = data_seed + 2 + init
            scores = {}
            for mode in modes:
                logits, loss = token_scores(p, mode, data_seed, init_seed)
                scores[mode] = dict(**metrics(logits, p, test), training_mse=loss)
            rows.append(
                dict(
                    split=split_id,
                    init=init,
                    data_seed=data_seed,
                    init_seed=init_seed,
                    test=test.tolist(),
                    metrics=scores,
                )
            )
    return dict(seed=seed, rows=rows)


def budget_block(seed: int) -> dict:
    return access_block(seed, ("draws6", "pairs"))
