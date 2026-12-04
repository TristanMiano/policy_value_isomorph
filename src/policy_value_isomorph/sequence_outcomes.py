"""Scores on all complete outputs, with declared task utility kept separate from likelihood."""

from itertools import combinations

import numpy as np
from scipy.special import softmax

from .token_recovery import (
    ColorSource,
    features,
    joint,
    law,
    partition,
    random_design,
    regress,
    token_scores,
    tv,
)

OUTPUT_PAIRS = tuple(combinations(range(16), 2))


def continuation_fit(p, seed, init):
    full = joint(p).reshape(16, 2, 16)
    split = partition(seed)
    targets = np.zeros_like(full)
    for group in np.r_[split[0], split[1]]:
        rng = np.random.default_rng(np.random.SeedSequence([seed, int(group), 94]))
        counts = rng.multinomial(128, full[group])
        log_counts = np.log(counts + 0.5)
        targets[group] = log_counts - log_counts.mean(-1, keepdims=True)
    design = random_design(features()[:, :, 0], np.random.default_rng(init))
    logits, loss = regress(design, targets, split)
    return softmax(logits, axis=-1), loss


def greedy_path(p):
    first = p[..., 0, :].argmax(-1)
    second = np.take_along_axis(p[..., 1:, :].argmax(-1), first[..., None], axis=-1)[..., 0]
    return 4 * first + second


def forced_values(p, rewards):
    """Expected terminal reward for each forced first token if the given policy finishes."""
    return (p[..., 1:, :] * rewards).sum(axis=-1)


def trajectory_block(seed: int) -> dict:
    p = law(ColorSource(seed).table())
    truth = joint(p).reshape(16, 2, 16)
    rows = []
    for split_id in range(2):
        data_seed = seed + 100 + split_id * 10
        test = partition(data_seed)[2]
        native = truth[test]
        preferred = greedy_path(p[test])
        rewards = np.broadcast_to(np.eye(16)[test, None, :], native.shape)
        expected = forced_values(p[test], rewards.reshape(-1, 2, 4, 4))
        for init in range(2):
            init_seed = data_seed + 2 + init
            logits, token_loss = token_scores(p, "draws", data_seed, init_seed)
            copy = softmax(logits[test], axis=-1)
            token_product = joint(copy).reshape(native.shape)
            learned, loss = continuation_fit(p, data_seed, init_seed)
            methods = {}
            for name, dist, path in (
                ("native_product", native, native.argmax(-1)),
                ("token_product", token_product, token_product.argmax(-1)),
                ("joint_counts", learned[test], learned[test].argmax(-1)),
                ("native_greedy", None, preferred),
                ("outcome", None, 4 * expected.argmax(-1) + test[:, None] % 4),
            ):
                metrics = dict(
                    task_points=float(np.mean(path == test[:, None])),
                    greedy_agreement=float(np.mean(path == preferred)),
                    first_then_native=float(
                        np.take_along_axis(expected, (path // 4)[..., None], -1).mean()
                    ),
                )
                if dist is not None:
                    metrics["joint_tv"] = float(tv(dist, native).mean())
                    metrics["sequence_order"] = float(
                        np.mean(
                            [
                                (dist[..., a] >= dist[..., b]) == (native[..., a] >= native[..., b])
                                for a, b in OUTPUT_PAIRS
                            ]
                        )
                    )
                    metrics["sampled_task_points"] = float((dist * rewards).sum(-1).mean())
                if name == "joint_counts":
                    metrics["training_mse"] = loss
                if name == "token_product":
                    metrics["training_mse"] = token_loss
                methods[name] = metrics
            rows.append(
                dict(
                    split=split_id,
                    init=init,
                    data_seed=data_seed,
                    init_seed=init_seed,
                    test=test.tolist(),
                    metrics=methods,
                )
            )
    return dict(seed=seed, rows=rows)
