"""Cross independent candidate menus and independent score-model initializations on the same data."""

import numpy as np
from scipy.special import softmax

from .sequence_outcomes import OUTPUT_PAIRS
from .sequence_policy import ColorSource
from .token_recovery import PAIRS, joint, law, partition, token_scores, tv


def ranks_disagree(left, right, pairs):
    return float(
        np.mean(
            [(left[..., a] >= left[..., b]) != (right[..., a] >= right[..., b]) for a, b in pairs]
        )
    )


def sensitivity(p, q):
    jp, jq = joint(p).reshape(-1, 2, 16), joint(q).reshape(-1, 2, 16)
    p_shift = tv(jp[:, 0], jp[:, 1])
    q_shift = tv(jq[:, 0], jq[:, 1])
    return dict(
        generated_tv=float(tv(jp, jq).mean()),
        token_order_disagreement=ranks_disagree(p, q, PAIRS),
        sequence_order_disagreement=ranks_disagree(jp, jq, OUTPUT_PAIRS),
        wording_distance_change=float(abs(p_shift - q_shift).mean()),
    )


def variance_parts(cells):
    """Exact within-design variance over two menu x two fit choices for each output probability."""
    grand = cells.mean(axis=(0, 1), keepdims=True)
    menu = cells.mean(axis=1, keepdims=True) - grand
    fit = cells.mean(axis=0, keepdims=True) - grand
    interaction = cells - grand - menu - fit
    return {
        name: float(np.mean(x**2))
        for name, x in (
            ("menu_main", menu),
            ("fit_main", fit),
            ("interaction", interaction),
            ("total", cells - grand),
        )
    }


def stability_block(seed):
    native = law(ColorSource(seed).table())
    rows = []
    for split in range(2):
        ds = seed + 100 + split * 10
        test = partition(ds)[2]
        p = native[test]
        fits = [token_scores(native, "draws", ds, ds + 2 + i) for i in range(2)]
        scores = [score[test] for score, _ in fits]
        masks = [
            np.arange(4) != np.random.default_rng(ds + 5 + j).integers(4, size=(*p.shape[:-1], 1))
            for j in range(2)
        ]
        q = np.array(
            [[softmax(np.where(mask, s, -np.inf), axis=-1) for s in scores] for mask in masks]
        )
        parts = variance_parts(joint(q))
        for j, mask in enumerate(masks):
            for i in range(2):
                restricted = q[j, i]
                full = softmax(scores[i], axis=-1)
                results = {
                    "vary_menu": sensitivity(q[0, i], q[1, i]),
                    "vary_fit": sensitivity(q[j, 0], q[j, 1]),
                }
                for name, value in parts.items():
                    results[name] = {"probability_variance": value}
                for name, estimate in (("restricted_fit", restricted), ("all_tokens", full)):
                    results[name] = {f"native_{k}": v for k, v in sensitivity(estimate, p).items()}
                    results[name]["training_mse"] = fits[i][1]
                results["restricted_fit"]["omitted_token_mass"] = float((p * ~mask).sum(-1).mean())
                results["restricted_fit"]["same_support_token_tv"] = float(
                    tv(restricted, law(p * mask)).mean()
                )
                rows.append(
                    dict(
                        split=split,
                        init=i,
                        menu=j,
                        data_seed=ds,
                        init_seed=ds + 2 + i,
                        menu_seed=ds + 5 + j,
                        test=test.tolist(),
                        metrics=results,
                    )
                )
    return dict(seed=seed, rows=rows)
