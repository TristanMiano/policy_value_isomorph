"""Review the Phase IX common-target comparisons from the individual fit records."""

import hashlib
import json
from pathlib import Path
import numpy as np
from scipy.stats import rankdata
from phase_ix_statistics import estimate, export, holm

ROOT = Path(__file__).resolve().parents[1] / "experiments/phase_ix"
DEST = ROOT / "checkpoint_j"


def load_runs(plan):
    """Select the locked reader and starting population, retaining all four paired fits."""
    returns, primary, ancestry = [], [], []
    for block in plan["blocks"]:
        with np.load(ROOT / "blocks" / f"block_{block}.npz") as rec:
            teachers = rec["teachers"].tolist()
            groups = rec["families"].tolist()
            targets = rec["target_names"].tolist()
            cached = rec["values"][:, plan["layer"], 0, 1, :, :, 0]
        four, checks, chains = [], [], []
        for split in range(plan["splits"]):
            for start in range(plan["source_starts"]):
                run = ROOT / "ordinary" / f"b{block}_s{split}_i{start}"
                matrix = run / "matrix_confirm"
                with np.load(matrix / "reference.npz") as ref:
                    assert (
                        targets == ref["names"].tolist()
                        and groups == ref["groups"].tolist()
                    )
                    budget = ref["budgets"].tolist().index(plan["target_budget"])
                scores = []
                for teacher in teachers:
                    with np.load(matrix / f"{teacher}.npz") as reader:
                        scores.append(reader["affine"][plan["layer"], budget, :, :, 0])
                both_starts = np.array(scores, dtype=np.float64)
                four.append(both_starts)
                scores = both_starts[:, :, 1]
                fixed_common = panel_weights(
                    groups, range(2, 16), True, False, len(plan["blocks"])
                )
                with np.load(run / "recursive_confirm.npz") as chain:
                    names = chain["sources"].tolist()
                    winning, raw, shared, prize = [
                        names.index(x)
                        for x in ("win", "cells", "shared_matched", "prize_a")
                    ]
                    before = chain["direct"][:, 16:, 1, 0].astype(float).mean(axis=1)
                    after = (
                        chain["trained"][:, :, :, 16:, 1, 0]
                        .astype(float)
                        .mean(axis=(1, 2, 3))
                    )
                    np.testing.assert_allclose(
                        before,
                        scores[[teachers.index(n) for n in names], 16:].mean(1),
                        atol=1e-7,
                    )
                    checks.append(
                        [
                            fixed_common @ (scores[0] - scores[1]),
                            before[winning] - before[raw],
                            before[winning] - before[shared],
                            after[winning] - after[raw] - before[winning] + before[raw],
                        ]
                    )
                    chains.append(
                        [before[winning] - before[prize], after[winning] - after[prize]]
                    )
        np.testing.assert_allclose(np.mean(four, axis=0), cached, rtol=0, atol=2e-7)
        returns.append(four)
        primary.append(50 * np.mean(checks, axis=0))
        ancestry.append(50 * np.mean(chains, axis=0))
    return (
        teachers,
        targets,
        groups,
        np.array(returns),
        np.array(primary),
        np.array(ancestry),
    )


def panel_weights(families, ids, equal_family, distinct, n_blocks):
    """Contribution of each target column to a block's group-paired estimate."""
    ids = np.array(list(ids))
    weights = np.zeros(len(families))
    weights[ids] = np.where((ids >= 16) & distinct, n_blocks, 1)
    if equal_family:
        labels = np.asarray(families)
        for group in set(labels[ids]):
            where = labels == group
            weights[where] /= weights[where].sum()
    return weights / weights.sum()


def main():
    plan = json.loads((ROOT / "confirmation.json").read_text())
    teachers, targets, families, fits, primary, chains = load_runs(plan)
    both_starts = fits.mean(axis=1)
    returns = both_starts[:, :, :, 1]
    n = len(returns)
    frozen = json.loads((ROOT / "summary/inference.json").read_text())
    np.testing.assert_allclose(primary, frozen["block_values"], atol=6e-6, rtol=0)
    retention = chains[:, 1].mean() / chains[:, 0].mean()
    np.testing.assert_allclose(
        retention, frozen["lineage_ratio"]["prize_a"]["mean"], atol=1e-6
    )
    panels = {
        "fixed_16": range(16),
        "fixed_15_without_win": range(1, 16),
        "fresh_12": range(16, 28),
        "all_28_per_group": range(28),
        "other_27_per_group": range(1, 28),
        "distinct_400": range(28),
        "distinct_399_without_win": range(1, 28),
    }
    rows, contrasts, weights, block_scores = [], [], [], []
    for panel, ids in panels.items():
        for weighting in ("equal_rule", "equal_family"):
            w = panel_weights(
                families,
                ids,
                weighting == "equal_family",
                panel.startswith("distinct"),
                n,
            )
            scores = returns @ w
            order = rankdata(-scores.mean(0), method="min")
            single = rankdata(-scores[:, :16].mean(0), method="min")
            for j in ids:
                weights.append(
                    dict(
                        panel=panel, weighting=weighting, target=targets[j], weight=w[j]
                    )
                )
            for t, name in enumerate(teachers):
                score = estimate(scores[:, t])
                rows.append(
                    dict(
                        panel=panel,
                        weighting=weighting,
                        teacher=name,
                        raw_return=score["mean"],
                        sd=score["sd"],
                        lo=score["lo"],
                        hi=score["hi"],
                        n=n,
                        individual_rank=int(single[t]) if t < 16 else "",
                        rank_with_controls=int(order[t]),
                    )
                )
                for b, x in zip(plan["blocks"], scores[:, t]):
                    block_scores.append(
                        dict(
                            panel=panel,
                            weighting=weighting,
                            teacher=name,
                            block=b,
                            raw_return=x,
                        )
                    )
                if name != "win":
                    contrasts.append(
                        dict(
                            panel=panel,
                            weighting=weighting,
                            reference=name,
                            **estimate(50 * (scores[:, 0] - scores[:, t])),
                        )
                    )
    holm(contrasts)
    for filename, records in (
        ("rankings", rows),
        ("winning_contrasts", contrasts),
        ("target_weights", weights),
        ("paired_groups", block_scores),
    ):
        export(DEST / (filename + ".tsv"), records)

    # Additional sensitivities. Removing both teachers' own targets gives a common
    # comparison within a pair, although the target set changes between pairs.
    pair_rows = []
    for count in (16, 28):
        for t, name in enumerate(teachers[1:16], start=1):
            others = [j for j in range(1, count) if j != t]
            for weighting in ("equal_rule", "equal_family"):
                w = panel_weights(
                    families, others, weighting == "equal_family", False, n
                )
                pair_rows.append(
                    dict(
                        common_targets=len(others),
                        weighting=weighting,
                        reference=name,
                        **estimate(50 * ((returns[:, 0] - returns[:, t]) @ w)),
                    )
                )
    holm(pair_rows)
    export(DEST / "both_own_targets_removed.tsv", pair_rows)
    empty_rows = []
    for panel, ids in panels.items():
        w = panel_weights(families, ids, False, panel.startswith("distinct"), n)
        empty = both_starts[:, :, :, 0] @ w
        highest = rankdata(-empty[:, :16].mean(0), method="min")
        for j, name in enumerate(teachers[:16]):
            empty_rows.append(
                dict(
                    panel=panel,
                    teacher=name,
                    rank=int(highest[j]),
                    raw_return=empty[:, j].mean(),
                    sd_return=empty[:, j].std(ddof=1),
                    **estimate(50 * (empty[:, 0] - empty[:, j])),
                )
            )
    holm(empty_rows)
    export(DEST / "empty_starts.tsv", empty_rows)

    # Each fixed rule recurs across groups. Each fresh draw belongs to exactly one group.
    individual = returns[:, :16]
    fixed = individual[:, :, :16].mean(0)
    fixed_rows = []
    for col in range(16):
        ranks = rankdata(-fixed[:, col], method="min")
        winner = int(fixed[:, col].argmax())
        fixed_rows.append(
            dict(
                target=targets[col],
                leader=teachers[winner],
                winning_rank=int(ranks[0]),
                winning_return=fixed[0, col],
                leading_return=fixed[winner, col],
            )
        )
    export(DEST / "fixed_target_leaders.tsv", fixed_rows)
    fresh = individual[:, :, 16:]
    top = fresh == fresh.max(1, keepdims=True)
    shares = (top / top.sum(1, keepdims=True)).mean(2)
    rate_rows = []
    for i, name in enumerate(teachers[:16]):
        rate = estimate(100 * shares[:, i])
        rate_rows.append(
            dict(
                teacher=name,
                leading_draws=int(top[:, i].sum()),
                **{key: rate[key] for key in ("mean", "sd", "lo", "hi", "n")},
            )
        )
    export(DEST / "fresh_target_leaders.tsv", rate_rows)
    fixed_tables = None
    fresh_tables = set()
    for block in plan["blocks"]:
        with np.load(ROOT / "panels" / f"ordinary_{block}.npz") as archive:
            assert targets == archive["names"].tolist()
            hashes = [
                hashlib.sha256(rule.tobytes()).hexdigest()
                for rule in archive["terminal"]
            ]
        if fixed_tables is None:
            fixed_tables = hashes[:16]
        assert fixed_tables == hashes[:16]
        fresh_tables.update(hashes[16:])
    assert len(set(fixed_tables) | fresh_tables) == 16 + 12 * n
    audit = dict(
        groups=n,
        distinct_reward_tables=len(set(fixed_tables) | fresh_tables),
        source_partition_fits=n * fits.shape[1],
        targets_in_each_group=returns.shape[-1],
        fixed_targets_winning_led=sum(r["winning_rank"] == 1 for r in fixed_rows),
        fresh_leaders_tied=int((top.sum(1) > 1).sum()),
        fresh_draws=int(top.shape[0] * top.shape[2]),
        largest_primary_discrepancy_points=float(
            abs(primary - frozen["block_values"]).max()
        ),
        ratio_over_random_ancestor=float(retention),
        primary_precision=[
            dict(
                contrast=v["comparison"],
                planned_halfwidth_points=100 * desired,
                observed_halfwidth_points=(v["hi"] - v["lo"]) / 2,
            )
            for v, desired in zip(frozen["primary"], plan["precision"])
        ],
    )
    (DEST / "trace.json").write_text(json.dumps(audit, indent=2) + "\n")
    np.savez_compressed(
        DEST / "fit_returns.npz",
        groups=plan["blocks"],
        teachers=teachers,
        targets=targets,
        families=families,
        populations=["empty", "held_nonempty"],
        raw_return=fits,
        primary_group_points=primary,
        winning_minus_prize_a=chains,
    )


if __name__ == "__main__":
    main()
