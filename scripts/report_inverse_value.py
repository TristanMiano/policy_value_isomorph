"""Freeze the independent source counts from the pilot, or summarize the finished paired study."""

import argparse
from itertools import combinations, product
import json
from pathlib import Path

import numpy as np
from scipy.stats import t

OUT = Path(__file__).resolve().parents[1] / "experiments/inverse_value"
GAMES = ("tictactoe", "connect4")
PRIMARY = list(
    product(
        ("inverse", "hard", "soft", "terminal", "path"),
        ("frequency", "vnm_Q"),
        ("win", "agreement"),
    )
)
METRICS = (
    "agreement",
    "win",
    "draw",
    "loss",
    "points",
    "self_win",
    "self_draw",
    "replacement",
    "planner_agreement",
    "fit_agreement",
    "return_mse",
    "return_regret",
    "mc_target_noise",
    "planner_mse",
    "training_loss",
    "validation_loss",
    "training_seconds",
    "microseconds_per_board",
    "training_boards",
    "validation_boards",
    "test_boards",
    "training_visits",
    "replacement_boards",
    "training_value_mse",
    "training_stop_loss",
    "actual_fit_roots",
    "actual_fit_edges",
)
NAMES = {
    "original": "Frozen original",
    "direct_V": "Direct visit V",
    "direct_Q": "Direct visit Q",
    "vnm_V": "Visit-only VNM V",
    "vnm_Q": "Visit-only VNM Q",
    "supplied_V": "Supplied-outcome VNM V",
    "frequency": "Matched immediate frequency",
    "clone": "Matched choice copying",
    "inverse": "Inverse soft value",
    "soft": "Entropy-regularized demonstration return",
    "hard": "VNM optimal demonstration return",
    "terminal": "VNM terminal-return network",
    "path": "VNM completed-path network",
    "teacher": "VNM planner student",
    "line_V": "Exploratory line-pattern VNM path V",
    "line_Q": "Exploratory line-pattern VNM path Q",
    "line_frequency": "Exploratory line-pattern frequency Q",
    "line_teacher": "Exploratory line-pattern VNM planner student V",
    "line_constant": "Exploratory constant terminal-score VNM V",
}


def source_means(game, ids, repair=False):
    result = []
    for i in ids:
        rows = json.loads((OUT / game / f"block_{i:02}.json").read_text())["rows"]
        if repair:
            for stage in ("repair", "control"):
                additional = json.loads(
                    (OUT / stage / game / f"block_{i:02}.json").read_text()
                )["rows"]
                rows += [r for r in additional if r["method"].startswith("line_")]
        methods = {}
        for name in dict.fromkeys(r["method"] for r in rows):
            group = [r for r in rows if r["method"] == name]
            assert sorted((r["split"], r["fit"]) for r in group) == [
                (0, 0),
                (0, 1),
                (1, 0),
                (1, 1),
            ]
            methods[name] = {
                k: float(np.mean([r[k] for r in group]))
                for k in METRICS
                if k in group[0]
            }
        result.append(methods)
    return result


def stats(values, game):
    x = np.array(values)
    groups = [x] if game == "tictactoe" else [x[::2], x[1::2]]
    variances = np.array([g.var(ddof=1) / len(g) / len(groups) ** 2 for g in groups])
    se = float(np.sqrt(variances.sum()))
    df = (
        float(
            variances.sum() ** 2
            / sum(v * v / (len(g) - 1) for v, g in zip(variances, groups))
        )
        if se
        else len(x) - 1
    )
    mu = float(np.mean([g.mean() for g in groups]))
    width = float(t.ppf(0.975, df) * se)
    return dict(
        n=len(x),
        mean=mu,
        sd=float(x.std(ddof=1)),
        range=[float(x.min()), float(x.max())],
        ci95=[mu - width, mu + width],
        se=se,
        df=df,
        p=float(2 * t.sf(abs(mu) / se, df)) if se else None,
    )


def adjust(rows):
    tested = sorted((r for r in rows if r["p"] is not None), key=lambda r: r["p"])
    prev = 0.0
    for i, row in enumerate(tested):
        prev = max(prev, min(1.0, row["p"] * (len(tested) - i)))
        row["adjusted_p"] = prev


def delta(blocks, m, ref, k):
    return [b[m][k] - b[ref][k] for b in blocks]


def plan():
    record = {
        "pilot_blocks": list(range(6)),
        "original_target_half_width": 0.08,
        "target_half_width": 0.04,
        "confirmation_blocks": {},
        "planning": {},
    }
    for game, cap in zip(GAMES, (24, 16)):
        blocks = source_means(game, range(6))
        rows = []
        for m, ref, k in PRIMARY:
            s = stats(delta(blocks, m, ref, k), game)

            def half(n):
                # Each stratum is enlarged in proportion. Welch degrees of freedom
                # scale with its degrees of freedom at equal allocation.
                pilot_per = 6 if game == "tictactoe" else 3
                new_per = n if game == "tictactoe" else n // 2
                df = s["df"] * (new_per - 1) / (pilot_per - 1)
                return float(t.ppf(0.975, df) * s["se"] * np.sqrt(6 / n))

            n = next(
                (
                    n
                    for n in range(12, cap + 1, 2)
                    if half(n) <= record["target_half_width"]
                ),
                cap,
            )
            rows.append(
                dict(
                    method=m,
                    reference=ref,
                    metric=k,
                    pilot_sd=s["sd"],
                    n=n,
                    expected_half_width=half(n),
                )
            )
        count = max(r["n"] for r in rows)
        record["planning"][game] = rows
        record["confirmation_blocks"][game] = list(range(8, 8 + count))
    dest = OUT / "design.json"
    if dest.exists():
        stored = json.loads(dest.read_text())
        for game, rows in record["planning"].items():
            for row, fixed in zip(rows, stored["planning"][game], strict=True):
                # Quantile functions in different SciPy builds can differ in their last decimals.
                for key in ("expected_half_width", "pilot_sd"):
                    np.testing.assert_allclose(row[key], fixed[key], atol=1e-11, rtol=1e-10)
                    row[key] = fixed[key]
        if stored != record:
            raise RuntimeError("confirmation design differs from the frozen plan")
    else:
        dest.write_text(json.dumps(record, indent=2) + "\n")
    print(record["confirmation_blocks"])


def report():
    design = json.loads((OUT / "design.json").read_text())
    summaries = {}
    primary = []
    secondary = []
    exploratory = []
    for g in GAMES:
        blocks = source_means(g, design["confirmation_blocks"][g], repair=True)
        means = {
            m: {k: stats([b[m][k] for b in blocks], g) for k in v}
            for m, v in blocks[0].items()
        }
        for metrics in means.values():
            for v in metrics.values():
                v.pop("p")
        summaries[g] = means
        for m, ref, k in PRIMARY:
            primary.append(
                dict(
                    game=g,
                    method=m,
                    reference=ref,
                    metric=k,
                    **stats(delta(blocks, m, ref, k), g),
                )
            )
        for m, ref in combinations(NAMES, 2):
            for k in (
                "agreement",
                "win",
                "replacement",
                "planner_agreement",
                "planner_mse",
                "draw",
                "loss",
                "points",
                "self_draw",
            ):
                if k in means[m] and k in means[ref]:
                    family = (
                        exploratory
                        if m.startswith("line_") or ref.startswith("line_")
                        else secondary
                    )
                    family.append(
                        dict(
                            game=g,
                            method=m,
                            reference=ref,
                            metric=k,
                            **stats(delta(blocks, m, ref, k), g),
                        )
                    )
    adjust(primary)
    adjust(secondary)
    adjust(exploratory)
    endgames = json.loads((OUT / "connect4_endgames.json").read_text())
    late = {}
    late_tests = []
    for m in ("hard", "soft"):
        measures = {}
        for key in ("mse", "immediate_oracle_mse", "gap", "mean_optimal_score"):
            measures[key] = [
                np.mean([r[key] for r in block["rows"] if r["method"] == m])
                for block in sorted(endgames, key=lambda x: x["block"])
            ]
        late[m] = {k: stats(values, "connect4") for k, values in measures.items()}
        for v in late[m].values():
            v.pop("p")
        late_tests.append(
            dict(
                method=m,
                **stats(
                    np.subtract(measures["mse"], measures["immediate_oracle_mse"]),
                    "connect4",
                ),
            )
        )
    adjust(late_tests)
    (OUT / "summary.json").write_text(
        json.dumps(
            dict(
                methods=summaries,
                primary=primary,
                secondary=secondary,
                exploratory=exploratory,
                connect4_late=late,
                connect4_late_comparisons=late_tests,
            ),
            indent=1,
            allow_nan=False,
        )
        + "\n"
    )
    lines = [
        "# Directly learned return measurements",
        "",
        "A frozen original is the network whose highest-scoring legal move we observe. V scores the board after a candidate move. Q can additionally distinguish which move led there. Direct selection takes the highest predicted move frequency. Von Neumann–Morgenstern (VNM) selection maximizes a declared expected utility. Visit-only VNM scores the final move by its signed discounted frequency under uniform continuation by both seats, taking the square root before discounting. The supplied-outcome reference adds game payoffs and uses tactical continuations.",
        "",
        "Matched frequency fits immediate move fractions. Choice copying fits the probability of a demonstrated move. Inverse soft value fits a long-run score while penalizing its implied reward. Demonstration-return learners reward demonstrated examples and give zero to uniformly explored examples, with a uniform opponent. The optimal version maximizes the subsequent score and the entropy-regularized version rewards remaining close to uniform. Terminal-return learns the visit-only VNM utility by looking one turn ahead during training. Completed-path learns its average over complete training paths. A planner student learns the historical Q planner's scores. Line-pattern networks count all straight-line board patterns and also learn when play stops. The constant control gives every final move the same unsigned score. All fitted learners choose their highest legal score.",
        "",
        "Agreement is the fraction of withheld moves matching the frozen original. External wins, draws and losses count both seats and four equally weighted opponent groups. Self draws count play against an exact copy. Replacement agreement compares the second choice after removing the original favorite. Planner agreement counts the same move as the archived visit-only Q planner. Means and sample standard deviations (±) summarize four fits per independent original. Each game has its own table. Percentages use 100 times the fraction. Protocol and report define each player's rule. [Methods, populations and loss definitions](DESIGN.md) · [Interpretation](README.md)",
        "",
    ]
    for g in GAMES:
        methods = summaries[g]
        n = methods["original"]["win"]["n"]
        lines.extend(
            [
                f"## {g}, {n} independent originals",
                "",
                "| Player | Agreement % | Win % | Draw % | Loss % | Self draws % | Replacement % | Planner agreement % |",
                "|---|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for m, label in NAMES.items():

            def cell(k, scale=100):
                if k not in methods[m]:
                    return "—"
                row = methods[m][k]
                return f"{scale * row['mean']:.2f} ± {scale * row['sd']:.2f}"

            lines.append(
                "| "
                + label
                + " | "
                + " | ".join(
                    cell(k)
                    for k in (
                        "agreement",
                        "win",
                        "draw",
                        "loss",
                        "self_draw",
                        "replacement",
                        "planner_agreement",
                    )
                )
                + " |"
            )
        lines += [
            "",
            "### Fitting and held-out value errors",
            "",
            "Training loss is in each method’s own units. Value error averages squared errors across legal moves and then boards. All terminal-utility rows, including the constant control and the planner students, are compared to the same terminal-frequency return computed using the original's actual final choices. The optimal demonstration-return rows use their respective hard or entropy-regularized targets. Planner error instead uses the historical Q planner's scores on the same boards. The Connect Four terminal-value error uses two independent path samples to remove evaluation-noise bias. Scoring time is microseconds per board in batched network evaluation, including the line-pattern encoding where used and excluding preparation of the initial board tensor.",
            "",
            "| Method | Training loss | Validation loss | Training agreement % | Value error | Planner error | Batched µs/board |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
        for m in (m for m in NAMES if "training_loss" in methods[m]):

            def measured(k, s=1):
                row = methods[m].get(k)
                return (
                    "—"
                    if row is None
                    else f"{s * row['mean']:.4g} ± {s * row['sd']:.3g}"
                )

            lines.append(
                "| "
                + NAMES[m]
                + " | "
                + " | ".join(
                    measured(k, s)
                    for k, s in (
                        ("training_loss", 1),
                        ("validation_loss", 1),
                        ("fit_agreement", 100),
                        ("return_mse", 1),
                        ("planner_mse", 1),
                        ("microseconds_per_board", 1),
                    )
                )
                + " |"
            )
        lines += [
            "",
            "### Planned paired changes in percentage points",
            "",
            "A paired change subtracts the reference within original. The 95% interval describes uncertainty in the mean across originals. The two-sided p-value is the probability under a zero-mean reference of a difference at least as extreme. Holm adjusts all planned comparisons across both games. The machine-readable summary also gives the secondary family of paired comparisons, including comparisons among new methods and with the historical direct networks.",
            "",
            "| Method minus reference | Measure | Change ± spread | 95% interval | Raw / adjusted p |",
            "|---|---|---:|---:|---:|",
        ]
        for row in primary:
            if row["game"] == g:
                lo, hi = row["ci95"]
                lines.append(
                    f"| {NAMES[row['method']]} minus {NAMES[row['reference']]} | {row['metric']} | {100 * row['mean']:+.2f} ± {100 * row['sd']:.2f} | [{100 * lo:+.2f}, {100 * hi:+.2f}] | {row['p']:.3g} / {row['adjusted_p']:.3g} |"
                )
        lines.append("")
    (OUT / "results.md").write_text("\n".join(lines), encoding="utf8")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=("plan", "report"))
    args = p.parse_args()
    (plan if args.stage == "plan" else report)()
