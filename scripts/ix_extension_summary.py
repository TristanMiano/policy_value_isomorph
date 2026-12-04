"""Rebuild estimates and paired uncertainty from archived independent group records."""

import json
from collections import defaultdict
import numpy as np
from scipy.stats import rankdata

from ix_extension_data import (
    ANCESTORS,
    BUDGETS,
    MIDDLE,
    OUT,
    TARGET_FAMILIES,
    TARGETS,
    TEACHERS,
)
from phase_ix_statistics import estimate, export, holm
from ix_extension_records import read_record
from ix_extension_rankings import write_rankings

SOURCES = TEACHERS + ["cells", "menu", "random", "shared_matched", "shared_all"]
PANELS = {
    "legacy28": [*range(16), *range(32, 44)],
    "legacy27": [*range(1, 16), *range(32, 44)],
    "all44": list(range(44)),
    "other43": list(range(1, 44)),
    "fresh12": list(range(32, 44)),
    "reserved4": list(range(40, 44)),
}
CHECKS = [
    "low_to_optimal",
    "high_to_optimal",
    "exact_short_to_optimal",
    "low_to_exact_short",
    "high_to_exact_short",
]
ARM_LIST = [
    ("tictactoe", "sampled"),
    ("tictactoe", "exact"),
    ("connect4", "sampled"),
    ("reversi4", "sampled"),
]


def read_groups(game: str, arm: str, blocks: range) -> dict[str, np.ndarray]:
    arrays = defaultdict(list)
    for b in blocks:
        d = OUT / game / f"b{b:03d}"
        with read_record(d / arm / "group.npz") as g:
            for k in ["direct", "own", "curve", "chain", "deep", "random_middle"]:
                data = g[k]
                arrays[k].append(data[..., :6, 0].sum(-1) / 96)
                if k in ("own", "direct"):
                    arrays[k + "_outcomes"].append(data[..., :6, 1:4].sum(-2) / 96)
                if k == "direct":
                    for name, ix in [
                        ("empty", slice(6, 8)),
                        ("early", slice(0, 2)),
                        ("late", slice(4, 6)),
                    ]:
                        arrays[name].append(data[..., ix, 0].sum(-1) / 32)
            for k in [
                "primary",
                "source_loss",
                "middle_loss",
                "board_error",
                "direct_loss",
            ]:
                arrays[k].append(g[k])
        with read_record(d / "checks.npz") as checks:
            uniform = checks["uniform"][:, :96]
            arrays["uniform"].append(uniform[:, :, 0].mean(-1, dtype=float))
            arrays["uniform_wdl"].append(
                [(uniform[:, :, 1] == i).mean(-1) for i in (1, 0, -1)]
            )
            if game == "tictactoe":
                arrays["calibration"].append(checks["calibration"])
        with read_record(d / arm / "source_diagnostics.npz") as diagnostics:
            for k in diagnostics.files:
                arrays[k].append(diagnostics[k])
        if game == "tictactoe":
            with read_record(d / arm / "enumerated.npz") as exact:
                for k in ["held96", "held192", "initial"]:
                    arrays["enumerated_" + k].append(exact[k])
                for k in ["refitted_case_differences", "replay_cases"]:
                    arrays[k].append(exact[k])
                arrays["first_refit_differences"].append(
                    exact.get(
                        "first_refit_differences", exact["refitted_case_differences"]
                    )
                )
                previous = exact.get("previous_held96", exact["held96"])
                change = exact["held96"] - previous
                arrays["largest_recheck_shift"].append(np.max(np.abs(change)))
                arrays["other43_recheck_shift"].append(change[:32, 1:].mean(-1))
    return {k: np.stack(v) for k, v in arrays.items()}


def weights(ids, scheme, groups):
    labels = np.array(TARGET_FAMILIES)[ids]
    if scheme == "family":
        w = np.array([1 / sum(labels == f) for f in labels])
    elif scheme == "distinct":
        w = np.where(np.asarray(ids) >= 32, groups, 1)
    else:
        w = np.ones(len(ids))
    return w / w.sum()


def paired(info, x, y):
    return {
        **info,
        "score": float(np.mean(x)),
        "score_sd": float(np.std(x, ddof=1)),
        "reference": float(np.mean(y)),
        "reference_sd": float(np.std(y, ddof=1)),
        **estimate(x - y),
    }


def write_tables(blocks: range, destination) -> None:
    destination.mkdir(exist_ok=True)
    rankings = []
    own = []
    generations = []
    primary_rows = []
    calibration = []
    controls = []
    perjob = []
    byfamily = []
    measurements = []
    fitting = []
    calibration_comparison = []
    source_decisions = []
    exact_play = []
    rank_uncertainty = []
    replay = {}
    tictactoe_sample = None
    for game, arm in ARM_LIST:
        data = read_groups(game, arm, blocks)

        def keys(**more):
            return dict(game=game, arm=arm, **more)

        direct = data["direct"]
        # Every teacher is resampled on exactly the same independent groups.
        rng = np.random.default_rng(8715)
        sample_weights = rng.multinomial(
            len(blocks), np.full(len(blocks), 1 / len(blocks)), size=10000
        )
        for panel in ("all44", "other43"):
            block_scores = direct[:, :32, PANELS[panel]].mean(-1)
            draws = (sample_weights @ block_scores) / len(blocks)
            resampled_ranks = rankdata(-draws, method="average", axis=1)
            observed = rankdata(-block_scores.mean(0), method="average")
            for j, teacher in enumerate(TEACHERS):
                ranks = resampled_ranks[:, j]
                lo, median, hi = np.quantile(
                    ranks, [0.025, 0.5, 0.975], method="inverted_cdf"
                )
                rank_uncertainty.append(
                    keys(
                        panel=panel,
                        teacher=teacher,
                        observed_rank=observed[j],
                        rank_lo=lo,
                        rank_median=median,
                        rank_hi=hi,
                        first_draws=int((ranks == 1).sum()),
                        draws=len(draws),
                        independent_groups=len(blocks),
                    )
                )
        if game == "tictactoe":
            replay[arm] = {
                k: int(data[k].sum())
                for k in [
                    "first_refit_differences",
                    "refitted_case_differences",
                    "replay_cases",
                ]
            }
            replay[arm]["largest_single_group_teacher_job_prize_shift"] = float(
                data["largest_recheck_shift"].max()
            )
            replay[arm]["largest_pooled_other43_teacher_prize_shift"] = float(
                np.abs(data["other43_recheck_shift"].mean(0)).max()
            )
            for panel, ids in PANELS.items():
                for mode in ["held96", "held192", "initial"]:
                    v = data["enumerated_" + mode][:, :, ids].mean(-1)
                    limit = 16 if panel.startswith("legacy") else 32
                    rank = rankdata(-v[:, :limit].mean(0), method="average")
                    for j, name in enumerate(SOURCES):
                        if limit <= j < 32:
                            continue
                        exact_play.append(
                            paired(
                                keys(
                                    panel=panel,
                                    population=mode,
                                    teacher=name,
                                    rank=rank[j] if j < limit else "",
                                ),
                                v[:, j],
                                v[:, 0],
                            )
                        )
        for pop in ["direct", "empty", "early", "late"]:
            for panel, ids in PANELS.items():
                if pop != "direct" and panel not in ("other43", "fresh12"):
                    continue
                for scheme in (
                    ["job", "family", "distinct"]
                    if panel in ("other43", "all44", "legacy27")
                    else ["job"]
                ):
                    v = data[pop][:, :, ids] @ weights(ids, scheme, len(blocks))
                    limit = 16 if panel.startswith("legacy") else 32
                    rank = rankdata(-v[:, :limit].mean(0), method="average")
                    for j, name in enumerate(SOURCES):
                        if j >= limit and j < 32:
                            continue
                        row = paired(
                            keys(
                                population=pop,
                                panel=panel,
                                weight=scheme,
                                teacher=name,
                                rank=rank[j] if j < limit else "",
                            ),
                            v[:, j],
                            v[:, 0],
                        )
                        rankings.append(row)
        for j, name in enumerate(SOURCES):
            ids = [t for t in range(1, 44) if t != j]
            compare = direct[:, :, ids].mean(-1)
            controls.append(
                paired(
                    keys(teacher=name, comparison="common_jobs_drop_both"),
                    compare[:, j],
                    compare[:, 0],
                )
            )
            for fam in dict.fromkeys(TARGET_FAMILIES):
                ix = np.flatnonzero(
                    (np.array(TARGET_FAMILIES) == fam) & (np.arange(44) != 0)
                )
                v = direct[:, :, ix].mean(-1)
                byfamily.append(
                    paired(keys(teacher=name, family=fam), v[:, j], v[:, 0])
                )
            for t, name_t in enumerate(TARGETS):
                row = paired(
                    keys(teacher=name, target=name_t), direct[:, j, t], direct[:, 0, t]
                )
                for u, title in enumerate(["wins", "draws", "losses"]):
                    w = data["direct_outcomes"][:, j, t, u]
                    row[title] = w.mean()
                    row[title + "_sd"] = w.std(ddof=1)
                perjob.append(row)
        for j, name in enumerate(TEACHERS):
            row = paired(keys(teacher=name), data["own"][:, j], data["uniform"][:, j])
            for u, title in enumerate(["wins", "draws", "losses"]):
                w = data["own_outcomes"][:, j, u]
                row[title] = w.mean()
                row[title + "_sd"] = w.std(ddof=1)
                base = data["uniform_wdl"][:, u, j]
                row["uniform_" + title] = base.mean()
                row["uniform_" + title + "_sd"] = base.std(ddof=1)
            own.append(row)
            source_decisions.append(
                paired(
                    keys(teacher=name, comparison="uniform_minus_teacher_label_gap"),
                    data["uniform_label_gap"][:, j],
                    data["label_gap"][:, j],
                )
            )
            if game == "tictactoe":
                source_decisions.append(
                    paired(
                        keys(teacher=name, comparison="optimal_minus_played_prize"),
                        data["optimal_prize"][:, j],
                        data["own"][:, j],
                    )
                )
            loss = data["source_loss"][:, j]
            fitting.append(
                keys(
                    teacher=name,
                    fit=loss[:, 0].mean(),
                    fit_sd=loss[:, 0].std(ddof=1),
                    held=loss[:, 1].mean(),
                    held_sd=loss[:, 1].std(ddof=1),
                    n=len(blocks),
                )
            )
        if arm == "sampled":
            for j, title in enumerate(
                ["win_minus_lose", "win_minus_fork", "change_in_win_minus_cells"]
            ):
                primary_rows.append(
                    {**keys(comparison=title), **estimate(data["primary"][:, j])}
                )
        fractions = np.random.default_rng(916).integers(
            len(blocks), size=(10000, len(blocks))
        )
        curve = data["curve"]
        chain = data["chain"]
        for ai, ancestor in enumerate(ANCESTORS[:-1]):
            for ref in ["cells", "prize_a"]:
                if ancestor == ref:
                    continue
                r = ANCESTORS.index(ref)
                for bi, budget in enumerate(BUDGETS):
                    direct_score = curve[:, ai, bi].mean(-1)
                    direct_base = curve[:, r, bi].mean(-1)
                    d = direct_score - direct_base
                    for mi, middle in enumerate(
                        ["mean", *[TEACHERS[k] for k in MIDDLE]]
                    ):
                        score = (
                            chain[:, ai, bi].mean((1, 2))
                            if mi == 0
                            else chain[:, ai, bi, mi - 1].mean(-1)
                        )
                        base = (
                            chain[:, r, bi].mean((1, 2))
                            if mi == 0
                            else chain[:, r, bi, mi - 1].mean(-1)
                        )
                        k = keys(
                            ancestor=ancestor,
                            baseline=ref,
                            budget=budget,
                            middle=middle,
                        )
                        for generation, x, y in [
                            ("second", direct_score, direct_base),
                            ("third", score, base),
                            ("change", score - base, d),
                        ]:
                            if generation == "second" and mi:
                                continue
                            generations.append(
                                paired({**k, "generation": generation}, x, y)
                            )
                        if mi == 0 and ancestor == "win":
                            # Fieller's interval remains unbounded when the denominator is weak.
                            from scipy.stats import t

                            a, b = (score - base), d
                            cov = np.cov(a, b) / len(blocks)
                            q = t.ppf(0.975, len(blocks) - 1) ** 2
                            A = b.mean() ** 2 - q * cov[1, 1]
                            B = -2 * a.mean() * b.mean() + 2 * q * cov[0, 1]
                            C = a.mean() ** 2 - q * cov[0, 0]
                            disc = B * B - 4 * A * C
                            bounds = (
                                sorted(
                                    (
                                        (-B - np.sqrt(disc)) / (2 * A),
                                        (-B + np.sqrt(disc)) / (2 * A),
                                    )
                                )
                                if A != 0 and disc >= 0
                                else []
                            )
                            measurements.append(
                                {
                                    **k,
                                    "mean_ratio": a.mean() / b.mean()
                                    if b.mean()
                                    else None,
                                    "shape": "bounded"
                                    if A > 0 and bounds
                                    else "exterior"
                                    if A < 0 and bounds
                                    else "unbounded",
                                    "roots": bounds,
                                    "second_mean": b.mean(),
                                    "third_mean": a.mean(),
                                    "bootstrap_positive_denominator": (
                                        b[fractions].mean(1) > 0
                                    ).mean(),
                                }
                            )
        for tag in ["deep", "random_middle"]:
            v = data[tag].mean(-1)
            controls.append(
                paired(
                    keys(teacher="win", comparison=tag + "_vs_cells"), v[:, 0], v[:, 1]
                )
            )
        for ai, ancestor in enumerate(ANCESTORS[:-1]):
            for k, middle in enumerate(["first", *[TEACHERS[j] for j in MIDDLE]]):
                v = data["board_error"][:, :, k]
                controls.append(
                    paired(
                        keys(
                            teacher=ancestor,
                            comparison="board_reconstruction_vs_cells_" + middle,
                        ),
                        v[:, ai],
                        v[:, -1],
                    )
                )
        if game == "tictactoe":
            if arm == "sampled":
                tictactoe_sample = direct.copy()
                for k, name in enumerate(CHECKS):
                    for t in [-1, *range(44)]:
                        v = (
                            data["calibration"][:, k].mean(1)
                            if t < 0
                            else data["calibration"][:, k, t]
                        )
                        for m, metric in enumerate(
                            ["root_mean_square_error", "move_regret"]
                        ):
                            calibration.append(
                                dict(
                                    reference=name,
                                    target="all44" if t < 0 else TARGETS[t],
                                    metric=metric,
                                    **estimate(v[:, m]),
                                )
                            )
            else:
                for panel, ids in PANELS.items():
                    for j, name in enumerate(SOURCES):
                        calibration_comparison.append(
                            paired(
                                dict(panel=panel, teacher=name),
                                direct[:, j, ids].mean(-1),
                                tictactoe_sample[:, j, ids].mean(-1),
                            )
                        )
    for title, rows in [
        ("primary", primary_rows),
        ("rankings", rankings),
        ("sources", own),
        ("generations", generations),
        ("controls", controls),
        ("families", byfamily),
        ("per_target", perjob),
        ("exact_training", calibration_comparison),
        ("source_decisions", source_decisions),
        ("enumerated_play", exact_play),
    ]:
        holm(rows)
        export(destination / (title + ".tsv"), rows)
    export(destination / "label_error.tsv", calibration)
    export(destination / "fit.tsv", fitting)
    export(destination / "rank_uncertainty.tsv", rank_uncertainty)
    (destination / "retention.json").write_text(
        json.dumps(measurements, indent=2) + "\n"
    )
    inventory = dict(
        groups_per_game=len(blocks),
        group_ids=list(blocks),
        teachers=len(TEACHERS),
        fixed_jobs=32,
        new_jobs_per_group=12,
        held_starts_per_group=96,
        initial_starts_per_group=32,
        tic_tac_toe_direct_replay=replay,
    )
    (destination / "inventory.json").write_text(json.dumps(inventory, indent=2) + "\n")
    write_rankings(destination)


if __name__ == "__main__":
    allocation = json.loads((OUT / "allocation.json").read_text())
    write_tables(range(allocation["first"], allocation["last"] + 1), OUT / "summary")
