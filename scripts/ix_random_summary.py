"""Matched teaching ranks, random-draw comparisons and original-player diagnostics."""

import json

import numpy as np
from scipy.stats import binomtest, rankdata
from ix_extension_data import OUT as HISTORICAL
from ix_extension_records import read_record
from ix_extension_reward_similarity import counts_for_pair
from ix_random_records import read_group
from ix_random_control import OUT, GAMES, NAMES, PANELS
from phase_ix_statistics import estimate, export, holm

LABEL = {
    "tictactoe": "Tic-tac-toe",
    "connect4": "Connect Four",
    "reversi4": "4×4 Reversi",
}
FAMILIES = {
    "ending": slice(1, 16),
    "running": slice(16, 32),
    "all random": slice(1, 32),
}
JOBS = {
    "original 44": ("scores", slice(None)),
    "other 43": ("scores", slice(1, None)),
    "fresh 12": ("scores", slice(32, 44)),
    "random 31": ("random_jobs", slice(1, 32)),
    "random ending 15": ("random_jobs", slice(1, 16)),
    "random running 16": ("random_jobs", slice(16, 32)),
}


def fmt(r, digits=5):
    return f"{r['mean']:.{digits}f} ± {r['sd']:.{digits}f}"


def ci(r, digits=5):
    return f"[{r['lo']:.{digits}f}, {r['hi']:.{digits}f}]"


def table(columns, rows):
    return "\n".join(
        [
            "| " + " | ".join(columns) + " |",
            "|" + "|".join("---" for _ in columns) + "|",
            *["| " + " | ".join(map(str, row)) + " |" for row in rows],
        ]
    )


def pct_beaten(scores):
    diff = scores[:, :1] - scores[:, 1:]
    return 100 * ((diff > 0) + 0.5 * (diff == 0)).mean(1)


def similarity(games, seats):
    rates = []
    for seat in (0, 1):
        subset = games[:, seats == seat]
        np.testing.assert_array_equal(
            subset[:, :, 1], np.broadcast_to(subset[0, :, 1], subset[:, :, 1].shape)
        )
        strict, tied, n = counts_for_pair(subset[:, :, 0], subset[0, :, 1], 1, -1)
        rates.append((strict + tied / 2) / n)
    return 100 * np.mean(rates, axis=0)


def distribution_placement(ranks):
    """Uncertainty across independently drawn reward maps on the same evaluation groups."""
    rows = []
    for g in GAMES:
        selected = {
            r["reward"]: r["score"]
            for r in ranks
            if r["game"] == g and r["jobs"] == "original 44"
        }
        for family, ix in list(FAMILIES.items())[:2]:
            competitors = np.array([selected[name] for name in NAMES[ix]])
            won = int((selected["Winning"] > competitors).sum())
            tied = int((selected["Winning"] == competitors).sum())
            test = binomtest(won, len(competitors), p=0.5)
            # Two 97.5% intervals give simultaneous coverage of at least 95%
            # for the two families, including the all-wins observation.
            bounds = test.proportion_ci(confidence_level=0.975, method="exact")
            rows.append(
                dict(
                    game=g,
                    family=family,
                    outscored=won,
                    ties=tied,
                    maps=len(competitors),
                    percent=100 * won / len(competitors),
                    lo=100 * bounds.low,
                    hi=100 * bounds.high,
                    p=test.pvalue,
                )
            )
    holm(rows)
    return rows


def write_results():
    alloc = json.loads((OUT / "allocation.json").read_text())
    replication = json.loads((OUT / "replication.json").read_text())
    groups = range(alloc["first"], replication["last"] + 1)
    n = len(groups)
    cohorts = {
        "initial": slice(0, alloc["n"]),
        "replication": slice(alloc["n"], None),
        "pooled": slice(None),
    }
    stage_scores, stage_ranks, stage_places = [], [], []
    stage_generators = {stage: np.random.default_rng(79013) for stage in cohorts}
    ranks, contrasts, places, controls, historical = [], [], [], [], {}
    followups = []
    fixed_similarity = {}
    for game in GAMES:
        study = []
        originals = []
        for b in groups:
            with read_group(OUT / "records" / game / f"b{b:03d}.npz") as f:
                study.append(dict(f))
            with read_record(
                HISTORICAL / game / f"b{b:03d}" / "sampled" / "group.npz"
            ) as f:
                originals.append(f["direct"][:32, :, :6, 0].sum(2) / 96)
        original = np.stack(originals)
        old_scores = original.mean(2)
        this_win = np.stack([d["fixed_scores"][0, :, 0] for d in study])
        historical[game] = dict(
            structured_rank=float(rankdata(-old_scores.mean(0))[0]),
            structured_rank_by_stage={
                stage: float(rankdata(-old_scores[subset].mean(0))[0])
                for stage, subset in cohorts.items()
            },
            largest_job_difference=float(np.abs(this_win - original[:, 0]).max()),
        )
        draws_by_stage = {}
        for stage, subset in cohorts.items():
            size = len(groups[subset])
            draws_by_stage[stage] = (
                stage_generators[stage].multinomial(
                    size, np.ones(size) / size, size=10000
                )
                / size
            )
        for panel in PANELS:

            def values(key):
                return np.stack([d[panel + "_" + key] for d in study])

            prizes = {key: values(key)[:, :, :, 0] for key in ("scores", "random_jobs")}
            means = {
                job: prizes[key][:, :, subset].mean(2)
                for job, (key, subset) in JOBS.items()
            }
            for job, scores in means.items():
                if job in ("original 44", "random 31", "other 43"):
                    for stage, picked in cohorts.items():
                        sample = scores[picked]
                        num = len(sample)
                        if panel == "fixed":
                            boot_ranks = rankdata(
                                -(draws_by_stage[stage] @ sample), axis=1
                            )
                            rank_bounds = np.quantile(
                                boot_ranks, [0.025, 0.975], axis=0, method="nearest"
                            )
                            for i, rank in enumerate(rankdata(-sample.mean(0))):
                                stage_ranks.append(
                                    dict(
                                        game=game,
                                        stage=stage,
                                        jobs=job,
                                        reward=NAMES[i],
                                        rank=rank,
                                        rank_lo=rank_bounds[0, i],
                                        rank_hi=rank_bounds[1, i],
                                        n=num,
                                    )
                                )
                        else:
                            beaten = estimate(pct_beaten(sample))
                            del beaten["p"]
                            stage_places.append(
                                dict(game=game, stage=stage, jobs=job, **beaten)
                            )
                            for family, ix in list(FAMILIES.items())[:2]:
                                stage_scores.append(
                                    dict(
                                        game=game,
                                        stage=stage,
                                        jobs=job,
                                        family=family,
                                        **estimate(
                                            sample[:, 0] - sample[:, ix].mean(1)
                                        ),
                                    )
                                )
                if panel == "redrawn" and job == "original 44":
                    beaten = pct_beaten(scores)
                    for question, values_paired in [
                        (
                            "random teachers outscored minus 50 percentage points",
                            beaten - 50,
                        ),
                        (
                            "percent outscored with random teachers minus historical teachers",
                            beaten - pct_beaten(old_scores),
                        ),
                        (
                            "winning minus median random teacher in each run",
                            scores[:, 0] - np.median(scores[:, 1:], axis=1),
                        ),
                        (
                            "running minus ending-only teacher prize",
                            scores[:, 16:].mean(1) - scores[:, 1:16].mean(1),
                        ),
                    ]:
                        followups.append(
                            dict(
                                game=game,
                                comparison=question,
                                **estimate(values_paired),
                            )
                        )
                if panel == "fixed":
                    ordered = rankdata(-scores.mean(0))
                    boot = rankdata(-(draws_by_stage["pooled"] @ scores), axis=1)
                    bounds = np.quantile(boot, [0.025, 0.975], axis=0, method="nearest")
                    for i in range(32):
                        d = estimate(scores[:, 0] - scores[:, i])
                        ranks.append(
                            dict(
                                game=game,
                                jobs=job,
                                reward=NAMES[i],
                                rank=ordered[i],
                                rank_lo=bounds[0, i],
                                rank_hi=bounds[1, i],
                                score=scores[:, i].mean(),
                                score_sd=scores[:, i].std(ddof=1),
                                **d,
                            )
                        )
                for name, ix in FAMILIES.items():
                    reference = scores[:, ix].mean(1)
                    contrasts.append(
                        dict(
                            game=game,
                            panel=panel,
                            jobs=job,
                            family=name,
                            winning=scores[:, 0].mean(),
                            winning_sd=scores[:, 0].std(ddof=1),
                            random=reference.mean(),
                            random_sd=reference.std(ddof=1),
                            **estimate(scores[:, 0] - reference),
                        )
                    )
                rank = rankdata(-scores, axis=1)[:, 0]
                for measure, array in [
                    ("percent beaten", pct_beaten(scores)),
                    ("rank within run", rank),
                    (
                        "percent of runs strictly first",
                        100 * (scores[:, 0] > scores[:, 1:].max(1)),
                    ),
                ]:
                    places.append(
                        dict(
                            game=game,
                            panel=panel,
                            jobs=job,
                            measure=measure,
                            minimum=array.min(),
                            maximum=array.max(),
                            **estimate(array),
                        )
                    )
            own, uniform, loss = values("own"), values("uniform"), values("source_loss")
            sim = np.stack([similarity(g, d["seats"]) for g, d in zip(uniform, study)])
            if panel == "fixed":
                fixed_similarity[game] = sim
            for name, ix in [("winning", slice(0, 1)), *list(FAMILIES.items())[:2]]:
                for measure, array in [
                    ("uniform win-over-loss ordering (%)", sim),
                    ("trained ordinary wins (%)", 100 * (own[:, :, :, 1] == 1).mean(2)),
                    (
                        "own prize minus uniform prize",
                        (own[:, :, :, 0] - uniform[:, :, :, 0]).mean(2, dtype=float),
                    ),
                    ("training squared error", loss[:, :, 0]),
                    ("withheld squared error", loss[:, :, 1]),
                ]:
                    controls.append(
                        dict(
                            game=game,
                            panel=panel,
                            family=name,
                            measure=measure,
                            **estimate(array[:, ix].mean(1)),
                        )
                    )
    primary = [
        r
        for r in contrasts
        if (r["panel"], r["jobs"]) == ("redrawn", "original 44")
        and r["family"] != "all random"
    ]
    secondary = [x for x in contrasts if x not in primary]
    holm(primary)
    holm(secondary)
    holm(followups)
    distribution = distribution_placement(ranks)
    for stage in cohorts:
        holm(
            [
                r
                for r in stage_scores
                if r["stage"] == stage and r["jobs"] == "original 44"
            ]
        )
        holm(
            [
                r
                for r in stage_scores
                if r["stage"] == stage and r["jobs"] != "original 44"
            ]
        )
    # Placements and diagnostic levels are descriptive. Tests against explicit
    # reference values are recorded in the paired and follow-up comparisons.
    for r in places + controls:
        del r["p"]
    for r in primary:
        r["test_family"] = "six primary contrasts"
    for r in secondary:
        r["test_family"] = "secondary contrasts"
    for r in ranks:
        r["p_holm"] = "NA"
        similarity_groups = fixed_similarity[r["game"]][:, NAMES.index(r["reward"])]
        r["similarity_percent"] = similarity_groups.mean()
        r["similarity_sd"] = similarity_groups.std(ddof=1)
    holm([r for r in ranks if r["reward"] != "Winning"])
    tables = {
        "fixed_ranks": ranks,
        "paired_comparisons": contrasts,
        "within_run_placement": places,
        "source_diagnostics": controls,
        "panel_and_timing": followups,
        "distribution_placement": distribution,
        "stage_mean_differences": stage_scores,
        "stage_ranks": stage_ranks,
        "stage_percent_outscored": stage_places,
    }
    for fname, rs in tables.items():
        export(OUT / (fname + ".tsv"), rs)
    (OUT / "historical_check.json").write_text(json.dumps(historical, indent=2) + "\n")
    write_stages(tables, historical, cohorts)
    write_report(tables, historical, n)


def rowfor(rs, **kwargs):
    return next(r for r in rs if all(r[k] == v for k, v in kwargs.items()))


def showrank(r):
    return f"{r['rank']:g} [{r['rank_lo']:g}, {r['rank_hi']:g}]"


def write_stages(tables, historical, cohorts):
    stage_ranks = tables["stage_ranks"]
    stage_places = tables["stage_percent_outscored"]
    stage_scores = tables["stage_mean_differences"]
    stage_table = []
    for g in GAMES:
        for stage in cohorts:
            r = rowfor(
                stage_ranks, game=g, stage=stage, jobs="original 44", reward="Winning"
            )
            place = rowfor(stage_places, game=g, stage=stage, jobs="original 44")
            effects = [
                rowfor(stage_scores, game=g, stage=stage, jobs="original 44", family=f)
                for f in ("ending", "running")
            ]
            stage_table.append(
                [
                    LABEL[g],
                    stage,
                    r["n"],
                    f"{historical[g]['structured_rank_by_stage'][stage]:g}",
                    showrank(r),
                    fmt(place, 1) + " " + ci(place, 1),
                    *[
                        fmt(e) + " " + ci(e) + f", p = {e['p_holm']:.3g}"
                        for e in effects
                    ],
                ]
            )
    stages_doc = [
        "# Initial confirmation and independent replication",
        "Ordinary winning pays +1 for a win, zero for a draw and −1 for a loss. Each teaching reward trained an original player. We ranked teachers by the mean prize that their students earned on 44 later goals. The historical rank uses the earlier set of teachers on identical groups. The fixed random rank compares winning with 15 randomly assigned ending rewards and 16 that also pay during the game, held constant across groups. Its 95% range jointly resamples complete groups 10,000 times. A separate set of 31 random competitors was drawn in every group. The fraction outscored measures winning’s position among these in individual runs.",
        "The initial study used groups 100–147. The replication uses independent boards, trained networks, opponents, and fresh reward draws from groups 148–371. The fixed comparison set is shared. The combined rows include both studies. For each newly drawn random family, the table gives winning’s advantage in mean student prize ± the group standard deviation, an individual paired 95% interval, and the p-value adjusted for the six planned contrasts within that stage. [Initial allocation](allocation.json) · [Replication allocation](replication.json)",
        table(
            [
                "Game",
                "Study",
                "Groups",
                "Historical rank / 32",
                "Fixed random rank / 32 [95% range]",
                "Redrawn teachers outscored (%) ± spread [95% interval]",
                "Winning minus ending-only teachers",
                "Winning minus running teachers",
            ],
            stage_table,
        ),
        "[Raw and adjusted p-values](stage_mean_differences.tsv) · [Every fixed-panel rank by study and later goals](stage_ranks.tsv) · [Within-run placements by study](stage_percent_outscored.tsv)",
    ]
    (OUT / "replication.md").write_text(
        "\n\n".join(stages_doc) + "\n", encoding="utf-8"
    )


def write_report(tables, historical, n):
    ranks = tables["fixed_ranks"]
    contrasts = tables["paired_comparisons"]
    places = tables["within_run_placement"]
    controls = tables["source_diagnostics"]
    followups = tables["panel_and_timing"]
    distribution = tables["distribution_placement"]
    primary = [r for r in contrasts if r["test_family"] == "six primary contrasts"]
    fixed = sorted(
        [r for r in ranks if r["jobs"] == "original 44"],
        key=lambda r: (GAMES.index(r["game"]), r["rank"]),
    )
    doc = [
        "# Winning against 31 randomly assigned teaching rewards",
        f"A teaching reward pays the first player. Its student uses the teacher’s frozen first hidden layer and 128 example boards to learn a later goal. Teaching rank orders the mean prize students earned across 44 equally weighted later goals, including ordinary winning. Each of {n} independent confirmation groups tested each teacher on the same 96 withheld starts per later goal against an opponent choosing uniformly among legal moves. Both seats have equal weight. Individual group results average the actual payouts on those games. A disjoint pilot of five groups per game selected 48 initial confirmation groups. After examining those results, we fixed an independent replication using all 224 remaining historical groups. The main tables combine both studies so that every comparison uses the full 272 earlier repetitions. [Initial and independent replication results](replication.md) · [Study design and training procedure](DESIGN.md) · [Pilot and precision allocation](allocation.json)",
        "Winning pays +1 for an ordinary win, zero for a draw and −1 for a loss. Each of 15 ending-only rewards assigns an arbitrary fixed number between −1 and +1 to every final position and seat. Each of 16 running rewards makes an independent assignment to every intermediate and final position and seat. It pays 0.6 times the intermediate prize, reduces the weight of each later payment by a factor of 0.8, and pays the ending prize at full remaining weight. On any prescribed path both families have mean zero and variance one third across random maps. Their expected payouts and their spread can change when a player chooses which path to follow. A fixed panel uses the same 31 maps across all groups. A redrawn panel uses 31 new maps in every group. The fixed and redrawn panels share boards, opponents, later jobs, and initial weights.",
        "## Where did winning rank?",
        "Rank 1 has the largest mean student prize. The central 95% rank range resamples the independent groups together for all teachers 10,000 times. The historical column reranks the 32 earlier, mostly hand-designed teachers on these same confirmation groups. The redrawn column measures the percentage of the 31 random teachers that winning outscored within a single run, counting ties as half. Its 95% interval covers the average across new groups of maps and fits. These two rankings average over different sources of variation.",
    ]

    def fixedwin(game, job):
        return rowfor(ranks, game=game, jobs=job, reward="Winning")

    summary = []
    for game in GAMES:
        w = fixedwin(game, "original 44")
        p = rowfor(
            places,
            game=game,
            jobs="original 44",
            panel="redrawn",
            measure="percent beaten",
        )
        summary.append(
            [
                LABEL[game],
                f"{historical[game]['structured_rank']:g}",
                showrank(w),
                f"{w['score']:.5f} ± {w['score_sd']:.5f}",
                fmt(p, 1) + " " + ci(p, 1),
            ]
        )
    doc.append(
        table(
            [
                "Game",
                "Historical rank / 32",
                "Fixed random panel rank / 32 [95% range]",
                "Winning’s mean prize ± spread",
                "Redrawn random teachers outscored, mean % ± spread [95% interval]",
            ],
            summary,
        )
    )
    doc.append(
        "Each dot in the figure marks winning’s rank among 32 teachers. The bars show how far that rank moved across resamples. The first two rows of each panel use identical later goals and change the other 31 teachers. The third row changes the students to independent random goals.\n\n![Winning’s teaching rank under three choices of teaching and later rewards](teaching_rank.png)"
    )
    distribution_table = []
    for g in GAMES:
        maps = [r for r in distribution if r["game"] == g]
        count = sum(r["outscored"] for r in maps)
        lo, hi = [sum(r[k] * r["maps"] for r in maps) / 31 for k in ("lo", "hi")]
        distribution_table.append(
            [
                LABEL[g],
                *[f"{r['outscored']} / {r['maps']}" for r in maps],
                f"{100 * count / 31:.1f}% [{lo:.1f}, {hi:.1f}]",
            ]
        )
    doc.extend(
        [
            "## Where is winning in the distribution of random rewards?",
            "Here each of the fixed 31 maps contributes one observation. We average student prize across all 272 groups for each map, then count how many maps winning strictly outscored. To estimate placement among other possible maps, hold those 272 sets of boards, network starts, opponents and student jobs fixed. Take a new teacher from the ending family with probability 15/31 and from the running family with probability 16/31. The last column estimates the percentage of such teachers that winning would outscore. Its conservative 95% interval combines two exact 97.5% binomial intervals with those family weights. This covers uncertainty from sampling just 31 maps, including cases where all sampled maps fall below winning. The earlier rank ranges instead vary the experimental groups. [Counts, intervals and tests against 50% within each family](distribution_placement.tsv)",
            table(
                [
                    "Game",
                    "Ending maps outscored",
                    "Running maps outscored",
                    "Estimated random maps outscored [95% interval]",
                ],
                distribution_table,
            ),
        ]
    )
    doc.extend(
        [
            "## How large was the advantage?",
            "These six planned comparisons subtract the average student prize for one redrawn family from the winning teacher’s student prize in each matched group. Values are group means ± sample standard deviations. A 95% confidence interval estimates the mean paired difference. The two-sided p-value measures extremeness under a zero-mean reference, and Holm adjustment accounts for all six comparisons. [Numerical comparisons on every target set](paired_comparisons.tsv)",
            table(
                [
                    "Game",
                    "Random teaching family",
                    "Winning prize",
                    "Random prize",
                    "Winning minus random [95% interval]",
                    "p / adjusted p",
                ],
                [
                    [
                        LABEL[r["game"]],
                        r["family"],
                        f"{r['winning']:.5f} ± {r['winning_sd']:.5f}",
                        f"{r['random']:.5f} ± {r['random_sd']:.5f}",
                        fmt(r) + " " + ci(r),
                        f"{r['p']:.3g} / {r['p_holm']:.3g}",
                    ]
                    for r in primary
                ],
            ),
        ]
    )
    doc.append(
        "Across the same 272 groups, winning ranked first, second and eighteenth among the historical rewards in the three games. Replaying winning on these groups reproduced every archived mean student prize for all 44 jobs. The table below measures how much the fraction of teachers winning outscored changed when replacing the original competitors with newly drawn random teachers. It also compares the student prizes earned from random running and ending-only teachers directly. These are paired results on the original 44 student jobs. Holm adjustment covers twelve follow-up contrasts across games, including comparisons against the median random teacher and the 50% placement reference. [All twelve estimates and p-values](panel_and_timing.tsv)"
    )
    doc.append(
        table(
            [
                "Game",
                "Change in teachers outscored, percentage points ± spread [95% interval]",
                "Adjusted p",
                "Running minus ending-only teacher, prize ± spread [95% interval]",
                "Adjusted p",
            ],
            [
                [
                    LABEL[g],
                    fmt(a, 1) + " " + ci(a, 1),
                    f"{a['p_holm']:.3g}",
                    fmt(b) + " " + ci(b),
                    f"{b['p_holm']:.3g}",
                ]
                for g in GAMES
                for a in [
                    rowfor(
                        followups,
                        game=g,
                        comparison="percent outscored with random teachers minus historical teachers",
                    )
                ]
                for b in [
                    rowfor(
                        followups,
                        game=g,
                        comparison="running minus ending-only teacher prize",
                    )
                ]
            ],
        )
    )
    doc.extend(
        [
            "## What changed when later goals changed?",
            "The other 43 remove winning from every teacher’s later goals. The fresh 12 are the extension’s two newly drawn jobs in each of six families of objectives. The random 31 are independently assigned ending and running rewards from a third set of seeds, shared across teachers. Separate averages give equal weight to each of these 31 jobs, to only the 15 ending jobs or to only the 16 running jobs. [Every fixed-panel rank and paired score difference](fixed_ranks.tsv) · [Placement in individual training runs](within_run_placement.tsv)",
            table(
                [
                    "Game",
                    "Later goals",
                    "Winning rank / 32 [95% range]",
                    "Winning minus all redrawn teachers, prize ± spread [95% interval]",
                    "Adjusted p",
                ],
                [
                    [
                        LABEL[g],
                        j,
                        showrank(fixedwin(g, j)),
                        fmt(r) + " " + ci(r),
                        f"{r['p_holm']:.3g}",
                    ]
                    for g in GAMES
                    for j in JOBS
                    for r in [
                        rowfor(
                            contrasts,
                            game=g,
                            panel="redrawn",
                            jobs=j,
                            family="all random",
                        )
                    ]
                ],
            ),
        ]
    )
    doc += [
        "## What did the originals learn?",
        "Win–loss ordering compares prizes on uniform-versus-uniform games, pairing a won game with a lost one within the same seat and group and giving half credit for equal prizes. Own-prize gain measures what the trained teacher earned above uniformly random moves on matched starts and opponents, in the teacher’s own prize units. An original chooses its legal action with the greatest predicted prize, breaking ties by the lowest move index. These measurements average the newly drawn teachers within each family and then across groups. The fitting loss is mean squared prediction error in simulated action-prize units squared, weighted equally per board and equally per legal move within that board. [Repetition spreads and intervals](source_diagnostics.tsv)",
        table(
            [
                "Game",
                "Teaching family",
                "Win–loss ordering (%)",
                "Trained ordinary win rate (%)",
                "Own-prize gain over uniform",
                "Training error",
                "Withheld error",
            ],
            [
                [
                    LABEL[g],
                    f,
                    *[
                        fmt(
                            rowfor(
                                controls, game=g, panel="redrawn", family=f, measure=m
                            ),
                            d,
                        )
                        for m, d in [
                            ("uniform win-over-loss ordering (%)", 1),
                            ("trained ordinary wins (%)", 1),
                            ("own prize minus uniform prize", 4),
                            ("training squared error", 4),
                            ("withheld squared error", 4),
                        ]
                    ],
                ]
                for g in GAMES
                for f in ("winning", "ending", "running")
            ],
        ),
    ]
    doc += [
        "## Full ranking for each fixed panel",
        "Ending 01–15 and Running 01–16 identify individual independently drawn maps, fixed across repeats within each game. The percentage column scores the ordering of wins over losses on identical uniform plays. All scores below use the 44 historical later jobs. Intervals and adjusted p-values for the paired prize differences are in the numerical file. [All ranking comparisons](fixed_ranks.tsv)",
    ]
    for g in GAMES:
        doc += [
            "### " + LABEL[g],
            table(
                [
                    "Rank [95% range]",
                    "Reward",
                    "Student prize ± spread",
                    "Win–loss ordering (%) ± spread",
                ],
                [
                    [
                        showrank(r),
                        r["reward"],
                        f"{r['score']:.5f} ± {r['score_sd']:.5f}",
                        f"{r['similarity_percent']:.1f} ± {r['similarity_sd']:.1f}",
                    ]
                    for r in fixed
                    if r["game"] == g
                ],
            ),
        ]
    doc += [
        "## Scope and reproduction",
        "Reversi illustrates the difference between a high rank and a large advantage. The winning teacher beat every fixed random map on the pooled mean, including the second-place ending-only map by 0.00031 ± 0.00941 prize units (paired 95% interval −0.00082 to +0.00143, adjusted p = 1). In the independent replication alone it ranked second. In individual runs with fresh maps, it outscored 55.0 ± 28.3% of the random teachers. Compared with the original hand-selected set on exactly the same runs, its share of competitors outscored increased by 5.2 ± 13.6 percentage points (95% interval 3.6 to 6.8).",
        "For tic-tac-toe, Connect Four and Reversi in order, winning’s teaching ranks on the original 44 later goals were "
        + ", ".join(str(int(fixedwin(g, "original 44")["rank"])) for g in GAMES)
        + ". When the students themselves faced independent arbitrary rewards, the respective ranks were "
        + ", ".join(str(int(fixedwin(g, "random 31")["rank"])) for g in GAMES)
        + ". Both the distribution of competing teaching rewards and the distribution of later goals affect the interpretation.",
        "Some arbitrary scoring rules were difficult to learn from 1,024 boards. In Connect Four the original teachers’ gains in their own prize over uniform play were "
        + " and ".join(
            fmt(
                rowfor(
                    controls,
                    game="connect4",
                    panel="redrawn",
                    family=f,
                    measure="own prize minus uniform prize",
                ),
                4,
            )
            for f in ("ending", "running")
        )
        + " for ending-only and running rewards. The teaching comparison includes what the original can learn under its fixed training budget as well as what a later student can reuse.",
        f"The experiment estimates placement within two specified distributions of board rewards. A random assignment to every board favors unrelated payments on nearby positions. Other ways to sample rewards can favor symmetry, board patterns, opponents, history or a different time horizon. The original rank and the control rank concern the same three games, this learner, and this opponent. Each game's redrawn comparison used {31 * n:,} distinct teaching maps. Reward draws and board collections varied together in this comparison. A single-run placement also includes network and game variation. [Earlier ranked rewards beside their similarity](../phase_ix_extension/summary/rank_and_similarity.md)",
        "From the repository root with the Phase IX dependencies installed on Linux or WSL, run the following commands in order. The first two generate the pilot and its confirmation allocation. Confirmation refits the teachers, then fits and plays the students. The summary reads saved records without refitting.",
        "```sh\npython scripts/ix_random_control.py pilot\npython scripts/ix_random_control.py allocate\npython scripts/ix_random_control.py confirm\npython scripts/ix_random_control.py replicate\npython scripts/ix_random_records.py\npython scripts/ix_random_summary.py\npython scripts/ix_random_figure.py\n```",
        "The first 48 and pilot groups have individual files. The 224 later groups are packaged in lossless 16-group ZIP archives which the summary reads directly. Each game/group record stores both sets of map seeds, the independent later-job seeds for confirmation, evaluation boards, seats and opponent seeds, the original and uniform players' single-game returns, fitting losses, and the student results for each teacher and later job. Student result columns are mean prize, win rate, draw rate, loss rate and mean remaining turns over the 96 held starts. Confirmation group 100 retains all teacher and student networks for both panels. In each example directory, load the original with `phase_ix_fit.restore` on `single.npz`. In `students.npz`, select the teacher index in `first`, apply its affine map and a rectifier, then select teacher and later goal in `final` (historical jobs) or `random_final` (random jobs). The last input column of each layer is its bias. Run `python scripts/ix_random_replay.py` to reload all examples, replay them on their archived starts, and verify their results. [Group records](records) · [Fitted examples](examples) · [Comparison with the archived winning player](historical_check.json)",
    ]
    (OUT / "README.md").write_text("\n\n".join(doc) + "\n", encoding="utf-8")


if __name__ == "__main__":
    write_results()
