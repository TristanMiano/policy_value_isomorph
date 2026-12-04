"""Supplement the main answer with calibration, coverage and terminal-rule measurements."""

import json
import numpy as np
from phase_ix_fit import folder
from phase_ix_statistics import estimate, summary, interval, export, holm


def details(d, out, cond):
    from phase_ix_publish import tab, LABEL, fmt

    a = d["values"]
    b = a.shape[0]
    ix = d["teachers"].index("cells")

    def ref(key):
        return fmt(cond[key])

    def score(key):
        return d["rob_" + key + "_transfer"][:, :, 16:, 1, 0].mean((1, 2))

    def loads(key):
        return d["rob_" + key]

    def point(key):
        return summary(loads(key))

    sections = [
        "# Transfer, exposure and source quality",
        "A reward pays a scalar prize on the last tic-tac-toe board. A source learns one prize. A target player learns a new prize using only the source’s frozen hidden activities. Return is the target prize earned in a complete game against an opponent choosing uniformly among legal moves. Raw payoff is in units from −1 to +1. Advantages and regrets below use percentage points of this two-unit span. For each table, mean ± SD gives the mean and sample standard deviation over the independent confirmation groups. Brackets give individual 95% intervals for paired differences under a Student t model. The main report defines each reward and control. [Reward definitions and study design](results.md#rewards-players-and-repeats)",
        "## What the players actually earned",
        "A win means that the learner's seat completed the winning line under ordinary stopping. A draw is a full board with neither seat winning. A loss is the remaining probability. These happen even when the player's assigned prize rewards a different outcome. New prizes, both seats and the six families receive equal weight. The best possible and uniform-move returns use exact game calculations for the same starts.",
        tab(
            [
                "Teacher or reference",
                "Starting position",
                "Target prize, mean ± SD",
                "Ordinary wins (%)",
                "Draws (%)",
                "Losses (%)",
            ],
            [
                (
                    LABEL[s],
                    lab,
                    summary(v[:, 0]),
                    summary(100 * v[:, 1]),
                    summary(100 * v[:, 2]),
                    summary(100 * (1 - v[:, 1] - v[:, 2])),
                )
                for s in ("win", "lose", "weighted_cells", "cells", "shared_matched")
                for p, lab in enumerate(("empty", "held, nonempty"))
                for v in [a[:, d["teachers"].index(s), 0, 0, 1, 16:, p].mean(1)]
            ],
        ),
        tab(
            [
                "Starting population",
                "Uniform expected prize",
                "Best possible prize",
                "Available improvement over uniform",
            ],
            [
                (lab, summary(r[:, 0]), summary(r[:, 1]), summary(r[:, 1] - r[:, 0]))
                for p, lab in enumerate(("empty", "held, nonempty"))
                for r in [d["reference"][:, 16:, p, :].mean(1)]
            ],
        ),
        "The fraction of the possible improvement achieved divides earned minus uniform payoff by best possible minus uniform payoff. Division uses each target and start separately. A constant target has an undefined fraction. The full arrays carry both exact references in each repeat, with every matrix cell, and the [aggregate arrays](all_cells.npz) give means and spreads. A fixed list of randomly generated prizes is used during development. Fresh prizes are independently redrawn for each confirmation group.",
        "## How much labeled data and which layer?",
        "An affine reader fits one weighted sum plus an intercept per move. The nonlinear reader also learns 32 hidden activities and uses two random initializations. Inputs are calibrated on the permitted fitting roots. Regularization shrinks an affine reader’s coefficients. A rectified hidden activity clips a negative weighted sum to zero. Each teacher has four such hidden layers, all of width 64 in the main comparison. The table gives the winning teacher’s advantage over raw cells with the same kind of reader, on the twelve new prizes. Every layer–budget combination and the average area under the curve on a log board-count scale are in the [learning table](learning.tsv).",
        tab(
            [
                "Source hidden layer",
                "Reader",
                "32 boards",
                "128 boards",
                "512 boards",
                "All fitting boards",
            ],
            [
                (
                    l + 1,
                    hname,
                    *[
                        interval(
                            50
                            * (
                                a[:, 0, l, h, k, 16:, 1, 0]
                                - a[:, ix, 0, h, k, 16:, 1, 0]
                            ).mean(1)
                        )
                        for k in range(4)
                    ],
                )
                for l in range(4)
                for h, hname in enumerate(("Affine", "Nonlinear"))
            ],
        ),
        "## What the sources learned",
        "Exact action-value training minimizes the mean squared difference between predicted and exact move payoffs. Each board counts equally and divides its weight equally among legal moves. It uses exact values without visit counts or outcome sampling. Choice training minimizes negative log probability averaged over all equally optimal legal moves. Joint training adds that loss to the action-value squared error. Adam updates weights using running estimates of the gradient and its squared size. The four 64-unit hidden layers receive 128 boards per update at learning rate 0.002. The standard source checkpoint is update 640. Source loss files also record validation boards withheld from the updates.",
        tab(
            [
                "What source training predicted",
                "Fitting loss, mean ± SD",
                "Validation loss, mean ± SD",
            ],
            [
                (label, ref(key + " on fitting"), ref(key + " on validation"))
                for label, key in [
                    ("Action payoffs (squared payoff units)", "value squared error"),
                    (
                        "Move distribution (natural-log units)",
                        "choice negative log probability",
                    ),
                    ("Both (sum of the two losses)", "joint summed loss"),
                ]
            ],
        ),
        tab(
            [
                "Value-source updates",
                "Mean own regret (span points)",
                "Mean fresh target return",
                "Fresh difference from update 640 (span points)",
            ],
            [
                (
                    steps,
                    summary(
                        50
                        * (
                            d["reference"][:, :16, 1, 1]
                            - loads(f"q64_{steps}_own")[:, :, 1, 0]
                        ).mean(1)
                    ),
                    summary(score(f"q64_{steps}")),
                    interval(50 * (score(f"q64_{steps}") - score("q64_640"))),
                )
                for steps in (64, 256, 640, 1280)
            ],
        ),
        "For comparable source playing strengths we took a choice or joint fit’s own regret, found the two surrounding regrets across the four value-training checkpoints of the same reward and repeat, and linearly interpolated the corresponding downstream returns. This comparison is descriptive and only includes overlaps in observed regret. Matching which sources reached the same performance can change the composition. [Counts included per group and objective](matched_source_regret.tsv)",
        tab(
            ["Change at matched source regret", "Downstream difference in span points"],
            [
                (key.split(" minus")[0], fmt(v))
                for key, v in cond.items()
                if "interpolated" in key
            ],
        ),
        "Centered linear alignment compares the relative geometry of hidden activities on the same boards. It ranges from zero to one, with one meaning the centered inner-product structures are proportional. The table averages the 16 teaching rewards, the first 256 withheld decision boards ordered by placement count then board code, and the two board partitions. The independently initialized same-objective pairs calibrate the cross-objective comparison.",
        tab(
            [
                "Layer",
                "Two value fits",
                "Two choice fits",
                "Value and choice",
                "Cross minus mean within-objective",
            ],
            [
                (
                    l,
                    *[
                        ref(f"alignment {key} layer {l}")
                        for key in ("values", "choices", "cross")
                    ],
                    ref(f"cross minus average within layer {l}"),
                )
                for l in range(1, 5)
            ],
        ),
        "## Coverage during play",
        "Each collection pays for 12,288 actual placements per teacher, across eight rounds and 64 parallel game streams. Half the streams start in either focal seat and the focal seat alternates when new games start. With at least nine moves left in a round, starts are half empty and half uniformly drawn from the permitted nonterminal fitting boards. Shorter remaining budgets use positions that can finish in time. Only focal actions on fitting boards enter the sampled-payoff squared-error loss. Shared-experience training uses one common collection per split; exchanged experience takes the collection made by the teacher seven entries later in the circular registry. Each update uses 128 records, 48 updates per round. A visited move means a distinct board-and-action pair.",
        tab(
            [
                "Collection",
                "Focal fitting visits",
                "Distinct boards",
                "Distinct moves",
                "Training squared error",
                "Own expected prize",
                "Fresh target prize",
            ],
            [
                (
                    lab,
                    *[summary(d["coverage_" + key][:, :, j].mean(1)) for j in range(4)],
                    summary(loads(key + "64_384_own")[:, :, 1, 0].mean(1)),
                    summary(score(key + "64_384")),
                )
                for key, lab in (
                    ("online", "Own exploring games"),
                    ("common", "Uniform shared collection"),
                    ("exchange", "Another reward’s games"),
                )
            ],
        ),
        "The full move, seat, board and terminal records allow counting any specific missing action. The next table compares poorly and frequently visited sets of source rewards within each repeat. The split uses the eight smallest versus eight largest counts of distinct fitted board–action pairs in the original exploring collections, breaking ties in registry order. An association across rewards can reflect prize structure as well as exposure.",
        "## Changing the ending",
        "Ordinary tic-tac-toe stops on the first line. The second environment always takes nine moves and then compares completed line counts for the two seats. Each environment has its own source, target labels, best possible play and random-player reference. Common starts are exactly the withheld nonempty, ordinary decision positions in the corresponding split. Equal weighting across the two seats applies to all three panels. The fixed informative comparison removes both teachers’ own targets and constant duration prizes, then reweights represented families equally.",
        tab(
            [
                "Final-target panel",
                "Teacher compared with winning",
                "Ordinary advantage",
                "Nine-placement advantage",
                "Paired change",
            ],
            [
                (
                    panel,
                    label,
                    *[
                        ref(f"stopping {mode}: winning minus {label}, {panel}")
                        for mode in ("ordinary", "nine", "change")
                    ],
                )
                for panel in ("common fixed informative", "fresh")
                for label in ("losing", "weighted cells", "random prize A")
            ],
        ),
        tab(
            [
                "Nine-placement population",
                "Win teacher on fresh targets",
                "Uniform reference",
                "Optimal reference",
            ],
            [
                (
                    label,
                    summary(loads("nine_transfer")[:, 0, 16:, p, 0].mean(1)),
                    summary(loads("nine_reference")[:, 16:, p, 0].mean(1)),
                    summary(loads("nine_reference")[:, 16:, p, 1].mean(1)),
                )
                for p, label in enumerate(
                    (
                        "empty",
                        "all held nine-placement starts",
                        "held starts shared with ordinary play",
                    )
                )
            ],
        ),
        "Under fixed length the long and short prizes pay +1 and −1 on every ending, respectively, with zero gain available for any move for either seat. Both absolute returns remain in the saved arrays. Of the ordinary game’s 958 terminal boards, none contains lines for both seats. Of the 126 nine-placement endings, 36 do. The change in ordering measures the combined consequences of an altered rule for ending play and altered opportunities to earn each prize.",
    ]
    ixcover = d["coverage_online"][:, :, 2].argsort(axis=1, kind="stable")
    vals = []
    for lab, ids in (
        ("Least-covered eight", ixcover[:, :8]),
        ("Most-covered eight", ixcover[:, 8:]),
    ):

        def sel(a):
            return np.take_along_axis(a, ids, axis=1).mean(1)

        v = loads("online64_384_transfer")[:, :, 16:, 1, 0].mean(-1)
        c = loads("common64_384_transfer")[:, :, 16:, 1, 0].mean(-1)
        vals.append(
            (
                lab,
                summary(sel(d["coverage_online"][:, :, 2])),
                summary(sel(v)),
                interval(50 * sel(v - c)),
            )
        )
    sections.insert(
        sections.index("## Changing the ending"),
        tab(
            [
                "Source rewards",
                "Distinct fitted moves",
                "Fresh prize",
                "Advantage over common experience",
            ],
            vals,
        ),
    )
    # Supplementary negative control: a legal-menu permutation can have few exchangeable rows.
    shuffled = []
    weak = []
    strong = []
    tiny = []
    for block in range(100, 100 + b):
        rows = []
        moved = []
        per = []
        rand = []
        for k in (0, 1):
            for f in (0, 1):
                path = folder(block, k, f)
                with np.load(path / "strong_shuffle.npz") as z:
                    rows.append(z["results"])
                    per.append(100 * float(z["moved"]) / float(z["total"]))
                moved.append(
                    100
                    * json.loads((path / "source_manifest.json").read_text())[
                        "intermediate_labels_moved"
                    ]
                    / 128
                )
                with np.load(path / "random8.npz") as z:
                    rand.append(z["affine"][0, 16:, 1, 0].mean())
        shuffled.append(np.mean(rows, axis=0))
        weak.append(np.mean(moved))
        strong.append(np.mean(per))
        tiny.append(np.mean(rand))
    cs = d["chain_names"]
    idx = cs.index("win")
    raw = cs.index("cells")
    arr = np.array(shuffled)[:, :, :, :, 16:, 1, 0].mean((2, 3, 4))
    advantage = 50 * (arr[:, idx] - arr[:, raw])
    a3 = d["chain_trained"][:, :, :, :, 16:, 1, 0].mean((2, 3, 4))
    diff = 50 * (a3[:, idx] - a3[:, raw]) - advantage
    narrow = loads("q8_640_transfer")[:, :, 16:, 1, 0].mean((1, 2))
    win_narrow = loads("q8_640_transfer")[:, 0, 16:, 1, 0].mean(1)
    v = [
        dict(
            comparison="wide minus narrow random network",
            **estimate(
                50
                * (
                    a[:, d["teachers"].index("untrained"), 0, 0, 1, 16:, 1, 0].mean(1)
                    - tiny
                )
            ),
        ),
        dict(
            comparison="narrow trained minus narrow random, all teachers",
            **estimate(50 * (narrow - tiny)),
        ),
        dict(
            comparison="narrow winning minus narrow random",
            **estimate(50 * (win_narrow - tiny)),
        ),
        dict(
            comparison="strong shuffle winning minus cells, generation three",
            **estimate(advantage),
        ),
        dict(
            comparison="trained minus strong shuffle, change in winning advantage",
            **estimate(diff),
        ),
    ]
    holm(v)
    export(out / "extra_controls.tsv", v)
    sections += [
        "## Width and the shuffled-label controls",
        f"The original middle-layer shuffle reassigned {summary(weak)}% of the 128 boards within groups sharing a legal menu. Many boards had unique menus. A supplementary shuffle reassigns each legal action’s payoff independently among boards where that action is legal. It reassigned {summary(strong)}% of legal label positions while preserving each move’s marginal payoff distribution. The table also includes a randomly initialized eight-unit network matched to the smaller source layer. The same independent groups and new prizes enter every comparison.",
        tab(
            [
                "Paired difference in span points",
                "Mean ± SD [95% interval]",
                "Holm p (five supplementary contrasts)",
            ],
            [(z["comparison"], fmt(z), f"{z['p_holm']:.3g}") for z in v],
        ),
        "## Time and fitting coverage",
        f"Across the {b} independent groups, the mean full target-fitting budget was {summary(d['budgets'][:, -1])} boards per partition. The sum of per-slot source, matrix, recursive and robustness wall times was {d['seconds'].sum() / 3600:.2f} worker-hours. Workers overlapped on the same graphics processor. Supplements and file verification are additional. The per-group mean time per slot was {summary(d['seconds'].mean(1))} seconds. The archive contains finite conditional evaluations, network weights and the random seeds for each fit. [File schema and reproduction](../README.md)",
    ]
    (out / "details.md").write_text("\n\n".join(sections) + "\n", encoding="utf8")
