"""Publish the complete ordering of the 32 individual teaching rewards."""

import csv
from pathlib import Path

NAMES = {
    "win": "Ordinary winning",
    "lose": "Ordinary losing",
    "draw": "Seeking a draw",
    "avoid_draw": "Avoiding a draw",
    "long": "Long games",
    "short": "Short games",
    "center": "Central ownership",
    "corners": "Corner ownership",
    "weighted_cells": "Weighted square ownership",
    "open_pairs": "Nearly completed lines",
    "adjacent_pairs": "Matching neighbors",
    "mixture_a": "Mixture A",
    "mixture_b": "Mixture B",
    "mixture_c": "Mixture C",
    "prize_a": "Random board prizes A",
    "prize_b": "Random board prizes B",
    "fork": "Creating two opportunities",
    "late_options": "Keeping late choices",
    "enable": "Enabling later placements",
    "border": "Border ownership",
    "diagonal": "Diagonal ownership",
    "border_pairs": "Matching border pairs",
    "best_open_line": "Fullest uncontested line",
    "open_line_mass": "Squared marks on uncontested lines",
    "frontier": "Pieces next to vacant squares",
    "isolated": "Isolated pieces",
    "horizontal_pairs": "Matching horizontal pairs",
    "vertical_pairs": "Matching vertical pairs",
    "row_presence": "Rows occupied",
    "column_presence": "Columns occupied",
    "top_row": "Top-row ownership",
    "bottom_row": "Bottom-row ownership",
}


def score(row: dict) -> str:
    return f"{float(row['score']):.5f} ± {float(row['score_sd']):.5f}"


def comparison(row: dict) -> str:
    return f"{float(row['mean']):+.5f} ± {float(row['sd']):.5f} [{float(row['lo']):+.5f}, {float(row['hi']):+.5f}]"


def write_rankings(directory: Path) -> None:
    with (directory / "rank_uncertainty.tsv").open() as f:
        resampling = {
            (r["game"], r["arm"], r["panel"]): r
            for r in csv.DictReader(f, delimiter="\t")
            if r["teacher"] == "win"
        }
    with (directory / "rankings.tsv").open() as f:
        rows = [
            r
            for r in csv.DictReader(f, delimiter="\t")
            if r["population"] == "direct"
            and r["weight"] == "job"
            and r["panel"] in ("all44", "other43")
            and r["teacher"] in NAMES
        ]
    group_count = int(rows[0]["n"])
    out = [
        "# Where ordinary winning ranks among all 32 teaching rewards",
        f"A teaching reward is the rule used to train the first player. For each later scoring rule, a second player learned from 128 example positions using the first player's frozen board features. We ranked teachers by the **mean prize their students earned** against a uniformly random legal-move opponent, from 96 withheld positions per independent group, equally weighted across the two seats. Higher is better. Each game had {group_count} independently redrawn groups. The 44-job panel gives equal weight to 32 fixed and 12 newly drawn scoring rules in each group. The 43-job panel removes ordinary winning for every teacher. Both order all 32 teachers. Jointly trained networks, raw cells and other controls have their own entries in the underlying data.",
        "Ordinary winning rewards victory with +1, a draw with 0 and defeat with −1. Ordinary losing reverses these payments. The remaining teachers score draws, duration, signed square ownership, line and adjacency patterns, or opportunities created during play. Mixtures A, B and C are three fixed combinations of outcomes, duration and board features. Random board prizes A and B pay a fixed pseudorandom number for each terminal board and seat. The registry defines the exact rule behind every row, including the Reversi version of creating two opportunities. [Reward registry](../README.md#what-earns-a-prize)",
        "Scores show the mean and sample standard deviation (SD) across groups in earned-prize units. The difference is the listed teacher minus ordinary winning on matched jobs, starts and opponents. It shows mean ± SD and the individual paired 95% confidence interval. Rankings order the measured means. A p-value measures how extreme the paired difference is under a zero-mean model. The source table gives numerical p-values and Holm-adjusted values across all examined rank comparisons. [Scores and p-values](rankings.tsv) · [Three-game interpretation](../../../PHASE_IX_EXTENSION.md)",
    ]
    out.append(
        "The same completed games can receive different prizes from these rules. The guide measures how closely each reward orders wins and losses and how often its trained player wins. [Definitions and measurements for all 32 rewards](../REWARD_GUIDE.md)"
    )
    out.append(
        "To measure how much winning's rank varies, we also drew 10,000 resamples of the whole independent groups with replacement, keeping all teachers paired. The central 95% range is the 2.5th through 97.5th percentiles of its rank in those resamples. [Rank distributions for every teacher](rank_uncertainty.tsv)"
    )
    for game, arm, title in [
        ("tictactoe", "sampled", "Tic-tac-toe"),
        ("connect4", "sampled", "Connect Four"),
        ("reversi4", "sampled", "4×4 Reversi"),
        ("tictactoe", "exact", "Tic-tac-toe with exact training labels"),
    ]:
        panels = [
            [
                r
                for r in rows
                if r["game"] == game and r["arm"] == arm and r["panel"] == panel
            ]
            for panel in ("all44", "other43")
        ]
        out.append("## " + title)
        lines = []
        for count, panel in zip((44, 43), panels):
            panel.sort(key=lambda r: float(r["rank"]))
            if len(panel) != 32:
                raise ValueError(
                    f"Expected 32 teaching rewards for {game}/{arm}/{count}"
                )
            win = next(r for r in panel if r["teacher"] == "win")
            first = panel[0]
            alt = panel[1] if first == win else first
            spread = resampling[(game, arm, win["panel"])]
            lines.append(
                f"**{count} jobs. Winning ranks {int(float(win['rank']))} of 32**, with {score(win)} earned prize. "
                f"Its central resampled rank range is {float(spread['rank_lo']):g}–{float(spread['rank_hi']):g}. "
                f"{NAMES[alt['teacher']]} ranks {int(float(alt['rank']))} and earns {score(alt)}. "
                f"Its difference from winning is {comparison(alt)}, adjusted p = {float(alt['p_holm']):.3g}."
            )
        out.extend(lines)
        grid = [
            "| Rank | Teacher on all 44 jobs | Earned prize ± SD | Difference from winning | Teacher on the other 43 jobs | Earned prize ± SD | Difference from winning |",
            "|---:|---|---:|---|---|---:|---|",
        ]
        for left, right in zip(*panels):
            values = [str(int(float(left["rank"])))]
            for row in (left, right):
                name = NAMES[row["teacher"]]
                values += [
                    f"**{name}**" if row["teacher"] == "win" else name,
                    score(row),
                    "Reference" if row["teacher"] == "win" else comparison(row),
                ]
            grid.append("| " + " | ".join(values) + " |")
        out.append("\n".join(grid))
    (directory / "full_rankings.md").write_text(
        "\n\n".join(out) + "\n", encoding="utf-8"
    )
