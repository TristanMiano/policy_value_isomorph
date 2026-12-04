"""Plot the paired benefit of a winning ancestor at each final training budget."""

import csv

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from ix_extension_data import OUT


def draw() -> None:
    with (OUT / "summary" / "generations.tsv").open() as f:
        results = list(csv.DictReader(f, delimiter="\t"))
    fig, axes = plt.subplots(
        2, 3, figsize=(10.4, 5.9), sharex=True, layout="constrained"
    )
    games = [
        ("tictactoe", "Tic-tac-toe"),
        ("connect4", "Connect Four"),
        ("reversi4", "4×4 Reversi"),
    ]
    budgets = [32, 128, 512]
    for row, (baseline, title) in enumerate(
        [
            ("prize_a", "Winning minus random-prize teacher"),
            ("cells", "Winning minus board cells"),
        ]
    ):
        selected = [
            r
            for r in results
            if r["ancestor"] == "win"
            and r["baseline"] == baseline
            and r["arm"] == "sampled"
            and r["middle"] == "mean"
            and r["generation"] in ("second", "third")
        ]
        lower = min([0, *[100 * float(r["lo"]) for r in selected]])
        upper = max([0, *[100 * float(r["hi"]) for r in selected]])
        gap = 0.14 * (upper - lower)
        for col, (game, label) in enumerate(games):
            ax = axes[row, col]
            ax.axhline(0, lw=1, color="#666666")
            ax.grid(axis="y", alpha=0.18)
            for stage, color, offset, marker in [
                ("second", "#155787", -0.035, "o"),
                ("third", "#A54621", 0.035, "s"),
            ]:
                rr = sorted(
                    [
                        r
                        for r in selected
                        if r["game"] == game and r["generation"] == stage
                    ],
                    key=lambda x: int(x["budget"]),
                )
                y, lo, hi = [
                    100 * np.array([float(r[k]) for r in rr])
                    for k in ("mean", "lo", "hi")
                ]
                ax.errorbar(
                    np.arange(3) + offset,
                    y,
                    yerr=[y - lo, hi - y],
                    fmt=marker + "-",
                    color=color,
                    lw=1.6,
                    ms=5,
                    capsize=3,
                    label=stage.capitalize() + " player",
                )
            ax.set_ylim(lower - gap, upper + gap)
            ax.set_xticks(range(3), budgets)
            if row == 0:
                ax.set_title(label, fontweight="bold", fontsize=12)
            if col == 0:
                ax.set_ylabel(title + "\n(hundredths of one prize unit)")
            if row == 1:
                ax.set_xlabel("Labeled boards for final player")
            ax.spines[["right", "top"]].set_visible(False)
    axes[0, 2].legend(loc="best", frameon=False, fontsize=9)
    fig.savefig(OUT / "summary" / "generations.png", dpi=175)
    plt.close(fig)


if __name__ == "__main__":
    draw()
