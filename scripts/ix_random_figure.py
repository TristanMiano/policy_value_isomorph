"""Plot winning’s teaching rank when the teacher and student reward sets change."""

import csv

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from ix_extension_data import GAMES, OUT as HISTORICAL
from ix_random_control import OUT


def rows(path):
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f, delimiter="\t"))


def draw():
    old = {
        r["game"]: r
        for r in rows(HISTORICAL / "summary/rank_uncertainty.tsv")
        if (r["teacher"], r["arm"], r["panel"]) == ("win", "sampled", "all44")
    }
    new = {
        (r["game"], r["jobs"]): r
        for r in rows(OUT / "fixed_ranks.tsv")
        if r["reward"] == "Winning"
    }
    fig, axes = plt.subplots(1, 3, figsize=(10.7, 3.4), sharey=True)
    colors = ["#305b79", "#347857", "#a04e22"]
    for axis, game, title in zip(
        axes, GAMES, ["Tic-tac-toe", "Connect Four", "4×4 Reversi"]
    ):
        measures = [old[game], new[game, "original 44"], new[game, "random 31"]]
        for y, r, c in zip([2, 1, 0], measures, colors):
            rank = float(r["observed_rank"] if y == 2 else r["rank"])
            lo, hi = [float(r[k]) for k in ("rank_lo", "rank_hi")]
            axis.errorbar(
                rank,
                y,
                xerr=[[rank - lo], [hi - rank]],
                fmt="o",
                markersize=6,
                color=c,
                capsize=4,
                lw=2,
            )
            axis.annotate(
                f"{rank:g}",
                (rank, y),
                xytext=(0, 8),
                textcoords="offset points",
                ha="center",
                fontsize=9,
            )
        axis.set(
            xlim=(-0.5, 33.5),
            ylim=(-0.6, 2.6),
            xticks=[1, 8, 16, 24, 32],
            yticks=[2, 1, 0],
        )
        axis.set_title(title, fontsize=12, loc="left", fontweight="bold")
        axis.grid(axis="x", alpha=0.2)
        axis.spines[["left", "top", "right"]].set_visible(False)
        axis.tick_params(axis="y", length=0)
    axes[0].set_yticklabels(
        [
            "Original teachers\nOriginal student goals",
            "Random competitors\nOriginal student goals",
            "Random competitors\nRandom student goals",
        ]
    )
    fig.suptitle(
        "Where ordinary winning ranked as a teacher",
        x=0.025,
        ha="left",
        fontsize=15,
        fontweight="bold",
    )
    fig.supxlabel(
        "Teaching rank among 32 rewards (1 = highest average student prize)",
        fontsize=10,
        y=0.10,
    )
    fig.text(
        0.025,
        0.016,
        "Bars cover the middle 95% of ranks across resamples of the same 272 independent groups.",
        fontsize=9,
        color="#414141",
    )
    fig.subplots_adjust(left=0.19, right=0.99, top=0.78, bottom=0.25, wspace=0.15)
    fig.savefig(
        OUT / "teaching_rank.png", dpi=180, bbox_inches="tight", pad_inches=0.12
    )
    plt.close(fig)


if __name__ == "__main__":
    draw()
