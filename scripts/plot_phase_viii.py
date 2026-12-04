"""Plot the withheld board tests for the proposed separate X and O hidden units."""

import gzip
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

root = Path(__file__).resolve().parents[1] / "experiments/phase_viii"
with gzip.open(root / "absolute.json.gz", "rt") as fp:
    results = json.load(fp)
fig, axes = plt.subplots(1, 2, figsize=(10, 4.0), sharey=True)
for ax, (game, title) in zip(axes, (("tictactoe", "Tic-tac-toe"), ("connect4", "Connect Four"))):
    metrics = results[game]["constantV_8_2_0"]
    for seat, color, offset in ((0, "#226883", -0.12), (1, "#ab5425", 0.12)):
        values = (
            np.array(
                [
                    metrics[f"seat/1/random/{metric}/{seat}"]
                    for metric in ("single_r2", "seat_only_r2", "layer_r2", "routed_r2")
                ]
            )
            * 100
        )
        x = np.arange(4) + offset
        ax.errorbar(
            x,
            values[:, 0],
            yerr=[values[:, 0] - values[:, 2], values[:, 3] - values[:, 0]],
            fmt="o",
            color=color,
            capsize=3,
            label="X wins" if seat == 0 else "O wins",
            markersize=6,
        )
    ax.axhline(0, color="#888", lw=0.7)
    ax.grid(axis="y", alpha=0.2)
    ax.set_xticks(range(4), ["One unit", "Seat\nalone", "Whole\nlayer", "Whole layer\nby seat"])
    ax.set_xlim(-0.45, 3.45)
    ax.set_title(title)
    ax.spines[["top", "right"]].set_visible(False)
axes[0].set_ylabel("Held-out variation explained (%)")
axes[1].legend(loc="upper left", frameon=False)
fig.suptitle("Reading each seat's winning chance from eight hidden units", fontweight="bold")
fig.text(
    0.5,
    0.027,
    "Constant-terminal-score networks. Random continuations. Bars show 95% intervals across 16 originals per game.",
    ha="center",
    fontsize=9,
)
fig.tight_layout(rect=(0, 0.075, 1, 0.99))
fig.savefig(root / "seat_predictions.png", dpi=170)
