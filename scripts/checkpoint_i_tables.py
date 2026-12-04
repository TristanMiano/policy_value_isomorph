"""Publish human-readable policy-layer comparisons and representative score equations."""

import gzip
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1] / "experiments/phase_viii/checkpoint_i"
GAMES = {"tictactoe": "Tic-tac-toe", "connect4": "Connect Four"}
MODELS = {
    "original": "Frozen original",
    "original_first": "Original, first layer",
    "cells": "Board cells and seat",
    "untrained": "Random original features",
    "policy2": "Move policy, 2 units",
    "policy8": "Move policy, 8 units",
    "frequencyQ2": "Move-frequency value, 2 units",
    "frequencyQ8": "Move-frequency value, 8 units",
    "constantV2": "VNM whole-game value, 2 units",
    "constantV8": "VNM whole-game value, 8 units",
}
CORE = ("original", "frequencyQ8", "constantV8")


def spread(v, scale=100):
    return f"{v['mean'] * scale:.1f} ± {v['sd'] * scale:.1f}"


def label(name):
    fixed = {
        "O_to_play": "O to move",
        "next_win": "next mover's winning chance",
        "previous_win": "previous mover's winning chance",
        "X_win": "X winning chance",
        "O_win": "O winning chance",
    }
    for prefix, description in (
        ("win_here_", "an immediate win at"),
        ("block_here_", "an immediate threat at"),
        ("next_choice_", "next choice is"),
        ("legal_", "legal move"),
        ("next_cell_", "next mover occupies cell"),
        ("previous_cell_", "previous mover occupies cell"),
    ):
        if name.startswith(prefix):
            return description + " " + name[len(prefix) :]
    return fixed.get(name, name.replace("_", " "))


def draw(info):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    for ax, (g, title) in zip(axes, GAMES.items()):
        data = info["games"][g]["summary"]
        for i, key in enumerate(CORE):
            means = []
            lo = []
            hi = []
            for m in ("next_choice", "outcome_r2/next_win"):
                s = data[key][m]
                means.append(100 * s["mean"])
                lo.append(100 * (s["mean"] - s["ci"][0]))
                hi.append(100 * (s["ci"][1] - s["mean"]))
            ax.errorbar(
                np.arange(2) + (i - 1) * 0.13,
                means,
                yerr=[lo, hi],
                fmt="o",
                capsize=3,
                label=("Policy", "Move-frequency value", "VNM whole-game value")[i],
                color=("#405d9b", "#a85924", "#21775c")[i],
            )
        ax.set_xticks(
            [0, 1],
            [
                "Predicting the\noriginal’s next move",
                "Explaining the next\nmover’s winning chance",
            ],
        )
        ax.set_xlim(-0.45, 1.45)
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.2)
        ax.axhline(0, color="#777", lw=0.7)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Accuracy or variation explained (%)")
    fig.legend(
        *axes[0].get_legend_handles_labels(), loc="lower center", ncol=3, frameon=False
    )
    fig.suptitle("Two questions asked of the same hidden layers", fontweight="bold")
    fig.tight_layout(rect=[0, 0.09, 1, 0.99])
    fig.savefig(ROOT / "policy_value.png", dpi=170)
    plt.close(fig)


def publish():
    info = json.loads((ROOT / "confirm.json").read_text())
    controls = json.loads((ROOT / "controls.json").read_text())
    out = [
        "# Reading the policy and value layers on the same boards",
        "",
        "A policy assigns scores to legal replies and chooses the highest. The move-frequency value estimates how often the original took a candidate move. The von Neumann–Morgenstern (VNM) whole-game value estimates the expected signed, discounted score of the final move under uniform random continuation. A probe is a separately fitted linear predictor of a named quantity from hidden activities. It learns its coefficients on training boards. All measurements below use different groups of boards for evaluation. Each board still has replies available. The next mover is the player now to act. For the value networks the previous mover just arrived at this board. The move-frequency model also sees that arriving move.",
        "",
        "Each entry gives the mean ± sample standard deviation across 16 independently trained originals per game, after averaging two board partitions and both weight initializations where applicable. The learning and measurement populations, conditional cases and additional controls are defined in the [review](../../../CHECKPOINT_I.md). [All individual original means, intervals and comparisons](confirm.json) · [Additional control results](controls.json)",
        "",
    ]
    for g, title in GAMES.items():
        data = info["games"][g]["summary"]
        out += [
            f"## {title}",
            "",
            "Next choice measures how often the probe predicts the original's next legal move. Winning chance is estimated with both players moving uniformly at random. Explained variation is the percentage reduction in squared error relative to always predicting the training average. Negative values indicate more error. The individual-unit column gives the absolute correlation in the range zero to one of the training-selected unit with the next mover's winning chance. The last column gives the actual policies' agreement with the original using their deployed readout.",
            "",
            "| Layer | Next choice % | Next win variation % | Previous win variation % | Single-unit correlation | Deployed policy agreement % |",
            "|---|---:|---:|---:|---:|---:|",
        ]
        for key, title2 in MODELS.items():
            if key not in data:
                continue
            row = data[key]
            u = row["single_r/next_win"]
            out.append(
                f"| {title2} | {spread(row['next_choice'])} | {spread(row['outcome_r2/next_win'])} | {spread(row['outcome_r2/previous_win'])} | {u['mean']:.3f} ± {u['sd']:.3f} | {spread(row['copy_rate']) if 'copy_rate' in row else '—'} |"
            )
        out += [
            "",
            "The next table counts the fraction of units best described by each named property on the training boards. Every unit enters once. Constant units on withheld cases receive their own category. The raw data include the chosen label, its signed withheld correlation, additional weaker associations with target quantities and all unit replacement effects for the policies.",
            "",
            "| Candidate description | Original % | 2-unit policy % | 8-unit policy % | 8-unit move-frequency value % | 8-unit VNM value % |",
            "|---|---:|---:|---:|---:|---:|",
        ]
        for k in sorted(data["original"]):
            if k.startswith("share/"):
                out.append(
                    "| "
                    + label(k[6:])
                    + " | "
                    + " | ".join(
                        spread(data[m][k])
                        for m in (
                            "original",
                            "policy2",
                            "policy8",
                            "frequencyQ8",
                            "constantV8",
                        )
                    )
                    + " |"
                )
        out += [
            "",
            "For the original and compact policies, replacing a single unit with its value on another legal board matched by seat and nearby piece count changes all of its outgoing move scores. Select the unit on training boards by its activity spread times the spread of its weights across legal moves. Random replacement averages over the other units. Equal-step replacement applies the selected unit's numerical displacement to one randomly chosen different coordinate.",
            "",
            "| Policy | Selected unit changes move % | Random unit changes move % | Equal-step random changes move % | Training loss |",
            "|---|---:|---:|---:|---:|",
        ]
        for key in ("original", "policy2", "policy8"):
            row = data[key]
            loss = row.get("training_loss")
            out.append(
                "| "
                + MODELS[key]
                + " | "
                + " | ".join(
                    spread(row[m])
                    for m in (
                        "selected_flip",
                        "random_expected_flip",
                        "equal_step_control",
                    )
                )
                + " | "
                + (
                    f"{loss['mean']:.3f} ± {loss['sd']:.3f}"
                    if loss
                    else "archived original"
                )
                + " |"
            )
        out += [
            "",
            "### Reading an actual output",
            "",
            "Let h be the final hidden activity and let s(a) and s(c) be the scores of two legal moves. Their difference equals the bias difference plus the inner product of h with the two moves' output-weight difference. Positive favors a over c. Units and moves are numbered from zero. The examples use original 220, first partition and initialization. The selected unit and its candidate label come from training positions. The displayed board is the first withheld case where the edit changed the move, when such a case exists.",
            "",
        ]
        with gzip.open(ROOT / g / "220_0.json.gz", "rt") as f:
            example = json.load(f)
        for name in ("original", "policy2_0", "policy8_0"):
            r = example["rows"][name]
            e = r["effect"]
            x = e["example"]
            u = e["anchor"]
            a, c = x["a"], x["c"]
            weights = x["weights_difference"]
            if len(weights) <= 8:
                expr = "(" + ", ".join(f"{w:+.3f}" for w in weights) + ") · h"
            else:
                expr = "Σᵢ (wᵢ," + str(a) + " − wᵢ," + str(c) + ") hᵢ"
            title2 = MODELS[name.split("_")[0]]
            out.append(
                f"- **{title2}.** s({a}) − s({c}) = {x['bias_difference']:.3f} + {expr}. Unit {u} had output weights {x['weight_a']:+.3f} and {x['weight_c']:+.3f} for these moves. Its nominated feature was {label(example['labels'][r['labels'][u]])}, with held-out correlation {r['r'][u]:+.3f}. Replacing its activity {x['h'][u]:.3f} by {x['donor_h'][u]:.3f} changed the score difference from {x['margin']:+.3f} to {x['new_margin']:+.3f}."
            )
        out += [""]
    out += [
        "## Paired differences",
        "",
        "Subtract the eight-unit value network's result from the original policy layer's result on the same boards. Each difference and its 95% interval are in percentage points. A p-value gives the two-sided probability of a result at least this extreme under a zero-mean reference. The adjusted probabilities account for the eight comparisons together using Holm's procedure.",
        "",
        "| Game | Reference | Measurement | Difference ± spread | 95% interval | Raw p | Adjusted p |",
        "|---|---|---|---:|---:|---:|---:|",
    ]
    for d in info["comparisons"]:
        lo, hi = d["ci"]
        out.append(
            f"| {GAMES[d['game']]} | {MODELS[d['right']]} | {'Next choice' if d['metric'] == 'next_choice' else 'Next win variation'} | {spread(d)} | [{100 * lo:.2f}, {100 * hi:.2f}] | {d['p']:.3g} | {d['adjusted_p']:.3g} |"
        )
    out += [
        "",
        "## Width, board and simulation controls",
        "",
        "A legal-priority rule chooses the most commonly preferred available move in the fitting data. The influential-eight reading retains the eight native coordinates with the largest training influence. The additional board-only move-frequency network estimates the same counts without seeing the arriving action. The demonstrated-final-move VNM network weights the final move by its demonstration frequency. For the outcome-label replay, a bounded prediction clips a probability to zero through one. Connect Four uses 96 newly simulated continuations per withheld board, independent of the 24-path training estimates. Tic-tac-toe enumerates all continuations exactly.",
        "",
        "| Measurement % | Tic-tac-toe | Connect Four |",
        "|---|---:|---:|",
    ]
    for name, m in (
        ("Forced move share", "forced_share"),
        ("Legal-priority accuracy", "menu_prior_accuracy"),
        ("Uniform legal choice accuracy", "uniform_accuracy"),
        (
            "Eight influential policy coordinates, next choice",
            "influential8/next_choice",
        ),
        ("Eight random policy coordinates, next choice", "random8/next_choice"),
        (
            "Eight influential coordinates, next win variation",
            "influential8/outcome_r2",
        ),
        ("Eight random coordinates, next win variation", "random8/outcome_r2"),
        (
            "Board-only move-frequency value, next win variation",
            "frequencyV/outcome_r2",
        ),
        ("Demonstrated-final-move VNM value, next win variation", "pathV/outcome_r2"),
        (
            "Original, bounded win prediction and independent outcomes",
            "original/separate_panel",
        ),
        (
            "Eight-unit policy, bounded win prediction and independent outcomes",
            "policy8/separate_panel",
        ),
        (
            "Eight-unit move-frequency value, bounded win prediction and independent outcomes",
            "frequencyQ8/separate_panel",
        ),
        (
            "Eight-unit VNM value, bounded win prediction and independent outcomes",
            "constantV8/separate_panel",
        ),
    ):
        out.append(
            "| "
            + name
            + " | "
            + " | ".join(spread(controls["games"][g]["summary"][m]) for g in GAMES)
            + " |"
        )
    (ROOT / "results.md").write_text("\n".join(out).rstrip() + "\n", encoding="utf-8")
    draw(info)


if __name__ == "__main__":
    publish()
