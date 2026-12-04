"""Regenerate the labelled numerical examples used in the Phase VI report."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from policy_value_isomorph.control_recovery import fit
from policy_value_isomorph.forecast_policy import conditional_mean, series, train_forecaster
from policy_value_isomorph.forecast_recovery import fit_models
from policy_value_isomorph.pendulum import train_source

OUT = Path(__file__).resolve().parents[1] / "experiments" / "phase_vi"


def control() -> None:
    seed = json.loads((OUT / "control" / "design.json").read_text())["confirmation_seeds"][0]
    source = train_source(np.random.default_rng(seed), False)
    model = fit(source, seed + 100, seed + 102)
    angle = np.linspace(-1.4, 1.4, 71)
    torque = np.linspace(-2, 2, 101)
    states = np.column_stack((angle, np.zeros_like(angle)))
    fig, axes = plt.subplots(2, 4, figsize=(13, 5.4), layout="constrained")
    for i, (name, title) in enumerate(
        zip(
            ("query", "local", "menu", "return"),
            ("Query original", "Local copying", "Fit menu choices", "Fit physical returns"),
        )
    ):
        scores = model.score(name, states, torque)
        unit = "reward points" if name == "return" else "torque squared"
        # Center each row on its own maximum so arbitrary state offsets disappear.
        scores -= scores.max(axis=1, keepdims=True)
        axes[0, i].plot(torque, scores[45])
        axes[0, i].set(title=title, xlabel="Torque", ylabel=unit)
        raster = axes[1, i].pcolormesh(torque, angle, scores, shading="auto")
        axes[1, i].plot(torque[scores.argmax(1)], angle, color="white", linewidth=1)
        axes[1, i].set(xlabel="Torque", ylabel="Angle (rad)")
        fig.colorbar(raster, ax=axes[1, i], label=unit)
    fig.suptitle("Score below the best action · speed 0 · upper row angle 0.4 rad")
    fig.savefig(OUT / "control" / "slices.png", dpi=140)
    plt.close(fig)


def forecast() -> None:
    seed = json.loads((OUT / "forecast" / "design.json").read_text())["confirmation_seeds"][0]
    source = train_forecaster(seed)
    fits = fit_models(source, seed + 100, seed + 102)
    history, actual = series(np.random.default_rng(seed + 101), 20)
    h, y = history[0], actual[0]
    scorer = fits["outcome"]
    pred = scorer.center(h)
    original = source.center(h)
    step = int(np.argmax(abs(pred - original)))
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.1), layout="constrained")
    times = np.arange(1, len(y) + 1)
    axes[0].fill_between(
        times,
        pred - 1.645 * scorer.width,
        pred + 1.645 * scorer.width,
        color="steelblue",
        alpha=0.2,
        label="Central 90% of fitted futures",
    )
    axes[0].plot(times, pred, label="Fitted from outcomes", color="steelblue")
    axes[0].plot(times, original, label="Original center", color="darkorange")
    axes[0].scatter(times, y, s=12, color="black", label="Observed next value")
    axes[0].axvline(step + 1, color="gray", linestyle=":")
    axes[0].set(xlabel="Forecast number", ylabel="Measurement", title="One withheld series")
    axes[0].legend(fontsize=8)
    choices = np.linspace(-2, 2, 201)
    axes[1].plot(choices, -((choices - original[step]) ** 2), label="Copy original center")
    axes[1].plot(
        choices,
        -((choices - pred[step]) ** 2) - scorer.width**2,
        label="Fitted expected loss, negated",
    )
    axes[1].plot(
        choices,
        -((choices - conditional_mean(h[step])) ** 2) - 0.55**2,
        linestyle="--",
        label="Known expected loss, negated",
    )
    axes[1].axvline(y[step], color="black", linestyle=":", label="Observed next value")
    axes[1].set(
        xlabel="Candidate forecast",
        ylabel="Score (measurement squared)",
        title=f"Forecast {step + 1} · largest center difference on this series",
    )
    axes[1].legend(fontsize=8)
    fig.savefig(OUT / "forecast" / "alternatives.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", choices=["control", "forecast"])
    opt = parser.parse_args()
    {"control": control, "forecast": forecast}[opt.study]()
