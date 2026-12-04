"""Regenerate the labelled numerical examples used in the Phase VI report."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from policy_value_isomorph.control_recovery import fit
from policy_value_isomorph.pendulum import train_source

OUT = Path(__file__).resolve().parents[1] / "experiments" / "phase_vi"


def control() -> None:
    seed = json.loads((OUT/"control"/"design.json").read_text())["confirmation_seeds"][0]
    source = train_source(np.random.default_rng(seed), False)
    model = fit(source, seed+100, seed+102)
    angle = np.linspace(-1.4, 1.4, 71)
    torque = np.linspace(-2, 2, 101)
    states = np.column_stack((angle, np.zeros_like(angle)))
    fig, axes = plt.subplots(2, 4, figsize=(13, 5.4), layout="constrained")
    for i, (name, title) in enumerate(zip(("query","local","menu","return"),
                                          ("Query original","Local copying","Fit menu choices","Fit physical returns"))):
        scores = model.score(name, states, torque)
        unit = "reward points" if name == "return" else "torque squared"
        # Center each row on its own maximum so arbitrary state offsets disappear.
        scores -= scores.max(axis=1, keepdims=True)
        axes[0,i].plot(torque,scores[45])
        axes[0,i].set(title=title, xlabel="Torque", ylabel=unit)
        raster = axes[1,i].pcolormesh(torque, angle, scores, shading="auto")
        axes[1,i].plot(torque[scores.argmax(1)], angle, color="white", linewidth=1)
        axes[1,i].set(xlabel="Torque", ylabel="Angle (rad)")
        fig.colorbar(raster, ax=axes[1,i], label=unit)
    fig.suptitle("Score below the best action · speed 0 · upper row angle 0.4 rad")
    fig.savefig(OUT/"control"/"slices.png", dpi=140)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", choices=["control"])
    opt = parser.parse_args()
    control()
