"""Compare portable decision calculations and rank independently deployable methods by aim."""

import json
from itertools import combinations

import numpy as np

from policy_value_isomorph.control_recovery import distance_scores
from policy_value_isomorph.forecast_policy import train_forecaster
from policy_value_isomorph.pendulum import train_source
from policy_value_isomorph.phase_iv_statistics import compare, describe, holm
from policy_value_isomorph.score_encoding import sample_probabilities, select
from run_phase_vi import OUT, block_metrics, save


def audit(rows):
    """Test the same score and probability transformation at every supplied decision."""
    changes = []
    for options, scores, weights in rows:
        original = dict(zip(options, scores))
        transformed = {a: 3 * s + 5 for a, s in original.items()}

        def law(values, temp):
            return np.asarray(sample_probabilities(list(values.values()), list(weights), temp))

        p = law(original, 1.0)
        changes.append(
            (
                select(original) != select(transformed),
                0.5 * abs(law(transformed, 3.0) - p).sum(),
                0.5 * abs(law(transformed, 1.0) - p).sum(),
            )
        )
    x = np.array(changes)
    return dict(
        histories=len(rows),
        changed_maxima=int(x[:, 0].sum()),
        max_mass_change_scaled=float(x[:, 1].max()),
        mean_mass_change_fixed_temperature=float(x[:, 2].mean()),
    )


def portable_examples():
    # The established worked board chooses cell 5 over 8 over 2 on restricted menus.
    game = [([2, 5, 8], [0, 2, 1], [1, 1, 1])]
    control = train_source(np.random.default_rng(1110000), False)
    control_states = np.array([[-0.8, 0.5], [0.0, 0.0], [0.8, -0.5]])
    actions = np.array([-1.75, -0.5, 1.25])
    torque_rows = [
        (actions, row, [0.5, 2.0, 1.5])
        for row in distance_scores(control.center(control_states), actions)
    ]
    forecast = train_forecaster(3110000)
    histories = np.array([[-1.0, 0.0], [0.0, 0.5], [1.0, -0.5]])
    predictions = np.array([-1.0, 0.0, 1.0])
    forecast_rows = [
        (predictions, row, [1, 1, 1])
        for row in distance_scores(forecast.center(histories), predictions)
    ]
    return {
        "worked_game": audit(game),
        "fixed_torques": audit(torque_rows),
        "fixed_forecasts": audit(forecast_rows),
    }


AIMS = {
    "control": [(["local", "menu", "return"], ["action_error", "return40", "menu_error"])],
    "sampling": [
        (
            ["physical", "equal", "coarse", "uniform_grid", "cool", "warm"],
            ["quantile_error", "return40"],
        )
    ],
    "forecast": [
        (["line_copy", "copy", "sample_copy", "outcome"], ["action_error", "mse", "menu_error"]),
        (["sample_copy", "outcome"], ["menu_mass_error", "log_loss"]),
    ],
}


def rankings():
    rows = []
    for study, contests in AIMS.items():
        runs = json.loads((OUT / study / "repeats.json").read_text())
        blocks = list(map(block_metrics, runs))
        for methods, endpoints in contests:
            for key in endpoints:
                vals = {m: np.array([b[m][key] for b in blocks]) for m in methods}
                order = sorted(methods, key=lambda m: vals[m].mean(), reverse=key == "return40")
                contrasts = []
                for better, worse in combinations(order, 2):
                    contrasts.append(
                        dict(first=better, second=worse, **compare(vals[better] - vals[worse]))
                    )
                rows.append(
                    dict(
                        study=study,
                        measure=key,
                        ranking=[dict(method=m, **describe(vals[m])) for m in order],
                        pairs=contrasts,
                    )
                )
    # Covers every candidate pair, including the pairs used when naming observed leaders.
    holm([p for r in rows for p in r["pairs"]])
    return rows


if __name__ == "__main__":
    save(
        OUT / "portability.json", dict(fixed_calculations=portable_examples(), rankings=rankings())
    )
