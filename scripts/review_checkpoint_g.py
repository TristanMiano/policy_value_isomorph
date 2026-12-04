"""Reproduce the frozen torque menus and check the public restricted-choice query."""

import json
from pathlib import Path
from random import Random

import numpy as np

from policy_value_isomorph.continuous_adapter import History
from policy_value_isomorph.control_recovery import GRID, distance_scores, menu_choice
from policy_value_isomorph.pendulum import controller_adapter, starts, train_source


def main() -> None:
    folder = Path(__file__).resolve().parents[1] / "experiments/phase_vi/control"
    blocks = json.loads((folder / "repeats.json").read_text())
    plan = json.loads((folder / "design.json").read_text())
    assert [b["seed"] for b in blocks] == plan["confirmation_seeds"]
    histories, grid_matches, menu_matches = 0, 0, 0
    query_rng = Random(0)  # The fixed controller never draws.
    for block in blocks:
        original = train_source(np.random.default_rng(block["seed"]), False)
        adapter = controller_adapter(original)
        for data_seed in sorted({row["data_seed"] for row in block["rows"]}):
            rng = np.random.default_rng(data_seed + 1)
            states = starts(rng, 160)
            starts(rng, 48)  # The frozen design drew episode starts before drawing menus.
            menus = np.sort(rng.uniform(-2, 2, (len(states), 5)), axis=1)
            centers = original.center(states)
            reference_grid = menu_choice(distance_scores(centers, GRID), GRID)
            reference_menu = menu_choice(distance_scores(centers, menus), menus)
            grid_options = tuple((float(a),) for a in reversed(GRID))
            for state, menu, grid_reply, menu_reply in zip(
                states, menus, reference_grid, reference_menu, strict=True
            ):
                history = History((tuple(map(float, state)),))
                options = tuple((float(a),) for a in reversed(menu))
                grid_matches += int(
                    adapter.constrained(history, grid_options, query_rng) == (grid_reply,)
                )
                menu_matches += int(
                    adapter.constrained(history, options, query_rng) == (menu_reply,)
                )
            observed_error = np.abs(reference_grid - centers).mean()
            for row in block["rows"]:
                if row["data_seed"] == data_seed:
                    np.testing.assert_allclose(
                        observed_error,
                        row["metrics"]["query"]["action_error"],
                        rtol=1e-10,
                        atol=1e-12,
                    )
            histories += len(states)
    print(f"{len(blocks)} originals, {histories} held-out states")
    print(f"33-torque grid: {grid_matches}/{histories} identical replies")
    print(f"Five offered torques: {menu_matches}/{histories} identical replies")
    assert grid_matches == menu_matches == histories


if __name__ == "__main__":
    main()
