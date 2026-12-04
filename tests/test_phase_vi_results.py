"""Check the saved design, independent units, paired statistics and exact examples."""

import json
from pathlib import Path
from statistics import mean, stdev

import pytest

ROOT = Path(__file__).resolve().parents[1] / "experiments" / "phase_vi"


@pytest.mark.parametrize("study", ["control", "sampling", "forecast"])
def test_frozen_plan_and_comparison_units(study):
    def read(file: str):
        return json.loads((ROOT / study / file).read_text())

    plan, runs = read("design.json"), read("repeats.json")
    ids = [r["seed"] for r in runs]
    assert ids == plan["confirmation_seeds"] and len(set(ids)) == plan["confirmation_blocks"]
    assert set(ids).isdisjoint(r["seed"] for r in read("pilot.json"))
    primary = read("summary.json")["primary"]
    for expected, measured in zip(plan["contrasts"], primary, strict=True):
        metric = expected["endpoint"]
        changes = []
        for block in runs:
            assert {(r["split"], r["init"]) for r in block["rows"]} == {
                (0, 0),
                (0, 1),
                (1, 0),
                (1, 1),
            }
            changes.append(
                mean(
                    r["metrics"][expected["method"]][metric]
                    - r["metrics"][expected["reference"]][metric]
                    for r in block["rows"]
                )
            )
        assert measured["mean"] == pytest.approx(mean(changes))
        assert measured["sd"] == pytest.approx(stdev(changes))
        assert measured["n"] == len(ids)
        assert measured["p"] <= measured["holm_p"] <= 1


def test_portable_transform_results_and_distinct_task_rankings():
    study = json.loads((ROOT / "portability.json").read_text())
    for row in study["fixed_calculations"].values():
        assert row["changed_maxima"] == 0
        assert row["max_mass_change_scaled"] < 1e-14
        assert row["mean_mass_change_fixed_temperature"] > 0
    endpoints = {(r["study"], r["measure"]) for r in study["rankings"]}
    for domain, measures in (
        ("control", ("action_error", "menu_error", "return40")),
        ("forecast", ("action_error", "menu_error", "mse")),
    ):
        assert all((domain, measure) in endpoints for measure in measures)
