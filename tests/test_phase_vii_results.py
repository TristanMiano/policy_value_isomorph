"""Check archived Phase VII denominators, paired inference units and exact controls."""

from itertools import combinations
import json
from pathlib import Path
from statistics import mean, stdev

import pytest

ROOT = Path(__file__).resolve().parents[1] / "experiments" / "phase_vii"


def read(path):
    return json.loads((ROOT / path).read_text(encoding="utf8"))


@pytest.mark.parametrize("study", ["access", "trajectory", "stability", "sampling", "budget"])
def test_confirmation_uses_planned_originals_and_paired_original_means(study):
    plan = read(f"{study}/design.json")
    blocks = read(f"{study}/repeats.json")
    seeds = [block["seed"] for block in blocks]
    assert seeds == plan["confirmation_seeds"]
    assert len(set(seeds)) == plan["confirmation_blocks"]
    assert set(seeds).isdisjoint(block["seed"] for block in read(f"{study}/pilot.json"))
    for block in blocks:
        rows = block["rows"]
        assert len(rows) == (8 if study == "stability" else 4)
        assert len({r["data_seed"] for r in rows}) == 2
        assert len({r["init_seed"] for r in rows}) == 4
        for data_seed in {r["data_seed"] for r in rows}:
            holdouts = {tuple(r["test"]) for r in rows if r["data_seed"] == data_seed}
            assert len(holdouts) == 1 and len(set(holdouts.pop())) == 4

    for result in read(f"{study}/summary.json")["primary"]:
        method, ref, metric = (result[k] for k in ("method", "reference", "endpoint"))
        diffs = [
            mean(r["metrics"][method][metric] - r["metrics"][ref][metric] for r in b["rows"])
            for b in blocks
        ]
        assert result["n"] == len(diffs)
        assert result["mean"] == pytest.approx(mean(diffs), abs=1e-14)
        assert result["sd"] == pytest.approx(stdev(diffs), abs=1e-14)


@pytest.mark.parametrize("file,correct", [("language.json", 8), ("language_colors.json", 15)])
def test_fixed_model_archive_matches_raw_scores_and_changed_menu(file, correct):
    data = read(file)
    rows = data["rows"]
    assert sum(r["answer"] == r["favorite"] for r in rows) == correct
    for row in rows:
        order = sorted(range(4), key=lambda i: (-row["logits"][i], data["token_ids"][i]))
        assert row["favorite"] == order[0] and row["removed_reply"] == order[1]
        assert [row["pair_wins"][i] for i in order] == [3, 2, 1, 0]
        assert 0 < sum(row["native_mass"]) < 1


def test_finite_witness_and_agent_atlas_cover_all_replies():
    example = read("identical_choices.json")
    menus = [m for n in range(1, 5) for m in combinations(range(4), n)]
    assert example["matching_replies"] == 160 * len(menus)
    assert 0 < example["token_probability_distance"] < example["complete_output_distance"] < 1
    atlas = read("agent_atlas.json")
    keys = {(r["target"], r["wording"], str(r["reading"]), r["call"]) for r in atlas}
    assert len(atlas) == len(keys) == 48
