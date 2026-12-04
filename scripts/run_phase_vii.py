"""Pilot, freeze the number of original models, then confirm on disjoint original seeds."""

import argparse
import json
from pathlib import Path

from run_phase_vi import block_metrics, design, save, summarize
from policy_value_isomorph.phase_iv_statistics import compare, holm
from policy_value_isomorph.token_recovery import access_block, budget_block
from policy_value_isomorph.sequence_outcomes import trajectory_block
from policy_value_isomorph.sequence_stability import stability_block
from policy_value_isomorph.sequence_sampling import sampling_block

OUT = Path(__file__).resolve().parents[1] / "experiments" / "phase_vii"
STUDIES = {
    "access": (
        access_block,
        4100000,
        "favorite",
        [("pairs", "favorite", "next_choice", 0.06), ("draws", "pairs", "token_tv", 0.025)],
    ),
    "trajectory": (
        trajectory_block,
        5100000,
        "token_product",
        [
            ("joint_counts", "token_product", "joint_tv", 0.025),
            ("outcome", "token_product", "task_points", 0.10),
        ],
    ),
    "stability": (
        stability_block,
        6100000,
        "vary_fit",
        [
            ("vary_menu", "vary_fit", "generated_tv", 0.035),
            ("vary_menu", "vary_fit", "sequence_order_disagreement", 0.035),
        ],
    ),
    "sampling": (
        sampling_block,
        7100000,
        "pairs_1",
        [
            ("pairs_0.5", "pairs_1", "task_points", 0.025),
            ("pairs_1", "draws_1", "sequence_tv", 0.025),
        ],
    ),
    "budget": (
        budget_block,
        8100000,
        "pairs",
        [("draws6", "pairs", "next_choice", 0.06), ("draws6", "pairs", "token_tv", 0.03)],
    ),
}


def summarize_study(blocks, plan, reference):
    result = summarize(blocks, plan, reference)
    for row in result["measures"]:
        method, key = row["method"], row["endpoint"]
        if key == "training_mse":
            # Each channel has its own centered-log target.
            row.pop("paired", None)
            row.pop("reference", None)
        if method == "restricted_fit" and key.startswith("native_"):
            row["reference"] = "all_tokens"
            row["paired"] = compare([b[method][key] - b["all_tokens"][key] for b in blocks])
    holm([r["paired"] for r in result["measures"] if "paired" in r])
    return result


def execute(study: str, stage: str) -> None:
    run, base, reference, contrasts = STUDIES[study]
    folder = OUT / study
    if stage == "pilot":
        pilot = [run(base + 1000 * i) for i in range(8)]
        plan = design([block_metrics(b) for b in pilot], contrasts)
        plan["confirmation_seeds"] = [
            base + (100 + i) * 1000 for i in range(plan["confirmation_blocks"])
        ]
        save(folder / "pilot.json", pilot)
        save(folder / "design.json", plan)
        print(study, "planned", plan["confirmation_blocks"])
    else:
        plan = json.loads((folder / "design.json").read_text())
        blocks = [run(seed) for seed in plan["confirmation_seeds"]]
        summary = summarize_study([block_metrics(b) for b in blocks], plan, reference)
        save(folder / "repeats.json", blocks)
        save(folder / "summary.json", summary)
        print(study, [(r["endpoint"], r["mean"], r["ci95"]) for r in summary["primary"]])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", choices=STUDIES)
    parser.add_argument("stage", choices=("pilot", "confirm"))
    args = parser.parse_args()
    execute(args.study, args.stage)
