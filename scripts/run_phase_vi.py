"""Pilot first, freeze the independent block count, then run fresh confirmation blocks."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.special import ndtr
from scipy.stats import chi2, t

from policy_value_isomorph.control_recovery import control_block
from policy_value_isomorph.continuous_sampling import sampling_block
from policy_value_isomorph.forecast_recovery import forecast_block
from policy_value_isomorph.phase_iv_statistics import compare, describe, holm

OUT = Path(__file__).resolve().parents[1] / "experiments" / "phase_vi"
# Each primary contrast lists method, reference, endpoint and desired interval half-width.
DESIGNS = {
    "control": (
        1010000,
        "local",
        [("menu", "local", "action_error", 0.035), ("return", "local", "return40", 3.0)],
    )
}
RUN = {"control": control_block}
DESIGNS["sampling"] = (
    2010000,
    "physical",
    [("physical", "equal", "quantile_error", 0.025), ("warm", "physical", "return40", 2.0)],
)
RUN["sampling"] = sampling_block
DESIGNS["forecast"] = (
    3010000,
    "sample_copy",
    [("outcome", "sample_copy", "mse", 0.015), ("outcome", "sample_copy", "menu_error", 0.035)],
)
RUN["forecast"] = forecast_block


def save(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, indent=1, allow_nan=False) + "\n", encoding="utf8")
    temp.replace(path)


def block_metrics(block: dict) -> dict:
    result = {}
    for row in block["rows"]:
        for name, metrics in row["metrics"].items():
            method = result.setdefault(name, {})
            for key, value in metrics.items():
                method.setdefault(key, []).append(value)
    averages = {
        name: {k: float(np.mean(v)) for k, v in metrics.items()} for name, metrics in result.items()
    }
    for name, value in block.get("stability", {}).items():
        averages[name]["fit_spread"] = value
    return averages


def delta(blocks, method, reference, endpoint):
    return [b[method][endpoint] - b[reference][endpoint] for b in blocks]


def design(blocks, contrasts):
    sizes = range(16, 97)
    plan = []
    for method, reference, endpoint, target in contrasts:
        sd = float(np.std(delta(blocks, method, reference, endpoint), ddof=1))
        n = next((n for n in sizes if t.ppf(0.975, n - 1) * sd / np.sqrt(n) <= target), sizes[-1])
        plan.append(
            dict(
                method=method,
                reference=reference,
                endpoint=endpoint,
                target_half_width=target,
                pilot_sd=sd,
                proposed_blocks=n,
            )
        )
    count = max(r["proposed_blocks"] for r in plan)
    for r in plan:
        sd = r["pilot_sd"]
        r["expected_half_width"] = float(t.ppf(0.975, count - 1) * sd / np.sqrt(count))
        critical = t.ppf(1 - 0.025 / len(plan), count - 1)
        r["power"] = []
        for multiple in (1, 2):
            effect = multiple * r["target_half_width"]
            shift = effect * np.sqrt(count) / sd if sd else np.inf
            # Integrate over the sample variance with equal-probability midpoint cells.
            scale = np.sqrt(chi2.ppf((np.arange(4096) + 0.5) / 4096, count - 1) / (count - 1))
            power = np.mean(ndtr(shift - critical * scale) + ndtr(-shift - critical * scale))
            r["power"].append(dict(effect=effect, probability=float(power)))
    return dict(pilot_blocks=len(blocks), confirmation_blocks=count, contrasts=plan)


def summarize(blocks, plan, reference):
    primary = []
    for item in plan["contrasts"]:
        name, ref, endpoint = (item[key] for key in ("method", "reference", "endpoint"))
        primary.append(
            dict(
                method=name,
                reference=ref,
                endpoint=endpoint,
                **compare(delta(blocks, name, ref, endpoint)),
            )
        )
    holm(primary)
    rows = []
    for name, metrics in blocks[0].items():
        for endpoint in metrics:
            row = dict(
                method=name, endpoint=endpoint, **describe([b[name][endpoint] for b in blocks])
            )
            ref = "fixed_command" if name.startswith("fixed_") else reference
            same_units = endpoint != "curvature" or name != "return"
            if name != ref and same_units and endpoint in blocks[0][ref]:
                row["reference"] = ref
                row["paired"] = compare(delta(blocks, name, ref, endpoint))
                if name == "rescaled" or (endpoint == "curvature" and name in ("menu", "query")):
                    row["paired"]["p"] = None
                    row["paired"]["identity"] = (
                        "same mathematical quantity, numerical rounding only"
                    )
            rows.append(row)
    holm([r["paired"] for r in rows if "paired" in r])
    return dict(reference=reference, primary=primary, measures=rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", choices=DESIGNS)
    parser.add_argument("stage", choices=("pilot", "confirm"))
    args = parser.parse_args()
    base, reference, contrasts = DESIGNS[args.study]
    folder = OUT / args.study
    if args.stage == "pilot":
        seeds = [base + i * 1000 for i in range(8)]
        runs = [RUN[args.study](seed) for seed in seeds]
        plan = design(list(map(block_metrics, runs)), contrasts)
        plan["confirmation_seeds"] = [
            base + (i + 100) * 1000 for i in range(plan["confirmation_blocks"])
        ]
        save(folder / "pilot.json", runs)
        save(folder / "design.json", plan)
        print(args.study, "planned independent blocks:", plan["confirmation_blocks"])
    else:
        plan = json.loads((folder / "design.json").read_text())
        runs = [RUN[args.study](seed) for seed in plan["confirmation_seeds"]]
        save(folder / "repeats.json", runs)
        summary = summarize(list(map(block_metrics, runs)), plan, reference)
        save(folder / "summary.json", summary)
        print(args.study, json.dumps(summary["primary"]))


if __name__ == "__main__":
    main()
