"""Build all result tables from independent repeat records and check their frozen designs."""

from __future__ import annotations

import json

from run_phase_vi import DESIGNS, OUT, block_metrics, save, summarize

METHOD = {
    "control": {
        "local": "Copy nearby commands",
        "menu": "Fit observed menu choices",
        "return": "Fit 12-step physical returns",
        "source": "Original continuous command",
        "query": "Query original, choose on grid",
    },
    "sampling": {
        "source": "Original random controller",
        "physical": "Physical-width weights",
        "equal": "Equal cell weights",
        "coarse": "Eight physical cells",
        "uniform_grid": "64 evenly spaced cells",
        "cool": "Temperature 0.5",
        "warm": "Temperature 2",
        "rescaled": "100-fold change of units",
        "fixed_command": "Separate deterministic original",
        "fixed_width_0.25": "Add width 0.25",
        "fixed_width_0.75": "Add width 0.75",
    },
    "forecast": {
        "query": "Query original",
        "copy": "Copy central forecasts",
        "sample_copy": "Copy sampled forecasts",
        "outcome": "Fit observed futures",
        "line_copy": "Two-coefficient copy",
        "known_process": "Known process mean",
    },
}
MEASURES = {
    "action_error": "Average absolute distance from the original command or forecast (smaller copies better)",
    "return40": "Total physical reward over 40 steps (higher is better)",
    "menu_error": "Average absolute distance from the original's restricted choice (smaller copies better)",
    "curvature": "Curvature at zero torque (change in slope per unit torque, in each score's own units)",
    "slope_agreement": "Fraction of local slopes pointing toward the original command",
    "fit_spread": "Average distance on the same cases between pairs of independent fits or data splits",
    "quantile_error": "Average absolute torque error at 64 matched probability levels",
    "cell_mass_error": "Half the sum of absolute cell-probability errors on the method's own partition",
    "deviation_from_fixed": "Mean absolute displacement from the separate deterministic command",
    "fixed_return40": "40-step reward when a separate deterministic original supplies the center",
    "mse": "Average squared error of the central forecast on actual observations",
    "restricted_loss": "Average squared error of the restricted forecast on actual observations",
    "menu_mass_error": "Half the sum of absolute probability errors over the five offered forecasts",
    "draw_mse": "Expected squared error of a random forecast on actual observations",
    "log_loss": "Mean negative natural logarithm of the density assigned to the actual observation",
}
POPULATION = {
    "control": "Per split, use 160 independently drawn test states with five fresh alternatives and 48 new physical episodes. The four fits share 96 additional test states for measuring changes between fits.",
    "sampling": "Per split, use 128 independent test states with 64 probability levels and 40 new physical episodes with matched random draws. The four fits share 48 additional states for measuring distribution changes.",
    "forecast": "Per split, use 20 whole untouched series of 24 predictions with five fresh alternatives per prediction. The four fits share eight additional series for measuring changes between fits.",
}

RULES = {
    "control": (
        "The original learned a fixed twisting force (torque) from a rule that corrects tilt and motion. "
        "When alternatives are offered it selects the nearest torque. The query reference asks it at "
        "decision time. Local copying averages commands at nearby training states. Menu fitting learns "
        "the preferred command from winners of restricted choices. Physical-return fitting chooses the "
        "torque predicted to earn the most reward over 12 steps, with the original continuing after "
        "the first step. Each reconstruction selects on a 33-torque grid, breaking ties toward lower torque."
    ),
    "sampling": (
        "The original draws a motor torque from a normal distribution centered on its learned command, "
        "restricted to the motor limits. Reconstruct its center and width from sampled commands. Give "
        "each small interval of torque a score equal to minus half its squared standardized distance "
        "from that center. Sample its midpoint with probability proportional to interval width times "
        "the exponential of score divided by temperature. The reference uses 64 uneven intervals and "
        "temperature 1. Variants give cells equal weight, use eight cells, use "
        "even spacing, set temperature to 0.5 or 2, or change units 100-fold. A separate deterministic "
        "original issues its center exactly. Its two random versions draw around that same center "
        "with a supplied noise width of 0.25 or 0.75."
    ),
    "forecast": (
        "The original predicts from the latest observation and optionally samples around its prediction "
        "with normal noise fitted from training residuals. Its restricted choice is the nearest offered "
        "forecast. The query reference asks this original at decision time. Central and sampled copies "
        "learn from its point forecasts and repeated draws respectively. The two-coefficient copy fits "
        "a straight line to the original's point forecasts. Fitting observed futures uses the last two "
        "observations to minimize prediction error on the actual next observation. The known-process "
        "reference uses the two coefficients that generated the synthetic series."
    ),
}


def fmt(x: float | None) -> str:
    return "—" if x is None else f"{x:.4g}"


def interval(r: dict) -> str:
    return "[" + ", ".join(fmt(x) for x in r["ci95"]) + "]"


def tables(study: str) -> None:
    folder = OUT / study

    def load(name: str):
        return json.loads((folder / name).read_text())

    plan, runs = load("design.json"), load("repeats.json")
    if [b["seed"] for b in runs] != plan["confirmation_seeds"]:
        raise ValueError("confirmation records differ from the frozen block list")
    for b in runs:
        if {(r["split"], r["init"]) for r in b["rows"]} != {(0, 0), (1, 0), (0, 1), (1, 1)} or len(
            b["rows"]
        ) != 4:
            raise ValueError("incomplete block")
    summary = summarize(list(map(block_metrics, runs)), plan, DESIGNS[study][1])
    save(folder / "summary.json", summary)
    names = METHOD[study]
    text = [
        f"# {study.capitalize()} results",
        "",
        RULES[study],
        "",
        f"Each row uses {len(runs)} independent original controllers or forecasters, two independent data collections per original, and two fits per collection. {POPULATION[study]} Each original receives equal weight. A spread after ± is the sample standard deviation across originals. A paired difference subtracts the reference on the same cases before averaging. Intervals estimate the mean difference at 95% confidence. The two-sided p-value compares the paired mean with zero. Adjusted p-values use Holm's correction across the two primary comparisons, and separately across the secondary contrasts. A dash indicates a reference row, an exact identity or an undefined sampling test. [Methods and definitions](../PROTOCOL.md) · [Frozen precision and power](design.json) · [Independent repeated measurements](repeats.json)",
        "",
        "## Planned comparisons",
        "",
        "| Comparison | Measure | Difference ± spread | 95% interval | Target / attained half-width | Raw / adjusted p |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for p, r in zip(plan["contrasts"], summary["primary"]):
        half = (r["ci95"][1] - r["ci95"][0]) / 2
        text.append(
            f"| {names[r['method']]} minus {names[r['reference']]} | {MEASURES[r['endpoint']]} | {fmt(r['mean'])} ± {fmt(r['sd'])} | {interval(r)} | {fmt(p['target_half_width'])} / {fmt(half)} | {fmt(r['p'])} / {fmt(r['holm_p'])} |"
        )
    for measure in dict.fromkeys(r["endpoint"] for r in summary["measures"]):
        text.extend(
            [
                "",
                f"## {MEASURES[measure]}",
                "",
                "| Method | Mean ± spread | Reference | Paired change ± spread | 95% interval | Raw / adjusted p |",
                "|---|---:|---|---:|---:|---:|",
            ]
        )
        for r in summary["measures"]:
            if r["endpoint"] != measure:
                continue
            base = f"| {names[r['method']]} | {fmt(r['mean'])} ± {fmt(r['sd'])} |"
            pair = r.get("paired")
            if pair is None:
                text.append(base + " — | — | — | — |")
            else:
                text.append(
                    base
                    + f" {names[r['reference']]} | {fmt(pair['mean'])} ± {fmt(pair['sd'])} | {interval(pair)} | {fmt(pair['p'])} / {fmt(pair['holm_p'])} |"
                )
    (folder / "results.md").write_text("\n".join(text) + "\n", encoding="utf8")


if __name__ == "__main__":
    for domain in DESIGNS:
        tables(domain)
