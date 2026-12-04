"""Render paired learned comparisons, exact fixed-panel results and example fit residuals."""

from itertools import combinations, product
import json

import numpy as np
from scipy.special import softmax
from run_phase_vii import OUT, STUDIES, block_metrics, save, summarize_study
from policy_value_isomorph.sequence_policy import ColorSource, TOKENS
from policy_value_isomorph.token_recovery import joint, law, partition, token_scores, tv

NAMES = {
    "one_wording": "Favorite, one wording",
    "favorite": "Favorite only",
    "pairs": "Six pair winners",
    "draws": "32 draws",
    "draws6": "Six draws",
    "native": "Fit native log probabilities",
    "native_greedy": "Native greedy tokens",
    "native_product": "Native most probable string",
    "token_product": "Product of fitted token laws",
    "joint_counts": "Fit complete strings",
    "outcome": "VNM supplied task reward, native continuation then replan",
    "vary_menu": "Change only candidate menus",
    "vary_fit": "Change only initialization",
    "restricted_fit": "Fitted scores restricted to three offered tokens",
    "all_tokens": "Fit with all tokens offered",
    "menu_main": "Menu component",
    "fit_main": "Initialization component",
    "interaction": "Menu–fit interaction",
    "total": "Total four-cell variance",
}
METRICS = {
    "token_tv": "Next-token probability error (mass)",
    "favorite": "Fraction copying the favorite",
    "next_choice": "Fraction copying the next choice after removal",
    "token_order": "Fraction of token pairs ordered as in the original",
    "wording_change_error": "Absolute error in the native probability change under rewording (half-sum)",
    "sequence_tv": "Complete-output probability error (mass)",
    "joint_tv": "Complete-output probability error (mass)",
    "training_mse": "Training mean squared error against each method’s own centered log targets",
    "task_points": "Expected task points per request",
    "greedy_agreement": "Fraction copying the native greedy two-token output",
    "first_then_native": "Expected points with a forced first token and a native sampled second token",
    "sequence_order": "Fraction of complete-output pairs ordered as in the original",
    "sampled_task_points": "Expected points when sampling a whole output",
    "generated_tv": "Distance between the two generated output laws (mass)",
    "token_order_disagreement": "Fraction of token pairs changing order",
    "sequence_order_disagreement": "Fraction of complete-output pairs changing order",
    "wording_distance_change": "Absolute change in distance between synonymous prompts’ output laws",
    "probability_variance": "Variance across the crossed design (squared output probability)",
    "omitted_token_mass": "Mean original probability outside the offered menu",
    "same_support_token_tv": "Token probability error after conditioning both models on the same menu",
    "removal_task_points": "Expected points after removing the original favorite first token",
    "removed_root_tv": "Root probability error after removing the original favorite",
    "wording_points_change": "Task points on second wording minus first wording",
}
INTRO = {
    "access": "The fits observe full-menu favorites on one or both wordings, six pair winners, 32 sampled tokens, or exact native log probabilities.",
    "budget": "Six sampled tokens and six pair winners use the same observation budget per prefix.",
    "trajectory": "Native greedy chooses each favorite in turn. The native and fitted products rank complete strings by the product of conditional probabilities. A direct fit learns from complete-string counts. The VNM expected-utility rule maximizes the supplied matching reward with native continuation and replans at the second step.",
    "stability": "Two distinct menus per prefix cross both independently initialized fits. Each menu excludes one uniformly selected token. The same fitted model predicts on each menu. The same menu is used for both fits. The reference for native errors is the fit with all tokens offered.",
    "sampling": "Pair or sampled-token fits divide their scores by the named temperature before normalization. Smaller values put more mass on the favorite. Reconstruct the full two-token law by multiplying the resulting conditionals.",
}


def name(key):
    if key.startswith(("pairs_", "draws_")):
        method, t = key.split("_")
        return NAMES[method] + f", temperature {t}"
    return NAMES[key]


def metric(key):
    if key.startswith("native_"):
        return "Relative to native full distribution · " + METRICS[key[7:]]
    return METRICS[key]


def num(x):
    return "—" if x is None else f"{x:.5g}"


def interval(row):
    return "[" + ", ".join(map(num, row["ci95"])) + "]"


def tables(study):
    folder = OUT / study

    def parse(f):
        return json.loads((folder / f).read_text())

    runs, plan = parse("repeats.json"), parse("design.json")
    assert [x["seed"] for x in runs] == plan["confirmation_seeds"]
    summary = summarize_study(list(map(block_metrics, runs)), plan, STUDIES[study][2])
    save(folder / "summary.json", summary)
    lines = [
        f"# {study.capitalize()} measurements",
        "",
        INTRO[study],
        "",
        f"Each row averages over {len(runs)} independent originals. Each original has two grouped splits and two fit initializations per split. Each split tests four requests, both wordings, five prefixes per wording and all 16 complete strings per wording. ± gives the sample standard deviation across originals. Probability distance is half the sum of absolute mass differences. Copying, ordering agreement and task points favor larger values. Probability errors and ordering disagreement favor smaller values. Training residuals use each method’s own target. A paired change subtracts the comparison method within each original. The individual 95% intervals estimate mean changes across originals. Two-sided p-values use a zero-mean paired reference, adjusted by Holm within the primary or secondary family. A dash means a reference, a descriptive measure, or zero estimated sampling variance. [Design, definitions and access](../PROTOCOL.md) · [Individual repeats](repeats.json) · [Frozen precision and power](design.json)",
        "",
        "## Planned differences",
        "",
        "| Comparison | Measure | Change ± spread | 95% interval | Planned / attained half-width | Raw / adjusted p |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for r, spec in zip(summary["primary"], plan["contrasts"], strict=True):
        half = (r["ci95"][1] - r["ci95"][0]) / 2
        lines.append(
            f"| {name(r['method'])} minus {name(r['reference'])} | {metric(r['endpoint'])} | {num(r['mean'])} ± {num(r['sd'])} | {interval(r)} | {num(spec['target_half_width'])} / {num(half)} | {num(r['p'])} / {num(r['holm_p'])} |"
        )
    for k in dict.fromkeys(r["endpoint"] for r in summary["measures"]):
        lines += [
            "",
            f"## {metric(k)}",
            "",
            "| Method | Mean ± spread | Reference | Change ± spread | 95% interval | Raw / adjusted p |",
            "|---|---:|---|---:|---:|---:|",
        ]
        for r in summary["measures"]:
            if r["endpoint"] != k:
                continue
            line = f"| {name(r['method'])} | {num(r['mean'])} ± {num(r['sd'])} |"
            pair = r.get("paired")
            if pair:
                line += f" {name(r['reference'])} | {num(pair['mean'])} ± {num(pair['sd'])} | {interval(pair)} | {num(pair['p'])} / {num(pair['holm_p'])} |"
            else:
                line += " — | — | — | — |"
            lines.append(line)
    (folder / "results.md").write_text("\n".join(lines) + "\n", encoding="utf8")


def identical_choices_example():
    """Enumerate two originals with identical restricted favorites and distinct probabilities."""
    seed = 91
    weights = ColorSource(seed).table().astype(int)
    alternative = weights**2
    menus = [menu for n in range(1, 5) for menu in combinations(range(4), n)]
    matched = sum(
        int(np.sum(weights[..., menu].argmax(-1) == alternative[..., menu].argmax(-1)))
        for menu in menus
    )
    original, squared = law(weights), law(alternative)
    paths = [joint(p).reshape(16, 2, 16) for p in (original, squared)]
    save(
        OUT / "identical_choices.json",
        dict(
            seed=seed,
            alternative="square each positive integer weight before normalizing at each prefix",
            histories=160,
            menus_per_history=len(menus),
            matching_replies=matched,
            token_probability_distance=float(tv(original, squared).mean()),
            prompts=32,
            complete_output_distance=float(tv(*paths).mean()),
        ),
    )


def fit_examples():
    block = json.loads((OUT / "access" / "repeats.json").read_text())[0]
    run = block["rows"][0]
    ds = run["data_seed"]
    train, _, test = partition(ds)
    p = law(ColorSource(block["seed"]).table())
    scores, loss = token_scores(p, "draws", ds, run["init_seed"])
    fitted = softmax(scores, axis=-1)
    examples = []
    for kind, ids in (("fitted", train), ("withheld", test)):
        for group, w, e in product(ids, range(2), range(5)):
            original = p[group, w, e]
            est = fitted[group, w, e]
            if original.argmax() == est.argmax():
                continue
            # Exactly the training observation stream for a fitted request; new observations for a holdout.
            rng = np.random.default_rng(np.random.SeedSequence([ds, int(group), 31]))
            counts = rng.multinomial(32, p[group].reshape(-1, 4)).reshape(2, 5, 4)[w, e]
            examples.append(
                dict(
                    population=kind,
                    request=[TOKENS[group // 4], TOKENS[group % 4]],
                    wording=w,
                    prior_output=None if e == 0 else TOKENS[e - 1],
                    observed_counts=counts.tolist(),
                    native_expected=(32 * original).tolist(),
                    fitted_expected=(32 * est).tolist(),
                    native_favorite=TOKENS[original.argmax()],
                    fitted_favorite=TOKENS[est.argmax()],
                )
            )
            break
    save(
        OUT / "fit_examples.json",
        dict(
            source=block["seed"],
            collection=ds,
            initialization=run["init_seed"],
            optimized_target="centered log of normalized observed counts with 0.5 added per token",
            training_mse=loss,
            token_order=TOKENS,
            examples=examples,
        ),
    )


def fixed_tables():
    data = json.loads((OUT / "interventions.json").read_text())
    lines = [
        "# Fixed language and agent comparisons",
        "",
        "A token is one output symbol. Favorite-only assigns half a count per option plus one for the observed favorite. Pair scores use one plus observed pair wins. Native uses the model’s own log probabilities. VNM (von Neumann–Morgenstern) supplied utility for the agent uses expected correct-answer points less read cost given a best-informed final answer. Temperature divides scores before sampling. At zero choose a greatest score with the declared tie rule. Every row enumerates its complete named panel and possible answers, conditional on the recorded model. The language response is conditional on the four offered tokens. For tools, probability distance compares whole observed paths including correctness. Task points favor larger values. New-menu agreement scores the favorite with the original favorite removed. Transfer agreement reuses the first wording’s ordering on the second. [Rules and denominators](PROTOCOL.md#sampling-and-interventions) · [Full measurements](interventions.json)",
        "",
    ]
    for key, title in (
        ("language", "32 letter prompts, 16 wording pairs"),
        ("color_words", "16 color-word prompts, eight wording pairs"),
        ("agent", "Four requests, two wording pairs, four weighted hidden worlds"),
    ):
        rows = data[key]["rows"]
        base = next(r for r in rows if r["method"] == "native" and r["temperature"] == 1)
        lines += [
            f"## {title}",
            "",
            "| Scores | Temperature | Probability distance from native | Points | Points minus native sampling at 1 | Points after removal | New-menu agreement | Wording transfer agreement | Transfer probability distance |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for r in rows:
            label = {
                "native": "Native",
                "favorite": "Favorite only",
                "pairs": "Pair wins",
                "utility": "VNM supplied utility, best-informed final answer",
            }[r["method"]]
            distance = r["trajectory_tv" if key == "agent" else "token_tv"]
            lines.append(
                f"| {label} | {num(r['temperature'])} | {num(distance)} | {num(r['task_points'])} | {num(r['task_points'] - base['task_points'])} | {num(r['removal_points'])} | {num(r['removal_choice'])} | {num(r['wording_transfer_agreement'])} | {num(r['wording_transfer_tv'])} |"
            )
        lines.append("")
    (OUT / "fixed_results.md").write_text("\n".join(lines), encoding="utf8")


if __name__ == "__main__":
    for study in STUDIES:
        tables(study)
    fit_examples()
    identical_choices_example()
    fixed_tables()
