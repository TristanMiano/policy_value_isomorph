"""Publish source-weighted tables, exact weights and examples from the hidden-unit experiments."""

from collections import defaultdict
import json
import numpy as np
from phase_viii_report import OUT, GAMES, gzipjson, numeric
from phase_viii_statistics import stat, holm
from phase_viii_fit import ROLES, configs, key

NAMES = {
    "frequencyQ": "Copying, board and move",
    "constantV": "VNM, constant final score",
    "pathV": "VNM, demonstrated final move",
    "frequencyV": "Copying, board alone",
}


def disp(x, scale=1, digits=2):
    return f"{x[0] * scale:.{digits}f} ± {x[1] * scale:.{digits}f}"


def readme(name, lines):
    (OUT / name).write_text("\n".join(lines).rstrip() + "\n", encoding="utf8")


def put(name, store):
    (OUT / name).write_text(json.dumps(store, default=numeric, allow_nan=False, indent=1) + "\n")


def numbers(v, g):
    s = stat(v, g)
    return [s["mean"], s["sd"], *s["ci"]]


def interpret(label):
    key = {
        "favorite": "original chooses this move",
        "stop": "game ends",
        "own_complete": "mover completes a line",
        "own_open_line": "mover has an open near-complete line",
        "other_open_line": "opponent has an open near-complete line",
        "uniform_mover": "mover's chance of winning under random play",
        "uniform_other": "opponent's chance of winning under random play",
        "uniform_X": "X's chance of winning under random play",
        "uniform_O": "O's chance of winning under random play",
        "uniform_draw": "chance of a draw under random play",
        "pieces": "number of pieces",
        "seat_O": "O is moving",
        "center_move": "move is central",
        "copy_X": "X wins under original self-play",
        "copy_O": "O wins under original self-play",
        "copy_draw": "draw under original self-play",
    }
    if label in key:
        return key[label]
    if label.startswith("move_"):
        return "placement " + label.split("_")[-1]
    return (
        ("mover" if label.startswith("own") else "opponent") + " occupies cell " + label.split("_")[-1]
    )


def supplements(ids):
    data = {}
    paired = []
    for g in GAMES:
        by = defaultdict(list)
        examples = {}
        for b in ids:
            rep = defaultdict(list)
            for k in (0, 1):
                old = json.loads((OUT / "fits" / g / f"{b}_{k}" / "meta.json").read_text())
                unit = gzipjson(OUT / "units" / g / f"{b}_{k}.json.gz")["rows"]
                new = gzipjson(OUT / "narrow" / g / f"{b}_{k}.json.gz")
                info = gzipjson(OUT / "examples" / g / f"{b}_{k}.json.gz")
                for j, field in enumerate(("win", "draw", "loss")):
                    rep[f"original/{field}"].append(info["wdl"][j])
                if "examples" in info:
                    examples = info["examples"]
                if g == "tictactoe":
                    for field in (
                        "own_teacher_matches",
                        "optimal_moves",
                        "mean_payoff_forgone",
                        "same_minimax_move",
                    ):
                        rep["original/" + field].append(info["cert"][field])
                else:
                    for name, ls in info["sparse"]["rows"].items():
                        for j, v in enumerate(ls):
                            for field, val in v.items():
                                rep[f"sparse/{name[2:]}/{j}/{field}"].append(val)
                for role in ("frequencyQ", "constantV", "pathV"):
                    for f in (0, 1):
                        original = f"{f}_{key(role, 2, 2, False)}"
                        t = new[f"{f}_{role}"]
                        for field, x, y in (
                            ("inactive", t["main"]["inactive"], unit[original]["main"]["inactive"]),
                            ("agreement", t["fit"]["agreement"], old[original]["agreement"]),
                            ("win", t["fit"]["wdl"][0], old[original]["wdl"][0]),
                            (
                                "effective_units",
                                t["main"]["effective_units"],
                                unit[original]["main"]["effective_units"],
                            ),
                        ):
                            rep[f"repair/{role}/{field}"].append(x)
                            rep[f"change/{role}/{field}"].append(x - y)
            if g == "tictactoe":
                hist = gzipjson(OUT / "historical" / f"{b}.json.gz")["rows"]
                for models in hist.values():
                    for width, row in models.items():
                        group = "historical" if row["actual"] else width
                        for j, method in enumerate(("direct", "visit_VNM", "outcome_VNM")):
                            for field in ("agreement", "anchor_flip", "control_flip"):
                                rep[f"planner/{group}/{method}/{field}"].append(
                                    row["decoders"][j][field]
                                )
                            rep[f"planner/{group}/{method}/win"].append(row["decoders"][j]["wdl"][0])
                        u = row["interpretation"]
                        c = row["anchor"]
                        rep[f"planner/{group}/unit_r"].append(abs(u["test_r"][c]))
            for field, vs in rep.items():
                by[field].append(np.mean(vs))
        data[g] = {"measures": {field: numbers(v, g) for field, v in by.items()}, "examples": examples}
        for field, v in by.items():
            if field.startswith("change/"):
                paired.append(dict(game=g, field=field, **stat(v, g)))
    holm(paired)
    put("supplement.json", dict(games=data, paired=paired))
    return data


def tables():
    ids = json.loads((OUT / "confirmation.json").read_text())["blocks"]
    supplements(ids)
    absolute = gzipjson(OUT / "absolute.json.gz")
    primary = json.loads((OUT / "primary.json").read_text())
    lines = [
        "# Hidden-unit measurements",
        "",
        "A hidden unit supplies one number to the next layer. Direct copying fits the fraction of visits taking each legal move. Von Neumann–Morgenstern (VNM) here means choosing the highest learned expected score of a complete game under uniform continuations. Its unsigned final-move score is constant or depends on the demonstrated final choice. Width counts units in the last hidden layer. Depth counts hidden layers. Fixed means that the hidden weights retain their random initialization. Each cell gives the mean ± sample standard deviation across 16 originals after averaging both partitions and both network initializations. Board examples and interpretations are in the [phase report](../../PHASE_VIII.md).",
        "",
        "## Architectures",
        "",
        "Agreement is the percentage of withheld boards on which the original's move is recovered. Win, draw and loss percentages give both seats and four opponent groups equal weight. Loss during fitting is the mean squared value error plus 0.1 times the negative log probability of the correct stopping indicator. Each board and then its eligible moves receive equal weight.",
        "",
    ]
    for g in GAMES:
        lines += [
            f"### {g}",
            "",
            "| Objective | Width | Depth | Hidden weights | Fitting loss | Value squared error | Agreement % | Win % | Draw % | Loss % |",
            "|---|---:|---:|---|---:|---:|---:|---:|---:|---:|",
        ]
        for cfg in configs("confirm"):
            r, w, depth, fixed = cfg
            m = absolute[g][key(*cfg)]
            cols = [
                disp(m[k], s, 3 if s == 1 else 1)
                for k, s in (
                    ("training_loss", 1),
                    ("value_mse", 1),
                    ("agreement", 100),
                    ("wdl/0", 100),
                    ("wdl/1", 100),
                    ("wdl/2", 100),
                )
            ]
            lines.append(
                "| "
                + " | ".join([NAMES[r], str(w), str(depth), "fixed" if fixed else "trained", *cols])
                + " |"
            )
        lines.append("")
    lines += [
        "## Confirmation comparisons",
        "",
        "Association is the absolute held-out correlation of a unit selected for its association on training boards. Favorite compares copying minus constant-score VNM. Stopping compares constant-score VNM minus copying. The intervention changes one candidate board's most influential unit to another legal board's activity. The move-change comparison subtracts copying from constant-score VNM. Each row gives the paired difference, its sample spread, individual 95% interval and two-sided p-value under a zero average difference. The last column adjusts all 12 tests together by Holm's method.",
        "",
        "| Game | Width | Measure | Mean difference ± spread | 95% interval | Raw p | Adjusted p |",
        "|---|---:|---|---:|---:|---:|---:|",
    ]
    for r in primary:
        lo, hi = r["ci"]
        lines.append(
            f"| {r['game']} | {r['width']} | {r['metric']} | {r['mean']:+.3f} ± {r['sd']:.3f} | [{lo:.3f}, {hi:.3f}] | {r['p']:.3g} | {r['adjusted_p']:.3g} |"
        )
    lines += [
        "",
        "## Seat-specific and earlier-layer predictions",
        "",
        "The two single units are selected on training boards, one per absolute seat. Explained variance measures held-out squared-error reduction relative to always predicting the training mean. A negative result means greater error than that reference. The routed probe fits a different linear combination of the whole layer for each mover. The final two columns count the percent of withheld moves changed by replacing the three selected earlier contributions to one final unit, or three randomly chosen contributions. X and O chances here use random continuations. The archive also gives the three outcomes under original self-play.",
        "",
        "| Game and objective | Width | Single X | Single O | Whole layer X | Whole layer O | Routed X | Routed O | Selected flip % | Random flip % |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for g in GAMES:
        for r in ROLES:
            for w in (2, 8):
                m = absolute[g][key(r, w, 2, False)]
                vals = [
                    disp(m[f"seat/1/random/{field}/{seat}"])
                    for field in ("single_r2", "layer_r2", "routed_r2")
                    for seat in (0, 1)
                ]
                lines.append(
                    "| "
                    + " | ".join(
                        [
                            g + " " + NAMES[r],
                            str(w),
                            *vals,
                            disp(m["path0/selected_flip"], 100, 1),
                            disp(m["path0/control_flip"], 100, 1),
                        ]
                    )
                    + " |"
                )
    lines += [
        "",
        "## Changed choices and objectives",
        "",
        "Removal excludes the original favorite and compares its next choice on boards with at least two legal moves. Cost subtracts 0.25 from the center move's original score after rescaling the legal range to one. Probability error is half the sum of absolute probability differences at temperature 0.25. Winning opportunity forgone is the highest candidate chance of winning under uniform replies and continuations minus the chosen candidate's chance. Connect Four uses the same 24 sampled continuations per successor for that reference, so taking the maximum can inflate the apparent opportunity. Methods and their information access are defined in the [study guide](README.md).",
        "",
        "| Game | Width-eight recipient | Predictor | Replacement % | Cost agreement % | Probability error | Winning opportunity forgone |",
        "|---|---|---|---:|---:|---:|---:|",
    ]
    for g in GAMES:
        for role in ("frequencyQ", "constantV"):
            m = absolute[g][key(role, 8, 2, False)]
            for method in (
                "retained",
                "clone",
                "choice_clone",
                "calibrated",
                "cells",
                "local",
                "saliency",
                "concepts",
                "source_scores",
                "source_probabilities",
            ):
                vals = [
                    disp(m[f"alignment/transfer/{method}/{k}"], s)
                    for k, s in (
                        ("remove", 100),
                        ("cost", 100),
                        ("probability_error", 1),
                        ("win_regret", 1),
                    )
                ]
                lines.append("| " + " | ".join([g, NAMES[role], method, *vals]) + " |")
    readme("results.md", lines)
    atlas = [
        "# Reading one network at a time",
        "",
        "These are exact readouts of the first confirmation original, first partition and first initialization. Displayed coefficients are rounded. A readout combines the nonnegative hidden activities h with the listed weights in unit order, then adds its bias. Correlation is signed and measured on withheld moves. Each unit's candidate explanation was selected on training moves. A correlation near zero or an unvarying unit provides little interpretation. The last column measures the percentage of decisions changed when that unit alone took the activation of another legal candidate board of the same seat at similar depth. Each replacement changes one candidate score while holding the other legal options fixed.",
        "",
    ]
    for g in GAMES:
        rows = gzipjson(OUT / "units" / g / "220_0.json.gz")["rows"]
        for role in ROLES:
            for w in (2, 8):
                v = rows["0_" + key(role, w, 2, False)]
                l = v["layers"][-1]
                e = l["intervention"]
                u = e["anchor"]
                weights = v["readout"]["weights"]
                atlas += [
                    f"## {g}, {NAMES[role]}, {w} final units",
                    "",
                    f"Score = {v['readout']['bias']:+.4f} + ({', '.join(f'{x:+.4f}' for x in weights)}) · h.",
                    "",
                    "| Unit | Candidate meaning | Held-out correlation | Active % | Change in chosen move % |",
                    "|---:|---|---:|---:|---:|",
                ]
                for i, label in enumerate(l["labels"]):
                    atlas.append(
                        f"| {i} | {interpret(label) if l['sd'][i] > 0 else 'Constant on withheld cases'} | {l['test_r'][i]:+.3f} | {100 * l['active'][i]:.1f} | {100 * e['flips'][i]:.1f} |"
                    )
                path = v["paths"][0]
                early = v["layers"][0]
                atlas += [
                    "",
                    f"The training-selected final unit is {u}. The three largest earlier contributors by absolute incoming weight times training activation spread are listed below. The weighted sum from those inputs enters the final unit before negative values are set to zero.",
                    "",
                    "| Earlier unit | Weight into selected final unit | Candidate meaning | Held-out correlation |",
                    "|---:|---:|---|---:|",
                ]
                for i in path["selected"]["units"]:
                    atlas.append(
                        f"| {i} | {path['weights'][i]:+.4f} | {interpret(early['labels'][i])} | {early['test_r'][i]:+.3f} |"
                    )
                atlas += [
                    "",
                    f"Changing those three paths changed {100 * path['selected']['flip']:.1f}% of the {e['cases']} decisions. Changing three randomly selected paths changed {100 * path['control']['flip']:.1f}%.",
                    "",
                ]
    readme("unit_atlas.md", atlas)


if __name__ == "__main__":
    tables()
