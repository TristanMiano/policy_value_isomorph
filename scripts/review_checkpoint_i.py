"""Aggregate the checkpoint's paired board measurements at the independent-player level."""

import argparse
from collections import defaultdict
import gzip
import json

import numpy as np
from scipy.stats import t

from checkpoint_i_policies import DEST
from phase_viii_fit import OUT, GAMES
from phase_viii_statistics import stat, holm


def load(path):
    with gzip.open(path, "rt") as f:
        return json.load(f)


def family(label):
    for prefix, name in (
        ("next_choice_", "next choice"),
        ("win_here_", "winning move"),
        ("block_here_", "blocking move"),
        ("next_cell_", "cell"),
        ("previous_cell_", "cell"),
        ("legal_", "legal move"),
    ):
        if label.startswith(prefix):
            return name
    if label in ("next_win", "previous_win", "X_win", "O_win", "draw"):
        return "outcome"
    if label.endswith("open_line"):
        return "open line"
    return label


def metrics(row, labels):
    result = dict(next_choice=row["next_choice"])
    for i, k in enumerate(("next_win", "previous_win", "X_win", "O_win", "draw")):
        for field in ("outcome_r2", "routed_r2", "single_r"):
            v = row[field][i]
            result[f"{field}/{k}"] = abs(v) if field == "single_r" else v
    categories = [
        family(labels[i]) if sd > 0 else "constant"
        for i, sd in zip(row["labels"], row["sd"])
    ]
    for name in dict.fromkeys([*map(family, labels), "constant"]):
        result["share/" + name] = categories.count(name) / len(categories)
    if "effect" in row:
        e = row["effect"]
        u = e["anchor"]
        result.update(
            {
                k: e[k]
                for k in (
                    "selected_flip",
                    "random_expected_flip",
                    "equal_step_control",
                    "copy_rate",
                )
            }
        )
        result["anchor_r"] = abs(row["r"][u])
        for cat in set(map(family, labels)) | {"constant"}:
            result["anchor/" + cat] = float(categories[u] == cat)
    if "fit" in row:
        result.update(row["fit"])
    return result


def aggregate(g, ids, stage):
    blocks = defaultdict(lambda: defaultdict(list))
    for b in ids:
        rep = defaultdict(lambda: defaultdict(list))
        for k in (0, 1):
            d = load(DEST / g / f"{b}_{k}.json.gz")
            for name, row in d["rows"].items():
                for metric, v in metrics(row, d["labels"]).items():
                    config = (
                        name.rsplit("_", 1)[0] if name[-2:] in ("_0", "_1") else name
                    )
                    rep[config][metric].append(v)
            for pop in ("train", "held"):
                rep["population"][pop].append(d[pop])
            if g == "connect4":
                u = d["detectors"]
                for field in (
                    "unique_fit",
                    "unique_held",
                    "anchor_change",
                    "anchor_active",
                    "anchor_flips",
                ):
                    rep["detectors"][field].append(u[field])
                for group in range(12):
                    rep["detectors"][f"slot{group}"].append(float(u["groups"] == group))
            if stage == "confirm":
                m = load(OUT / "alignment" / g / f"{b}_{k}.json.gz")["rows"]
                for f in (0, 1):
                    for role in ("frequencyQ", "constantV"):
                        name = f"{f}_{role}_8_2_0"
                        for metric in ("remove", "win_regret"):
                            rep[role + "8"][metric].append(
                                m[name]["transfer"]["retained"][metric]
                            )
                        for idx in range(2 if g == "tictactoe" else 1):
                            for j in (0, 1):
                                for metric in ("cka", "flip", "reverse_flip"):
                                    rep[role + "8"][f"from{idx}_to{j}/{metric}"].append(
                                        m[name]["maps"][f"policy{idx}_to_{j}"][metric]
                                    )
        for config, row in rep.items():
            for k, vals in row.items():
                blocks[config][k].append(float(np.mean(vals)))
    return blocks


def build(stage):
    ids = (
        list(range(200, 204))
        if stage == "pilot"
        else json.loads((OUT / "confirmation.json").read_text())["blocks"]
    )
    result = dict(blocks=ids, games={}, comparisons=[], secondary=[])
    for g in GAMES:
        data = aggregate(g, ids, stage)
        result["games"][g] = dict(
            values=data,
            summary={
                config: {key: stat(v, g) for key, v in row.items()}
                for config, row in data.items()
            },
        )

        def compare(left, right, metric, other=None, primary=False):
            ref = other or metric
            vals = np.asarray(data[left][metric]) - data[right][ref]
            row = dict(
                game=g,
                left=left,
                right=right,
                metric=metric,
                reference=ref,
                values=vals.tolist(),
                **stat(vals, g),
            )
            result["comparisons" if primary else "secondary"].append(row)

        for role in ("frequencyQ", "constantV"):
            for metric in ("next_choice", "outcome_r2/next_win"):
                compare("original", role + "8", metric, primary=True)
            for w in (2, 8):
                for metric in ("next_choice", "outcome_r2/next_win"):
                    compare("policy" + str(w), role + str(w), metric)
        compare("original", "original", "selected_flip", "random_expected_flip")
        compare("original", "original", "selected_flip", "equal_step_control")
        if stage == "confirm":
            for m in ("remove", "win_regret"):
                compare("frequencyQ8", "constantV8", m)
    for name in ("comparisons", "secondary"):
        holm(result[name])
    if stage == "pilot":
        # Report precision conditional on the cohort available for retrospective review.
        for row in result["comparisons"]:
            n = len(ids)
            df = 15 if row["game"] == "tictactoe" else max(7, row["df"] * 7)
            row["projected_halfwidth_at_16"] = float(
                t.ppf(0.975, df) * row["se"] * np.sqrt(n / 16)
            )
    path = DEST / (stage + ".json")
    if not path.exists() or json.loads(path.read_text()) != result:
        path.write_text(json.dumps(result, separators=(",", ":"), allow_nan=False) + "\n")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("pilot", "confirm"))
    params = parser.parse_args()
    result = build(params.stage)
    for row in result["comparisons"]:
        print(
            row["game"],
            row["right"],
            row["metric"],
            round(row["mean"], 3),
            [round(x, 3) for x in row["ci"]],
        )
