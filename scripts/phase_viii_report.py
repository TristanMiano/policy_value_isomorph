"""Summarize fitted networks at the independent-original level and reconstruct readable equations."""

from collections import defaultdict
import gzip
import json

import numpy as np
from phase_viii_sources import OUT, GAMES
from phase_viii_fit import key
from phase_viii_statistics import stat, holm, primary
from phase_viii_analyze import numeric


def gzipjson(p):
    with gzip.open(p, "rt") as fp:
        return json.load(fp)


def numeric_fields(row, root=""):
    for k, v in row.items():
        name = f"{root}/{k}" if root else k
        if isinstance(v, dict):
            yield from numeric_fields(v, name)
        elif isinstance(v, (int, float)):
            yield name, v
        elif isinstance(v, list) and v and isinstance(v[0], (float, int)):
            for j, x in enumerate(v):
                yield f"{name}/{j}", x


def flatten(unit):
    result = dict(unit["main"])
    categories = (
        "cell",
        "location",
        "favorite",
        "selfplay_outcome",
        "random_outcome",
        "ending",
        "threat",
        "pieces",
        "seat_O",
        "constant",
    )
    for j, layer in enumerate(unit["layers"]):
        e = layer["intervention"]
        u = e["anchor"]
        cat = [name if sd > 0 else "constant" for name, sd in zip(layer["categories"], layer["sd"])]
        for label in categories:
            result[f"L{j}/anchor_{label}"] = float(cat[u] == label)
        for label in categories:
            result[f"L{j}/fraction_{label}"] = cat.count(label) / len(cat)
        for label in (
            "mean_abs",
            "signed",
            "flips",
            "rank_change",
            "semantic_mae",
            "semantic_flip_error",
            "control_abs",
            "control_flips",
            "gradient_mae",
        ):
            result[f"L{j}/{label}"] = e[label][u]
        for side in (0, 1):
            for label in ("signed", "abs", "flips"):
                result[f"L{j}/seat{side}_{label}"] = e[f"seat{side}"][label][u]
        result[f"L{j}/group_flips"] = e["group_flips"]
        result[f"L{j}/anchor_r"] = abs(layer["test_r"][u])
        result[f"L{j}/anchor_r2"] = layer["unit_r2"][u]
        result[f"L{j}/grad_sign"] = layer["gradient_same_direction"]
    for j, path in enumerate(unit["paths"]):
        for name in ("selected", "control"):
            for label in ("recipient_change", "predicted_mae", "score_change", "flip", "rank"):
                result[f"path{j}/{name}_{label}"] = path[name][label]
        result[f"path{j}/cancellation"] = path["cancellation"]
    return result


def sources(game, ids):
    blocks = defaultdict(list)
    for block in ids:
        records = defaultdict(lambda: defaultdict(list))
        for k in (0, 1):
            units = gzipjson(OUT / "units" / game / f"{block}_{k}.json.gz")["rows"]
            maps = gzipjson(OUT / "alignment" / game / f"{block}_{k}.json.gz")["rows"]
            dirs = gzipjson(OUT / "directions" / game / f"{block}_{k}.json.gz")
            meta = json.loads((OUT / "fits" / game / f"{block}_{k}" / "meta.json").read_text())
            for name, m in meta.items():
                cfg = name.split("_", 1)[1]
                record = dict(numeric_fields(m))
                record.update(flatten(units[name]))
                if name in maps:
                    record.update(numeric_fields(maps[name], "alignment"))
                if name in dirs["rows"]:
                    record.update(numeric_fields(dirs["rows"][name], "seat"))
                for field, value in record.items():
                    records[cfg][field].append(value)
            for field, val in numeric_fields(dirs["original"]):
                records["original"][field].append(val)
        for cfg, fields in records.items():
            blocks[cfg].append({k: float(np.mean(v)) for k, v in fields.items()})
    return blocks


def summary():
    ids = json.loads((OUT / "confirmation.json").read_text())["blocks"]
    main = primary(ids)
    absolute = {}
    secondary = []
    for game in GAMES:
        blocks = sources(game, ids)
        absolute[game] = {}
        for cfg, rows in blocks.items():
            entries = {}
            for k in rows[0]:
                x = stat([r[k] for r in rows], game)
                entries[k] = [x["mean"], x["sd"], *x["ci"]]
            absolute[game][cfg] = entries

        def compare(a, k, b, l):
            xs = blocks[a]
            ys = blocks[b]
            delta = [x[k] - y[l] for x, y in zip(xs, ys)]
            secondary.append(
                dict(game=game, left=a, measure=k, right=b, reference=l, **stat(delta, game))
            )

        for role in ("frequencyQ", "frequencyV", "constantV", "pathV"):
            for width in (2, 8):
                a = key(role, width, 2, False)
                for role2 in ("frequencyQ", "constantV"):
                    b = key(role2, width, 2, False)
                    if a == b:
                        continue
                    for metric in (
                        "agreement",
                        "wdl/0",
                        "favorite_r",
                        "stop_r",
                        "L1/flips",
                        "seat/gradient/reverse",
                        "seat/1/random/conditional_gain/0",
                        "seat/1/random/conditional_gain/1",
                    ):
                        compare(a, metric, b, metric)
                for j in (0, 1):
                    compare(a, f"L{j}/flips", a, f"L{j}/control_flips")
                    compare(a, f"L{j}/mean_abs", a, f"L{j}/control_abs")
                compare(a, "path0/selected_recipient_change", a, "path0/control_recipient_change")
                compare(a, "path0/selected_flip", a, "path0/control_flip")
                for concept in ("random", "copies"):
                    for seat in (0, 1):
                        compare(
                            a,
                            f"seat/1/{concept}/layer_error/{seat}",
                            a,
                            f"seat/1/{concept}/single_error/{seat}",
                        )
                        compare(
                            a,
                            f"seat/1/{concept}/routed_error/{seat}",
                            a,
                            f"seat/1/{concept}/layer_error/{seat}",
                        )
                        compare(
                            a,
                            f"seat/1/{concept}/routed_error/{seat}",
                            a,
                            f"seat/1/{concept}/seat_only_error/{seat}",
                        )
                for metric in ("remove", "cost", "probability_error", "win_regret"):
                    for baseline in (
                        "clone",
                        "cells",
                        "local",
                        "saliency",
                        "choice_clone",
                        "calibrated",
                        "source_probabilities",
                        "source_scores",
                        "concepts",
                    ):
                        compare(
                            a,
                            "alignment/transfer/retained/" + metric,
                            a,
                            "alignment/transfer/" + baseline + "/" + metric,
                        )
                for j in (0, 1):
                    for idx in range(2 if game == "tictactoe" else 1):
                        for other in ("cells", f"random_policy{idx}", f"twin{j}"):
                            for metric in ("cka", "relative_mse", "flip"):
                                compare(
                                    a,
                                    f"alignment/maps/policy{idx}_to_{j}/{metric}",
                                    a,
                                    f"alignment/maps/{other}_to_{j}/{metric}",
                                )
            for metric in ("agreement", "wdl/0", "anchor_flip", "effective_units"):
                for other in (key(role, 2, 2, False), key(role, 32, 2, False), key(role, 8, 2, True)):
                    compare(key(role, 8, 2, False), metric, other, metric)
        for j in range(2 if game == "tictactoe" else 1):
            for metric, other in (
                ("mse", "shuffled_mse"),
                ("concept_0.25/probability_shift", "random_0.25/probability_shift"),
            ):
                compare("original", f"hidden{j}/{metric}", "original", f"hidden{j}/{other}")
    holm(secondary)
    (OUT / "primary.json").write_text(json.dumps(main, indent=1, default=numeric) + "\n")
    for name, obj in (("absolute", absolute), ("paired", secondary)):
        with gzip.open(OUT / (name + ".json.gz"), "wt") as file:
            json.dump(obj, file, separators=(",", ":"), default=numeric, allow_nan=False)
    return absolute, main, secondary


if __name__ == "__main__":
    summary()
