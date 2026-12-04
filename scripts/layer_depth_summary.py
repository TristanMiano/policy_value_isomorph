"""Source-level paired estimates, pilot precision and multi-comparison reporting."""

import argparse
from collections import defaultdict
import gzip
import json
import numpy as np
from scipy.stats import t
from layer_depth_data import OUT, METHODS
from phase_viii_statistics import stat, holm


def load(path):
    with gzip.open(path, "rt") as f:
        return json.load(f)


def flatten(row):
    out = {}
    for step, measures in row["history"].items():
        for method, geo in measures.items():
            matrices = {k: np.asarray(v) for k, v in geo.items()}
            matrices["same_objective"] = (
                matrices["policy_twin"] + matrices["value_twin"]
            ) / 2
            matrices["gap"] = matrices["same_objective"] - matrices["independent"]
            for name, m in matrices.items():
                for i, j in np.ndindex(m.shape):
                    out[f"{step}/{method}/{name}/{i + 1}/{j + 1}"] = m[i, j]
    for name, rows in row["probes"].items():
        for j, (move, ret) in enumerate(rows):
            for k, v in (("move", move), ("return", ret)):
                out[f"probe/{name}/{j + 1}/{k}"] = v
    for method, items in row["maps"].items():
        pairs = defaultdict(list)
        for item in items:
            pair = "/".join(item[k].rstrip("01") for k in ("sender", "receiver"))
            pairs[pair].append(item["metrics"])
        for pair, rs in pairs.items():
            for i, (error, change) in enumerate(np.mean(rs, axis=0)):
                out[f"map/{method}/{pair}/{i + 1}/error"] = error
                out[f"map/{method}/{pair}/{i + 1}/change"] = change
    for name, meta in row["evaluated"].items():
        if name == "source":
            continue
        for k in ("loss", "agreement", "self_draw", "edges", "roots", "visits"):
            out[f"fit/{name}/{k}"] = meta[k]
        for j, k in enumerate(("win", "draw", "loss")):
            out[f"game/{name}/{k}"] = meta["wdl"][j]
    for k in ("agreement", "self_draw"):
        out["source/" + k] = np.mean([r[k] for r in row["evaluated"]["source"]])
    for j, k in enumerate(("win", "draw", "loss")):
        out["source/" + k] = np.mean([r["wdl"][j] for r in row["evaluated"]["source"]])
    for name, vals in row["shuffled"].items():
        for i, x in enumerate(vals):
            out[f"shuffle/{name}/{i + 1}"] = x
    for k in ("boards", "test_roots", "distinct_observed"):
        out[k] = row[k]
    for name in METHODS:
        for root in ("probe", "fit", "game", "shuffle"):
            prefix = f"{root}/{name}0/"
            for k in list(out):
                if k.startswith(prefix):
                    suffix = k[len(prefix) :]
                    out[f"{root}/{name}/{suffix}"] = (
                        out[k] + out[f"{root}/{name}1/{suffix}"]
                    ) / 2
    return out


def blocks(family, g, ids):
    results = defaultdict(list)
    for b in ids:
        folder = OUT / family / g / f"block_{b}"
        parts = [flatten(load(folder / f"result_{k}.json.gz")) for k in (0, 1)]
        for key, v in parts[0].items():
            results[key].append(float((v + parts[1][key]) / 2))
    return results


def plan():
    rows = []
    for g in ("tictactoe", "connect4"):
        vals = blocks("deep", g, range(200, 204))
        for role in METHODS[1:]:
            for i in range(1, 5):
                key = f"640/{role}/gap/{i}/{i}"
                v = stat(vals[key], g)

                def half(n):
                    df = n - 1 if g == "tictactoe" else v["df"] * (n / 2 - 1)
                    return float(t.ppf(0.975, df) * v["se"] * (4 / n) ** 0.5)

                n = next((n for n in range(8, 17, 2) if half(n) <= 0.05), 16)
                rows.append(
                    dict(
                        game=g,
                        method=role,
                        layer=i,
                        pilot=v,
                        planned=n,
                        projected_halfwidth=half(n),
                    )
                )
    n = max(r["planned"] for r in rows)
    (OUT / "plan.json").write_text(
        json.dumps(
            dict(
                blocks=list(range(220, 220 + n)),
                pilot=list(range(200, 204)),
                contrasts=rows,
            ),
            indent=1,
        )
        + "\n"
    )
    print(
        n,
        "originals per game",
        "pilot projected half-width range",
        min(r["projected_halfwidth"] for r in rows),
        max(r["projected_halfwidth"] for r in rows),
    )


def summarize():
    ids = json.loads((OUT / "plan.json").read_text())["blocks"]
    main = []
    adjacent = []
    source_adjacent = []
    actual = []
    totals = {}
    for family, g, L in (
        ("deep", "tictactoe", 4),
        ("deep", "connect4", 4),
        ("native", "tictactoe", 2),
    ):
        data = blocks(family, g, ids)
        totals[family + "/" + g] = {k: stat(v, g) for k, v in data.items()}
        for name in METHODS[1:]:
            for i in range(1, L + 1):
                v = data[f"640/{name}/gap/{i}/{i}"]
                policy = data[f"640/{name}/source_policy/{i}/{i}"]
                value = data[f"640/{name}/source/{i}/{i}"]
                actual.append(
                    dict(
                        family=family,
                        game=g,
                        method=name,
                        layer=i,
                        **stat(np.array(policy) - value, g),
                    )
                )
                r = dict(
                    family=family,
                    game=g,
                    method=name,
                    layer=i,
                    originals=v,
                    **stat(v, g),
                )
                if family == "deep":
                    main.append(r)
                if i > 1:
                    prior = data[f"640/{name}/source/{i - 1}/{i - 1}"]
                    change = np.array(value) - prior
                    source_adjacent.append(
                        dict(
                            family=family,
                            game=g,
                            method=name,
                            layer=i,
                            originals=change.tolist(),
                            **stat(change, g),
                        )
                    )
                    prev = data[f"640/{name}/gap/{i - 1}/{i - 1}"]
                    adjacent.append(
                        dict(
                            family=family,
                            game=g,
                            method=name,
                            layer=i,
                            **stat(np.array(v) - prev, g),
                        )
                    )
    holm(main)
    holm(adjacent)
    holm(source_adjacent)
    holm(actual)
    (OUT / "contrasts.json").write_text(
        json.dumps(
            dict(
                primary=main,
                adjacent=adjacent,
                source_next_minus_previous=source_adjacent,
                source_policy_minus_value=actual,
            ),
            indent=1,
        )
        + "\n"
    )
    with gzip.open(OUT / "summary.json.gz", "wt") as f:
        json.dump(totals, f, allow_nan=False, separators=(",", ":"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=("plan", "summarize"))
    if ap.parse_args().command == "plan":
        plan()
    else:
        summarize()
