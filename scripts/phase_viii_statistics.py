"""Freeze repeat counts from the pilot and report paired effects across original players."""

import gzip
import json
import numpy as np
from scipy.stats import t

from phase_viii_sources import OUT, GAMES


def stat(values, game):
    data = np.asarray(values, float)
    groups = [data] if game == "tictactoe" else [data[::2], data[1::2]]
    v = np.array([x.var(ddof=1) / len(x) / len(groups) ** 2 for x in groups])
    se = np.sqrt(sum(v))
    df = sum(v) ** 2 / sum(a * a / (len(x) - 1) for a, x in zip(v, groups)) if se else len(data) - 1
    m = float(data.mean())
    width = float(t.ppf(0.975, df) * se)
    return dict(
        n=len(data),
        mean=m,
        sd=float(data.std(ddof=1)),
        ci=[m - width, m + width],
        p=float(2 * t.sf(abs(m) / se, df)) if se else None,
        df=df,
        se=se,
    )


def holm(rows):
    ordered = sorted([r for r in rows if r["p"] is not None], key=lambda r: r["p"])
    prev = 0
    for i, r in enumerate(ordered):
        prev = max(prev, min(1, r["p"] * (len(ordered) - i)))
        r["adjusted_p"] = prev


def read(game, block, k, section):
    if section == "fits":
        return json.loads((OUT / section / game / f"{block}_{k}" / "meta.json").read_text())
    with gzip.open(OUT / section / game / f"{block}_{k}.json.gz") as f:
        return json.load(f)["rows"]


PRIMARY = [
    ("favorite_r", "frequencyQ", "constantV", 0.10),
    ("stop_r", "constantV", "frequencyQ", 0.10),
    ("anchor_flip", "constantV", "frequencyQ", 0.06),
]


def primary(ids):
    rows = []
    for game in GAMES:
        units = [[read(game, b, k, "units") for k in (0, 1)] for b in ids]
        for metric, left, right, precision in PRIMARY:
            for w in (2, 8):

                def series(role):
                    return np.array(
                        [
                            np.mean(
                                [
                                    part[f"{f}_{role}_{w}_2_0"]["main"][metric]
                                    for part in block
                                    for f in (0, 1)
                                ]
                            )
                            for block in units
                        ]
                    )

                x, y = series(left), series(right)
                rows.append(
                    dict(
                        game=game,
                        width=w,
                        metric=metric,
                        left=left,
                        right=right,
                        target=precision,
                        left_values=x.tolist(),
                        right_values=y.tolist(),
                        **stat(x - y, game),
                    )
                )
    holm(rows)
    return rows


def plan():
    pilot = primary(range(200, 204))
    for r in pilot:

        def width(n):
            per = 4 if r["game"] == "tictactoe" else 2
            return t.ppf(0.975, r["df"] * (n * per / 4 - 1) / (per - 1)) * r["se"] * np.sqrt(4 / n)

        r["planned_n"] = next((n for n in range(8, 17, 2) if width(n) <= r["target"]), 16)
        r["projected_half_width"] = float(width(r["planned_n"]))
    n = max(r["planned_n"] for r in pilot)
    dest = OUT / "confirmation.json"
    result = dict(
        blocks=list(range(220, 220 + n)),
        pilot_blocks=list(range(200, 204)),
        contrasts=pilot,
        primary_interpretation="Training-selected units track the original favorite more under count fitting; stopping and move changes under donor replacement may increase under terminal utility.",
    )
    if dest.exists():
        assert json.loads(dest.read_text())["blocks"] == result["blocks"]
    else:
        dest.write_text(json.dumps(result, indent=1) + "\n")
    print("planned independent originals per game", n)


if __name__ == "__main__":
    plan()
