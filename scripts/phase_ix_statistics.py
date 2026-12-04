"""Block-paired estimates. A repeat averages both board partitions and both source starts."""

import csv
import numpy as np
from scipy.stats import t, rankdata


def estimate(x):
    x = np.asarray(x, dtype=float)
    if x.ndim != 1 or not np.isfinite(x).all():
        raise ValueError("Expected a finite vector of independent block means")
    n = len(x)
    mu = float(x.mean())
    sd = float(x.std(ddof=1))
    se = sd / np.sqrt(n)
    half = float(t.ppf(0.975, n - 1)) * se
    p = float(2 * t.sf(abs(mu) / se, n - 1)) if se else (1.0 if not mu else 0.0)
    return dict(mean=mu, sd=sd, lo=mu - half, hi=mu + half, p=p, n=n)


def holm(rows):
    order = sorted(range(len(rows)), key=lambda i: rows[i]["p"])
    previous = 0.0
    for j, i in enumerate(order):
        previous = max(previous, min(1.0, rows[i]["p"] * (len(rows) - j)))
        rows[i]["p_holm"] = previous


def summary(x):
    row = estimate(x)
    return f"{row['mean']:.3f} ± {row['sd']:.3f}"


def interval(x):
    row = estimate(x)
    return f"{row['mean']:+.3f} [{row['lo']:+.3f}, {row['hi']:+.3f}]"


def family(x, ids, groups):
    ids = np.asarray(list(ids), dtype=int)
    gs = np.asarray(groups)[ids]
    return np.stack([x[..., ids[gs == g]].mean(-1) for g in dict.fromkeys(gs)], -1)


def export(path, rows):
    with path.open("w", newline="", encoding="utf-8") as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]), delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)


def ranks(x):
    return rankdata(-x, method="average", axis=-1)


def nested(x, draws=8000):
    """Resample blocks, then two paired targets within each of six families in each drawn block."""
    rng = np.random.default_rng(4186)
    result = []
    n = x.shape[0]
    x = x.reshape(n, 6, 2)
    for _ in range(draws // 200):
        blocks = rng.integers(n, size=(200, n, 1, 1))
        targets = rng.integers(2, size=(200, n, 6, 2))
        result.extend(
            x[blocks, np.arange(6)[None, None, :, None], targets].mean((1, 2, 3))
        )
    return np.quantile(result, [0.025, 0.975]).tolist()
