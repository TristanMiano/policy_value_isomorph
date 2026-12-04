"""Choose an independent confirmation sample size from five pilot groups."""

import json
import math

import numpy as np

from ix_extension_data import GAMES, OUT
from ix_extension_records import read_record, shard


def primary(results) -> np.ndarray:
    """Four reserved jobs, 96 held starts, equal middle jobs, 128 final labels."""
    direct = results["direct"][:, 40:44, :96, 0].mean((1, 2), dtype=float)
    chain = results["chain"][:, 1, :, 8:12, :96, 0].mean((1, 2, 3), dtype=float)
    return np.array(
        [
            direct[0] - direct[1],
            direct[0] - direct[16],
            (chain[0] - chain[-1]) - (direct[0] - direct[32]),
        ]
    )


def allocate() -> None:
    from scipy.stats import t

    pilot = {}
    for game in GAMES:
        values = []
        for group in range(1, 6):
            path = OUT / game / f"b{group:03d}" / "sampled"
            if (path / "group.npz").exists() or shard(game, group).exists():
                with read_record(path / "group.npz") as records:
                    values.append(records["primary"])
            else:
                with np.load(path / "results.npz") as results:
                    values.append(primary(results))
        pilot[game] = np.array(values)
    # Select for the worst of nine primary contrasts, with headroom for a five-group pilot.
    sd = max(v.std(0, ddof=1).max() for v in pilot.values()) * 1.25

    def half(n):
        return float(t.ppf(0.975, n - 1) * sd / math.sqrt(n))

    n = 48
    while half(n) > 0.008:
        n += 8
    record = dict(
        n=n,
        first=100,
        last=99 + n,
        minimum=48,
        target_halfwidth=0.008,
        primary=["win minus lose", "win minus fork", "change in win minus cells"],
        expanded_pilot_sd=sd,
        margin_multiplier=1.25,
        projected_halfwidth={m: half(m) for m in sorted(set([24, 32, 48, 64, n]))},
        pilots={k: v.tolist() for k, v in pilot.items()},
    )
    path = OUT / "allocation.json"
    if path.exists():
        saved = json.loads(path.read_text())
        for key in (
            "n",
            "first",
            "last",
            "minimum",
            "primary",
            "target_halfwidth",
            "margin_multiplier",
        ):
            if saved[key] != record[key]:
                raise ValueError(f"Existing allocation differs in {key}")
        for game in GAMES:
            np.testing.assert_allclose(
                pilot[game], saved["pilots"][game], rtol=0, atol=1e-14
            )
        np.testing.assert_allclose(sd, saved["expanded_pilot_sd"], rtol=1e-12)
        for count, value in record["projected_halfwidth"].items():
            np.testing.assert_allclose(
                value, saved["projected_halfwidth"][str(count)], rtol=1e-9
            )
    else:
        path.write_text(json.dumps(record, indent=2) + "\n")
    print(n, record["projected_halfwidth"])


if __name__ == "__main__":
    allocate()
