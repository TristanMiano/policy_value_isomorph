"""Replay saved decision metrics, group exclusions and the independent count-error reference."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import gzip
import json
import numpy as np
import torch

from phase_viii_fit import OUT, configs, key, jobs, stack
from phase_viii_analyze import load_params
from phase_viii_data import data


def verify(job):
    game, b, k, stage, refresh = job
    torch.set_num_threads(1)
    d = data(game, b, k)
    prefix = OUT / "fits" / game / f"{b}_{k}"
    file = prefix / "meta.json"
    meta = json.loads(file.read_text())
    secondary = OUT / "narrow" / game / f"{b}_{k}.json.gz"
    if secondary.exists():
        with gzip.open(secondary) as f:
            narrow = json.load(f)
    else:
        narrow = {}
    children = [d.child.reshape(-1)[s] for s in d.probes]
    if d.game == "tictactoe":
        groups = [set(d.b.orbit[ids]) for ids in children]
        np.testing.assert_allclose(d.outcomes[:, :3].sum(1), 1)
    else:
        groups = [{d.e.canonical(d.unique[i]) for i in ids} for ids in children]
    assert groups[0].isdisjoint(groups[1])
    np.testing.assert_allclose(d.outcomes[:, 3:].sum(1), 1)
    np.testing.assert_array_equal(d.pick[d.tr.any(1)], d.count[d.tr.any(1)].argmax(1))
    ids = d.test
    mask = d.legal[ids]
    target = d.pick[ids, None] == np.arange(d.actions)
    for f in (0, 1):

        def check(p, role, row):
            q = role == "frequencyQ"
            x = d.fx[ids] if q else d.fx[ids, :, : -d.actions]
            hs, z = stack(x, p)
            z = z[..., 0]
            picks = np.where(mask, z, -np.inf).argmax(1)
            np.testing.assert_allclose((picks == d.pick[ids]).mean(), row["agreement"])
            truth = (
                target
                if role.startswith("frequency")
                else (d.constant if role == "constantV" else d.path)[ids]
            )
            err = float(np.mean(((z - truth) ** 2 * mask).sum(1) / mask.sum(1)))
            if refresh:
                row["held_mse"] = err
            else:
                np.testing.assert_allclose(err, row["held_mse"], atol=1e-8)

        with np.load(prefix / f"weights_{f}.npz") as weights:
            for cfg in configs(stage):
                name = key(*cfg)
                check(load_params(weights, name, cfg[2]), cfg[0], meta[f"{f}_{name}"])
        if narrow:
            with np.load(secondary.with_suffix(".npz")) as weights:
                for role in ("frequencyQ", "constantV", "pathV"):
                    name = f"{f}_{role}"
                    check(load_params(weights, name, 2), role, narrow[name]["fit"])
    if refresh:
        file.write_text(json.dumps(meta))
        if narrow:
            with gzip.open(secondary, "wt") as fp:
                json.dump(narrow, fp, separators=(",", ":"), allow_nan=False)
    return job[:3]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refresh-count-errors", action="store_true")
    args = parser.parse_args()
    with ProcessPoolExecutor(5) as pool:
        done = list(
            pool.map(verify, [(*j, args.refresh_count_errors) for j in jobs("pilot") + jobs("confirm")])
        )
    print(
        "Verified",
        len(done),
        "independent source/partition collections and every saved main and bias-repair fit.",
    )
