"""Exploratory two-unit fit repair: increase the final hidden starting bias by one half."""

import json
import gzip
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import torch

from phase_viii_data import data, concepts
from phase_viii_fit import OUT, fit, jobs
from phase_viii_analyze import intervention_panel, measure, numeric
from policy_value_isomorph.phase_v import seed


def run(job):
    game, b, k, _ = job
    torch.set_num_threads(1)
    dest = OUT / "narrow" / game / f"{b}_{k}.json.gz"
    if dest.exists():
        return job
    dest.parent.mkdir(exist_ok=True, parents=True)
    d = data(game, b, k)
    tr, te = d.probes
    names, y = concepts(d, tr)
    _, z = concepts(d, te)
    ids, a, flat, donor = intervention_panel(d)
    _, ic = concepts(d, flat)
    cache = names, y, z, ids, a, flat, donor, ic
    rows = {}
    weights = {}
    for f in (0, 1):
        d.fit = f
        for role in ("frequencyQ", "constantV", "pathV"):
            cfg = (role, 2, 2, False)
            p, meta = fit(d, *cfg, seed(game, b, 815, k, f), initial_offset=0.5)
            row = measure(d, cfg, p, cache, f)
            name = f"{f}_{role}"
            rows[name] = dict(
                fit=meta,
                main=row["main"],
                final=row["layers"][-1],
                readout=row["readout"],
                paths=row["paths"],
            )
            for j, (w, bias) in enumerate(p):
                weights[f"{name}_w{j}"] = w
                weights[f"{name}_b{j}"] = bias
    np.savez_compressed(dest.with_suffix(".npz"), **weights)
    tmp = dest.with_suffix(".tmp")
    with gzip.open(tmp, "wt") as fp:
        json.dump(rows, fp, default=numeric, allow_nan=False, separators=(",", ":"))
    tmp.replace(dest)
    return job


if __name__ == "__main__":
    with ProcessPoolExecutor(6) as pool:
        for job in pool.map(run, jobs("confirm")):
            print(job, flush=True)
