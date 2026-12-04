"""Replay confirmation and retain per-original elapsed costs. Run with BLAS limited to one thread."""

import json
import platform
from time import perf_counter

import numpy as np
import scipy
from run_phase_vii import OUT, STUDIES, save


def verify(left, right):
    if isinstance(left, dict):
        assert left.keys() == right.keys()
        for key, value in left.items():
            verify(value, right[key])
    elif isinstance(left, list):
        assert len(left) == len(right)
        for a, b in zip(left, right, strict=True):
            verify(a, b)
    elif isinstance(left, float):
        np.testing.assert_allclose(left, right, rtol=1e-8, atol=1e-10)
    else:
        assert left == right


if __name__ == "__main__":
    costs = {}
    for study, (run, *_) in STUDIES.items():
        folder = OUT / study
        blocks = json.loads((folder / "repeats.json").read_text())
        plan = json.loads((folder / "design.json").read_text())
        assert [b["seed"] for b in blocks] == plan["confirmation_seeds"]
        times = []
        for archived in blocks:
            start = perf_counter()
            rebuilt = run(archived["seed"])
            times.append(perf_counter() - start)
            verify(archived, rebuilt)
        costs[study] = dict(
            seeds=plan["confirmation_seeds"],
            seconds=times,
            mean=float(np.mean(times)),
            sd=float(np.std(times, ddof=1)),
        )
        print(study, len(times), "blocks reproduced", flush=True)
    save(
        OUT / "costs.json",
        dict(
            python=platform.python_version(),
            numpy=np.__version__,
            scipy=scipy.__version__,
            platform=platform.system(),
            studies=costs,
        ),
    )
