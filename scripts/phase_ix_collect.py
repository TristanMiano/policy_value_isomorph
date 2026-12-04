"""Average dependent fits inside their independent block, preserving all original result files."""

import json
from pathlib import Path
from tempfile import NamedTemporaryFile
import numpy as np
from phase_ix_game import OUT, NAMES
from phase_ix_fit import folder

TEACHERS = [
    *NAMES,
    "cells",
    "menu",
    "untrained",
    "reconstruct",
    "shared",
    "shared_matched",
    "shared_equal",
]


def load_np(path):
    with np.load(path) as z:
        return {k: z[k] for k in z.files}


def block_record(b):
    rows = []
    chains = []
    rob = []
    inter = []
    references = []
    timing = []
    budget_rows = []
    source_loss = []
    for k in (0, 1):
        for f in (0, 1):
            d = folder(b, k, f)
            matrix = d / "matrix_confirm"
            ref = load_np(matrix / "reference.npz")
            budget_rows.append(ref["budgets"])
            source_loss.append(
                [
                    json.loads((d / (mode + "64.json")).read_text())["640"]
                    for mode in ("q", "choice", "joint")
                ]
            )
            values = []
            errors = []
            for name in TEACHERS:
                a = load_np(matrix / (name + ".npz"))
                # [teacher,layer,reader,budget,target,population,return/win/draw]
                pair = np.stack([a["affine"], a["nonlinear"].mean(2)], axis=1)
                err = np.stack([a["affine_loss"], a["nonlinear_loss"].mean(2)], axis=1)
                if len(pair) == 1:
                    pair = np.repeat(pair, 4, axis=0)
                    err = np.repeat(err, 4, axis=0)
                values.append(pair)
                errors.append(err)
            rows.append((values, errors))
            references.append(ref["reference"])
            z = load_np(d / "recursive_confirm.npz")
            chain_names = z["sources"].tolist()
            chains.append(
                {
                    key: z[key]
                    for key in (
                        "direct",
                        "trained",
                        "permuted",
                        "untrained",
                        "deep_final",
                    )
                }
            )
            with np.load(d / "robust_confirm.npz") as z:
                rob.append(
                    {
                        key: z[key]
                        for key in z.files
                        if key not in ("names", "groups") and not key.endswith("_moves")
                    }
                )
            with np.load(d / "interaction.npz") as trace:
                inter.append(
                    {name: trace[name][-1] for name in ("online", "exchange", "common")}
                )
            timing.append(json.loads((d / "timing.json").read_text()))
    result = dict(
        values=np.mean([v for v, e in rows], axis=0),
        errors=np.mean([e for v, e in rows], axis=0),
        reference=np.mean(references, axis=0),
        target_names=ref["names"],
        families=ref["groups"],
        teachers=TEACHERS,
        chain_names=chain_names,
        seconds=[sum(t.values()) for t in timing],
        budgets=np.mean(budget_rows, axis=0),
        objective_loss=np.mean(source_loss, axis=0),
    )
    for prefix, collection in (("chain_", chains), ("rob_", rob), ("coverage_", inter)):
        for key in set().union(*collection):
            result[prefix + key] = np.mean(
                [r[key] for r in collection if key in r], axis=0
            )
    return result


def collect(ids, dest):
    dest.mkdir(exist_ok=True, parents=True)
    for b in ids:
        file = dest / f"block_{b}.npz"
        if not file.exists():
            record = block_record(b)
            with NamedTemporaryFile(dir=dest, suffix=".npz", delete=False) as stream:
                temp = Path(stream.name)
                try:
                    np.savez_compressed(stream, **record)
                except BaseException:
                    stream.close()
                    temp.unlink(missing_ok=True)
                    raise
            temp.replace(file)


if __name__ == "__main__":
    plan = json.loads((OUT / "confirmation.json").read_text())
    collect(plan["blocks"], OUT / "blocks")
