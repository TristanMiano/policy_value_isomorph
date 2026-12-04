"""Independently replay the archived narrow policies, shared boards and policy margin edits."""

from concurrent.futures import ProcessPoolExecutor
import gzip
import json
import numpy as np
import torch

from checkpoint_i_policies import DEST, board_groups, shared_boards
from phase_viii_data import data
from phase_viii_fit import jobs, stack
from run_inverse_value import cc_inputs


def verify(job):
    g, b, k, _ = job
    torch.set_num_threads(1)
    d = data(g, b, k)
    with gzip.open(DEST / g / f"{b}_{k}.json.gz", "rt") as f:
        saved = json.load(f)
    panels = [
        shared_boards(d, np.array(saved[name + "_edges"])) for name in ("train", "held")
    ]
    train, held = panels
    groups = [set(board_groups(d, p["child"])) for p in panels]
    assert groups[0].isdisjoint(groups[1])
    for p in panels:
        c = p["child"]
        expected = (
            d.input[c] if g == "tictactoe" else cc_inputs([d.unique[i] for i in c])
        )
        np.testing.assert_array_equal(p["x"], expected)
        if g == "tictactoe":
            after = d.b.child[c]
            decided = d.b.ends[after]
            move_side = d.b.side[c, None]
            won = d.b.terminal[after] == move_side
            np.testing.assert_array_equal(p["win"], decided & won & p["legal"])
        else:
            codes = d.e.features([d.unique[i] for i in c], True, 0)[:, :, 9]
            np.testing.assert_array_equal(p["win"], p["legal"] & ((codes & 2) != 0))
            np.testing.assert_array_equal(p["block"], p["legal"] & ((codes & 1) != 0))
        sums = p["y"][:, [0, 1, 4]].sum(1)
        np.testing.assert_allclose(sums, 1)
    tr = held["child"]
    native = d.childlogits[tr]
    assert np.array_equal(
        np.where(held["legal"], native, -np.inf).argmax(1), held["choice"]
    )
    for f in (0, 1):
        with np.load(DEST / g / f"{b}_{k}_{f}.npz") as weights:
            for w in (2, 8):
                p = [(weights[f"w{w}_{j}"], weights[f"b{w}_{j}"]) for j in range(3)]
                h, z = stack(held["x"], p)
                chosen = np.where(held["legal"], z, -np.inf).argmax(1)
                result = saved["rows"][f"policy{w}_{f}"]["effect"]
                np.testing.assert_allclose(
                    (chosen == held["choice"]).mean(), result["copy_rate"]
                )
                e = result["example"]
                u = result["anchor"]
                i = e["row"]
                delta = h[-1][e["donor_row"], u] - h[-1][i, u]
                scores = z[i] + delta * p[-1][0][u]
                np.testing.assert_allclose(
                    scores[e["a"]] - scores[e["c"]], e["new_margin"], atol=2e-5
                )
    for row in saved["rows"].values():
        if "effect" not in row:
            continue
        e = row["effect"]["example"]
        np.testing.assert_allclose(
            e["bias_difference"] + np.dot(e["weights_difference"], e["h"]),
            e["margin"],
            rtol=1e-5,
            atol=2e-5,
        )
    return 4


if __name__ == "__main__":
    with ProcessPoolExecutor(4) as pool:
        counts = list(pool.map(verify, jobs("pilot") + jobs("confirm")))
    print(
        f"Replayed {sum(counts)} narrow policy fits across {len(counts)} original/partition panels."
    )
