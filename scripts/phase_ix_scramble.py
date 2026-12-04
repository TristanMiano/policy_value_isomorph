"""Sensitivity to a stronger label shuffle that preserves each move's legal payoff distribution."""

import argparse, copy, json, time
import numpy as np
import torch
from phase_ix_fit import folder
from phase_ix_game import OUT, rng
from phase_ix_matrix import inputs, model_rows
from phase_ix_readout import train_readers, pack


def shuffled_values(q, legal, ids, random):
    """Permute training payoffs separately within the legal population of each action."""
    table = q.copy()
    moved = total = 0
    for move in range(legal.shape[1]):
        rows = ids[legal[ids, move]]
        shuffled = random.permutation(rows)
        table[:, rows, move] = q[:, shuffled, move]
        moved += int((shuffled != rows).sum())
        total += len(rows)
    return table, moved, total


def run(b, k, f):
    dst = folder(b, k, f)
    file = dst / "strong_shuffle.npz"
    if file.exists():
        return
    g, part, tr, te, names, groups, ev = inputs(b, k, f, panel=1000 + b)
    with np.load(dst / "recursive_confirm.npz") as z:
        mids = z["mid_ids"]
        inter = z["intermediate_train"]
        sources = z["sources"].tolist()
    shuffled = copy.copy(ev)
    shuffled.q, moved, total = shuffled_values(ev.q, g.legal, inter, rng(b, k, f, 753))
    hashes = {}
    stage = {}
    for name, acts in model_rows(b, k, f):
        if name not in sources:
            continue

        def save(tag):
            if b != 100 or k or f:
                return None
            return dst / "chain_weights" / (name + "_strong_" + tag)

        opts = dict(block=b, k=k, f=f, budgets=(128,))
        _, hidden = train_readers(
            acts[0],
            shuffled,
            inter,
            te,
            mids,
            **opts,
            affine=False,
            keep_hidden=True,
            save=save("middle"),
            hashes=hashes.setdefault(name + "/middle", {}),
        )
        targets = np.arange(len(names))
        records = []
        for i, mid in enumerate(mids):
            heads = []
            for start in (0, 1):
                tag = f"{mid}_{start}"
                scores, _ = train_readers(
                    hidden[(128, start)][i],
                    ev,
                    tr,
                    te,
                    targets,
                    **opts,
                    nonlinear=False,
                    save=save(tag),
                    hashes=hashes.setdefault(name + "/" + tag, {}),
                )
                heads.append(scores["affine"][0])
            records.append(heads)
        stage[name] = records
    pack(
        file,
        sources=sources,
        moved=moved,
        total=total,
        results=np.array([stage[n] for n in sources]),
    )
    (dst / "strong_shuffle_hashes.json").write_text(
        json.dumps(hashes, separators=(",", ":"))
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--wait", action="store_true")
    a = p.parse_args()
    plan = json.loads((OUT / "confirmation.json").read_text())
    torch.set_num_threads(1)
    for b in plan["blocks"]:
        for k in (0, 1):
            for f in (0, 1):
                while a.wait and not (folder(b, k, f) / "timing.json").exists():
                    time.sleep(4)
                run(b, k, f)
        print("action-label shuffle", b, flush=True)
