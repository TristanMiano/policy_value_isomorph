"""Archive the terminal tables, replay each recursive comparison and record weight identities."""

import argparse, hashlib, json, time
import numpy as np
import torch
from phase_ix_game import OUT, graph, rewards, digest, rng
from phase_ix_fit import folder, Bank, seed, tensor
from phase_ix_matrix import inputs
from phase_ix_readout import train_readers, pack
from phase_ix_recursive import run


def panel(block):
    dst = OUT / "panels"
    dst.mkdir(exist_ok=True)
    for fixed, label in ((False, "ordinary"), (True, "nine")):
        path = dst / f"{label}_{block}.npz"
        if path.exists():
            continue
        g = graph(fixed)
        names, groups, r = rewards(g, 1000 + block)
        a = r[:, g.end]
        pack(
            path,
            names=names,
            groups=groups,
            board_ids=g.ids[g.end],
            terminal=a,
            sha256=digest(a),
        )


def provenance(b, k, f):
    d = folder(b, k, f)
    run(b, k, f, "confirm", verify_weights=True)
    file = d / "source_manifest.json"
    if file.exists():
        return
    g, part, tr, te, names, groups, ev = inputs(b, k, f, panel=1000 + b)
    net = Bank(1, [10, 8, 8, 8, 8, 9], seed(b, k, f, 108))
    x = tensor(g.x)
    with torch.no_grad():
        h = net(x[None], hidden=True)[0][0]
    save = None
    if b == 100 and k == f == 0:
        save = d / "robust_weights" / "random8"
    small, _ = train_readers(
        h,
        ev,
        tr,
        te,
        np.arange(len(names)),
        b,
        k,
        f,
        budgets=(128,),
        nonlinear=False,
        save=save,
    )
    pack(d / "random8.npz", **small)
    weights = {}
    for loc in (d, folder(b, k, f, True)):
        for path in sorted(loc.glob("*_*.npz")):
            with np.load(path) as z:
                if "w0" not in z:
                    continue
                sha = hashlib.sha256()
                for key in sorted(z.files):
                    sha.update(z[key].tobytes())
            weights[str(path.relative_to(OUT))] = sha.hexdigest()
    ids = rng(b, k, 218).permutation(tr)[:128]
    # Fraction of labels whose board actually moves under the legal-menu permutation.
    pop = np.packbits(g.legal[ids], axis=1)
    keys = pop[:, 0].astype(int) * 256 + pop[:, 1]
    order = np.arange(len(ids))
    random = rng(b, k, f, 205, len(ids))
    for key in np.unique(keys):
        sel = np.flatnonzero(keys == key)
        order[sel] = random.permutation(sel)
    file.write_text(
        json.dumps(
            dict(
                block=b,
                partition=k,
                source_start=f,
                frozen_weights=weights,
                intermediate_labels_moved=int((order != np.arange(len(ids))).sum()),
                intermediate_labels=128,
                reader_hashes="recursive_confirm_hashes.json",
            ),
            indent=1,
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--wait", action="store_true")
    args = p.parse_args()
    plan = json.loads((OUT / "confirmation.json").read_text())
    torch.set_num_threads(1)
    for b in plan["blocks"]:
        panel(b)
        for k in (0, 1):
            for f in (0, 1):
                d = folder(b, k, f)
                while args.wait and not (d / "timing.json").exists():
                    time.sleep(5)
                provenance(b, k, f)
        print("archived and replayed", b, flush=True)
