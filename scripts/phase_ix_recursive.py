"""Measure direct utility and third-generation transfer with matched intermediate controls."""

import argparse, json
import numpy as np
import torch
from phase_ix_game import OUT, NAMES, rng
from phase_ix_fit import Bank, folder, seed
from phase_ix_matrix import inputs, model_rows
from phase_ix_readout import train_readers, pack, fingerprints


def run(block, k, f, stage, verify_weights=False):
    dst = folder(block, k, f)
    file = dst / f"recursive_{stage}.npz"
    ledger = dst / f"recursive_{stage}_hashes.json"
    if file.exists() and (not verify_weights or ledger.exists()):
        return
    hashes = {}
    design = json.loads(
        (
            OUT / ("development.json" if stage == "pilot" else "confirmation.json")
        ).read_text()
    )
    panel = (100 if stage == "pilot" else 1000) + block
    g, part, tr, te, names, groups, ev = inputs(
        block, k, f, panel=panel, extra=stage == "pilot"
    )
    wanted = [
        NAMES[i]
        for i in dict.fromkeys([*design["representatives"], design["selected"]])
    ]
    wanted += ["cells", "shared_matched"]
    mids = design["intermediates"]
    inter = rng(block, k, 218).permutation(tr)
    targets = np.arange(len(names))
    sources = []
    records = []
    for n, acts in model_rows(block, k, f):
        if n not in wanted:
            continue
        x = acts[min(design["layer"], len(acts) - 1)].detach()

        def save(tag):
            if verify_weights or block not in (1, 100) or k or f:
                return None
            d = dst / "chain_weights"
            d.mkdir(exist_ok=True)
            return d / (n + "_" + tag)

        def reader(
            x,
            train,
            ts,
            nonlinear=False,
            affine=True,
            keep=False,
            shuffle=False,
            tag="reader",
        ):
            return train_readers(
                x,
                ev,
                train,
                te,
                ts,
                block,
                k,
                f,
                budgets=(128,),
                starts=(0, 1),
                hashes=hashes.setdefault(n + "/" + tag, {}) if verify_weights else None,
                affine=affine,
                nonlinear=nonlinear,
                keep_hidden=keep,
                shuffle_labels=shuffle,
                save=save(tag),
            )

        direct, _ = reader(x, tr, targets, nonlinear=True, tag="direct")
        record = {"direct": direct["affine"][0], "deep_final": direct["nonlinear"][0]}
        for key, shuffle in (("trained", False), ("permuted", True)):
            _, acts2 = reader(
                x,
                inter,
                mids,
                nonlinear=True,
                affine=False,
                keep=True,
                shuffle=shuffle,
                tag=key,
            )
            descendant = []
            for j, mid in enumerate(mids):
                runs = []
                for h in (0, 1):
                    z, _ = reader(
                        acts2[(128, h)][j], tr, targets, tag=f"{key}_{mid}_{h}"
                    )
                    runs.append(z["affine"][0])
                descendant.append(runs)
            record[key] = np.array(descendant)
        rows = []
        for h in (0, 1):
            net = Bank(1, [x.shape[1], 32, 9], seed(block, k, f, 198, h))
            with torch.no_grad():
                norm = (x - x[inter[:128]].mean(0)) / x[inter[:128]].std(
                    0, unbiased=False
                ).clamp_min(0.01)
                v = net(norm[None], hidden=True)[0][0]
                if verify_weights:
                    hashes[n + f"/random_hidden_{h}"] = fingerprints(
                        [net.w[0], net.b[0]],
                        [
                            x[inter[:128]].mean(0),
                            x[inter[:128]].std(0, unbiased=False).clamp_min(0.01),
                        ],
                    )
            z, _ = reader(v, tr, targets, tag=f"untrained_{h}")
            rows.append(z["affine"][0])
        record["untrained"] = np.array(rows)
        records.append(record)
        sources.append(n)
    assert set(sources) == set(wanted)
    arrays = {key: np.array([r[key] for r in records]) for key in records[0]}
    if verify_weights and file.exists():
        with np.load(file) as saved:
            for key, arr in arrays.items():
                np.testing.assert_allclose(saved[key], arr, rtol=0, atol=2e-6)
        ledger.write_text(json.dumps(hashes, separators=(",", ":")))
    else:
        pack(
            file,
            sources=sources,
            names=names,
            groups=groups,
            reference=ev.reference,
            mid_ids=mids,
            intermediate_train=inter[:128],
            final_train=tr[:128],
            **arrays,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage")
    p.add_argument("first", type=int)
    p.add_argument("count", type=int)
    a = p.parse_args()
    for b in range(a.first, a.first + a.count):
        for k in (0, 1):
            for f in (0, 1):
                run(b, k, f, a.stage)
        print("third generation", b, flush=True)
