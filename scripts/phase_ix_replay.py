"""Load saved sources and readers, reproduce their games, and audit all confirmation records."""

import argparse, hashlib, json
import numpy as np
import torch
from phase_ix_game import OUT, graph
from phase_ix_fit import folder, tensor
from phase_ix_matrix import inputs, model_rows


def load(path):
    with np.load(path) as z:
        return {k: tensor(z[k]) for k in z.files if k != "targets"}


def scores(x, weights):
    z = (x - weights["mean"]) / weights["sd"]
    if "weight" in weights:
        w = weights["weight"]
        return z @ w[:, :-1] + w[:, -1:], None
    hidden = (z @ weights["w0"] + weights["b0"]).relu()
    return (hidden @ weights["w1"] + weights["b1"]) * weights["ys"] + weights[
        "ym"
    ], hidden


def replay(evaluate=None):
    b, k, f = 100, 0, 0
    dst = folder(b, k, f)
    cache = dst / "matrix_confirm"
    chain = dst / "chain_weights"
    g, part, tr, te, names, groups, ev = inputs(b, k, f, panel=1000 + b)
    check = []

    def compare(name, score, expected):
        policy = score.masked_fill(~ev.legal, -torch.inf).argmax(2).cpu().numpy()
        assert np.all(g.legal[np.arange(len(g.cells))[~g.end], policy[:, ~g.end]])
        targets = np.arange(len(policy))
        played = (
            ev.cpu(policy, targets)
            if evaluate is None
            else evaluate(g, part, policy, targets)
        )
        diff = float(abs(expected - played).max())
        assert diff < 3e-6, (name, diff)
        check.append([name, diff])

    path = dst / "q64_640.npz"
    before = hashlib.sha256(path.read_bytes()).hexdigest()
    rec = np.load(dst / "recursive_confirm.npz")
    sources = rec["sources"].tolist()
    for name, acts in model_rows(b, k, f):
        x = acts[0]
        orig = np.load(cache / (name + ".npz"))
        for head in ("affine", "nonlinear"):
            weights = load(cache / "weights" / (name + "_" + head + ".npz"))
            z, _ = scores(x, weights)
            target = orig[head][0, 1] if head == "affine" else orig[head][0, 1, 0]
            compare(name + "/" + head, z, target)
        if name not in sources:
            continue
        for kind in ("trained", "permuted", "strong"):
            w = load(
                chain
                / (
                    name
                    + "_"
                    + kind
                    + ("_middle" if kind == "strong" else "")
                    + "_nonlinear.npz"
                )
            )
            _, middle = scores(x, w)
            for j, mid in enumerate(rec["mid_ids"]):
                final = load(chain / f"{name}_{kind}_{mid}_0_affine.npz")
                z, _ = scores(middle[j], final)
                if kind == "strong":
                    with np.load(dst / "strong_shuffle.npz") as sh:
                        target = sh["results"][sources.index(name), j, 0]
                else:
                    target = rec[kind][sources.index(name), j, 0]
                compare(f"{name}/{kind}/{mid}", z, target)
    assert hashlib.sha256(path.read_bytes()).hexdigest() == before
    return dict(
        example_players=len(check) * 28,
        comparisons=check,
        unchanged_source_sha256=before,
    )


def audit_all():
    ids = json.loads((OUT / "confirmation.json").read_text())["blocks"]
    count = 0
    splits = []
    paid = 0
    for b in ids:
        for k in (0, 1):
            for f in (0, 1):
                dst = folder(b, k, f)
                cache = dst / "matrix_confirm"
                part = np.load(dst / "split.npz")["partition"]
                ref = np.load(cache / "reference.npz")
                tr = ref["train"]
                te = ref["test"]
                assert (
                    not np.intersect1d(tr, te).size
                    and (part[tr] == 0).all()
                    and (part[te] == 2).all()
                )
                splits.append([len(tr), len(te)])
                for p in cache.glob("*.npz"):
                    if p.stem == "reference":
                        continue
                    with np.load(p) as z:
                        for name in ("affine", "nonlinear"):
                            a = z[name]
                            assert (
                                np.isfinite(a).all()
                                and np.isfinite(z[name + "_loss"]).all()
                            )
                            assert (abs(a[..., 0]) <= 1.000003).all()
                            assert (
                                (a[..., 1:] >= -1e-6) & (a[..., 1:] <= 1.000003)
                            ).all()
                            assert (a[..., 1:].sum(-1) <= 1.000003).all()
                            # Every learned policy lower-bounded by worst possible prize and upper-bounded by exact optimal.
                            assert (a[..., 0] - ref["reference"][:, :, 1] < 4e-6).all()
                g = graph(False)
                with np.load(dst / "interaction.npz") as log:
                    for role in ("online", "uniform"):
                        p = log[role + "_root"]
                        a = log[role + "_action"]
                        end = log[role + "_ending"]
                        assert g.legal[p, a].all()
                        child = g.child[p, a]
                        over = end >= 0
                        assert (child[over] == end[over]).all() and np.array_equal(
                            g.end[child], over
                        )
                        assert over[:, :, :, -1].all()
                        continued = ~over[:, :, :, :-1]
                        assert np.array_equal(
                            child[:, :, :, :-1][continued], p[:, :, :, 1:][continued]
                        )
                        paid += p.size
                rec = np.load(dst / "recursive_confirm.npz")
                assert set(rec["intermediate_train"]).issubset(tr) and set(
                    rec["final_train"]
                ).issubset(tr)
                for file in (
                    "source_manifest.json",
                    "recursive_confirm_hashes.json",
                    "strong_shuffle_hashes.json",
                ):
                    assert (dst / file).stat().st_size > 100
                count += 1
    return dict(
        independent_blocks=len(ids),
        completed_slots=count,
        paid_placements_checked=paid,
        fitting_boards_range=np.ptp(splits, axis=0).tolist(),
        minimum=np.min(splits, axis=0).tolist(),
        maximum=np.max(splits, axis=0).tolist(),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--examples", action="store_true")
    args = p.parse_args()
    result = replay()
    if not args.examples:
        result.update(audit_all())
        (OUT / "summary" / "replay.json").write_text(json.dumps(result, indent=1))
    print(
        result["example_players"],
        max(r[1] for r in result["comparisons"]),
        result.get("completed_slots"),
    )
