"""Retain readable legal boards, exact source audits and unweighted Connect Four pattern controls."""

from concurrent.futures import ProcessPoolExecutor
import json, gzip
import numpy as np
import torch
from scipy.sparse import csr_matrix

from phase_viii_data import data
from phase_viii_fit import OUT, key, stack, jobs
from phase_viii_analyze import load_params, numeric
from phase_viii_alignment import unique_nonterminal
from policy_value_isomorph.hidden_units import centered, corr, tail, choices
from policy_value_isomorph.phase_v import panel, spec


def explain_examples(d, p, cfg):
    q = cfg == "frequencyQ"
    x = d.fx if q else d.fx[:, :, : -d.actions]
    _, z = stack(x, p)
    z = z[:, :, 0]
    picks = np.where(d.legal, z, -np.inf).argmax(1)
    out = {}
    for pop, ids in (("fit", np.flatnonzero((d.tr if q else d.trV).any(1))), ("held", d.test)):
        for category, ok in (("same", picks == d.pick), ("different", picks != d.pick)):
            cases = ids[ok[ids]]
            if not len(cases):
                continue
            i = cases[np.argmax(d.count[cases].sum(1))]
            legal = np.flatnonzero(d.legal[i])
            n = int(d.count[i].sum())
            own = d.input[i, : d.cells].astype(bool)
            opposed = d.input[i, d.cells : 2 * d.cells].astype(bool)
            seat = int(d.input[i, -1])
            cells = np.where(own, "OX"[1 - seat], np.where(opposed, "XO"[1 - seat], "."))
            grid = cells.reshape(3, 3) if d.game == "tictactoe" else cells.reshape(7, 6).T[::-1]
            board = "/".join("".join(row) for row in grid)
            out[f"{pop}_{category}"] = dict(
                board=board,
                seat="XO"[seat],
                legal=legal,
                visits=n,
                counts=d.count[i, legal],
                scores=z[i, legal],
                predicted_counts=n * z[i, legal] if cfg == "frequencyQ" else None,
                original=int(d.pick[i]),
                chosen=int(picks[i]),
                same_guarantee=bool(d.guarantee[i, picks[i]] == d.guarantee[i, d.pick[i]])
                if d.game == "tictactoe"
                else None,
            )
    return out


def sparse_control(d):
    tr, te = [unique_nonterminal(d, e)[:300] for e in d.probes]
    edges = np.r_[tr, te]
    i, a = np.divmod(edges, d.actions)
    ch = d.child[i, a]
    codes = d.e.features([d.unique[k] for k in ch], True, 0).reshape(len(ch), -1)
    cols = codes + np.arange(codes.shape[1]) * 100000
    vals = codes >= 0
    r, c = np.where(vals)
    x = csr_matrix((np.ones(len(r)), (r, cols[r, c])), shape=(len(ch), int(cols.max() + 1)))
    gram = (x @ x.T).toarray()
    n = len(tr)
    K = gram[:n, :n]
    k = gram[n:, :n] - K.mean(0) - gram[n:, :n].mean(1, keepdims=True) + K.mean()
    coeff = np.linalg.solve(
        K - K.mean(0) - K.mean(1, keepdims=True) + K.mean() + np.eye(n) * 0.01 * n, k.T
    ).T
    ktest = gram[n:, n:]
    kd = ktest.diagonal()[:, None] + ktest.diagonal()[None, :] - 2 * ktest
    ix = np.triu_indices(len(te), 1)
    ds = np.sqrt(kd.clip(min=0))[ix]
    ktest = ktest - ktest.mean(0) - ktest.mean(1, keepdims=True) + ktest.mean()
    out = {}
    for f in (0, 1):
        with np.load(OUT / "fits" / d.game / f"{d.block}_{d.split}" / f"weights_{f}.npz") as file:
            for role in ("frequencyQ", "constantV", "pathV", "frequencyV"):
                x = d.fx if role == "frequencyQ" else d.fx[:, :, : -d.actions]
                for w in (2, 8):
                    name = key(role, w, 2, False)
                    p = load_params(file, name, 2)
                    hidden, _ = stack(x[i, a], p)
                    scores = stack(x[i[n:]], p)[1][..., 0]
                    metrics = []
                    for j, v in enumerate(hidden):
                        trh, teh = v[:n], v[n:]
                        pred = coeff @ centered(trh) + trh.mean(0)
                        kg = centered(teh) @ centered(teh).T
                        dist = np.sqrt(
                            (kg.diagonal()[:, None] + kg.diagonal()[None, :] - 2 * kg).clip(min=0)
                        )[ix]
                        estimate = tail(pred, p[j + 1 :])
                        flip, _ = choices(scores, d.legal[i[n:]], a[n:], estimate)
                        metrics.append(
                            dict(
                                cka=float(
                                    np.sum(ktest * kg)
                                    / max(np.linalg.norm(ktest) * np.linalg.norm(kg), 1e-12)
                                ),
                                distance=float(corr(dist[:, None], ds[:, None])[0, 0]),
                                relative_mse=float(
                                    np.mean((pred - teh) ** 2)
                                    / max(1e-10, np.mean((teh - trh.mean(0)) ** 2))
                                ),
                                flip=float(np.mean(flip)),
                            )
                        )
                    out[f"{f}_{name}"] = metrics
    return dict(training=n, held=len(te), rows=out)


def run(job):
    game, block, k, _ = job
    torch.set_num_threads(1)
    d = data(game, block, k)
    out = {}
    if game == "tictactoe":
        original = d.b.greedy(d.logits)
        out["wdl"] = d.ev.outcomes(original).mean(0)[:-1].T @ d.ev.weights
        out["cert"] = json.loads(
            (OUT / "sources" / game / f"block_{block}" / "source.json").read_text()
        )
    else:
        wdl = []
        for f in (0, 1):
            scores = np.array(panel(d.e, spec(0), d.pairs[f]))[:, 0]
            wdl.append((scores[:, None] == [1, 0, -1]).mean(0))
        out["wdl"] = np.mean(wdl, axis=0)
        out["sparse"] = sparse_control(d)
    if block == 220 and k == 0:
        with np.load(OUT / "fits" / game / f"{block}_{k}" / "weights_0.npz") as file:
            out["examples"] = {
                role: explain_examples(d, load_params(file, key(role, 8, 2, False), 2), role)
                for role in ("frequencyQ", "constantV")
            }
    dst = OUT / "examples" / game / f"{block}_{k}.json.gz"
    dst.parent.mkdir(exist_ok=True, parents=True)
    with gzip.open(dst, "wt") as f:
        json.dump(out, f, default=numeric, allow_nan=False)
    return job


if __name__ == "__main__":
    with ProcessPoolExecutor(4) as pool:
        for row in pool.map(run, jobs("confirm")):
            print(row, flush=True)
