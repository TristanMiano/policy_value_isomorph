"""Check actual-source layer substitutions and isolate normalized versus unbounded action scores."""

from concurrent.futures import ProcessPoolExecutor
from collections import defaultdict
import gzip
import json
import numpy as np
import torch
from layer_depth_data import (
    OUT,
    METHODS,
    weights,
    network,
    source,
    board_data,
    load_weights,
    save_weights,
    candidate_boards,
)
from layer_depth_study import STEPS, embed, evaluate
from layer_depth_summary import load
from phase_viii_fit import stack
from phase_viii_analyze import numeric
from policy_value_isomorph.hidden_units import linear
from policy_value_isomorph.phase_v import seed
from phase_viii_statistics import stat, holm


def frequency_prediction(logits, legal, formulation):
    """Keep the legal scores' total fixed; probability additionally bounds each score."""
    if formulation == "probQ":
        return logits.masked_fill(~legal, -torch.inf).softmax(1)
    count = legal.sum(1, keepdim=True)
    shift = (1 - (logits * legal).sum(1, keepdim=True)) / count
    return (logits + shift) * legal


def probability_fit(d, widths, start, formulation):
    net = network(d.x.shape[1], widths, d.a, start)
    opt = torch.optim.Adam(net.parameters(), lr=0.002)
    x = torch.tensor(d.x[d.roots])
    legal = torch.tensor(d.legal[d.roots])
    y = torch.tensor(d.freq[d.roots], dtype=torch.float32)
    rng = np.random.default_rng(start)

    def loss(i):
        probs = frequency_prediction(net(x[i]), legal[i], formulation)
        return ((probs - y[i]).square().sum(1) / legal[i].sum(1)).mean()

    for _ in range(STEPS[-1]):
        i = rng.integers(len(d.roots), size=128)
        opt.zero_grad()
        value = loss(i)
        value.backward()
        opt.step()
    with torch.no_grad():
        end = float(loss(np.arange(len(x))))
    return weights(net), end


def translate(d, sender, receiver, name, train, held):
    """For V change one held successor score; for policy and Q change the whole held board."""
    a, b = [stack(d.x[train], p)[0] for p in (sender, receiver)]
    mask = d.legal[held]
    if name.endswith("V"):
        parent, action = np.where(mask & (d.part[d.child[held]] == 2))
        parent = held[parent]
        child = d.child[parent, action]
        # Preserve every competing move on the preceding board.
        scores = stack(candidate_boards(d.x[parent], d.g), receiver)[1][:, :, 0]
        menu = d.legal[parent]
        orig = np.where(menu, scores, -np.inf).argmax(1)
        cases = child
    else:
        cases = held
        menu = mask
        scores = stack(d.x[held], receiver)[1]
        orig = np.where(menu, scores, -np.inf).argmax(1)
    ta, tb = [stack(d.x[cases], p)[0] for p in (sender, receiver)]
    result = []
    for j in range(len(a)):
        h = linear(a[j], b[j], ta[j])
        pred = stack(h, receiver[j + 1 :])[1]
        if name.endswith("V"):
            changed = scores.copy()
            changed[np.arange(len(parent)), action] = pred[:, 0]
        else:
            changed = pred
        pick = np.where(menu, changed, -np.inf).argmax(1)
        mse = np.mean((h - tb[j]) ** 2) / max(
            1e-12, np.mean((tb[j] - b[j].mean(0)) ** 2)
        )
        result.append([float(np.mean(pick != orig)), float(mse)])
    return np.array(result), len(cases)


def run(job):
    g, b, family = job
    torch.set_num_threads(1)
    p = source(g, b, family)
    depth = len(p) - 1
    for k in (0, 1):
        d = board_data(g, b, k, family, p)
        dest = d.folder / f"audit_{k}.json.gz"
        if dest.exists() and "centeredQ/gap" in load(dest)["geometry"]:
            continue
        base = load(d.folder / f"result_{k}.json.gz")
        tr, held = [np.array(base[v]) for v in ("train_views", "views")]
        assert (d.part[tr] == 0).all() and (d.part[held] == 2).all()
        path = d.folder / f"fits_{k}.npz"
        ids = [name + str(f) for name in METHODS for f in (0, 1)]
        models = {name: load_weights(path, name, depth) for name in ids}
        models["source"] = p
        emb = {s: embed(stack(d.x[held], model)[0])[0] for s, model in models.items()}
        meta = {}
        trans = {}
        effective = {}
        total_cases = {}
        prob_models = {}
        for f in (0, 1):
            for formulation in ("centeredQ", "probQ"):
                fitted, loss = probability_fit(
                    d,
                    [w.shape[1] for w, _ in p[:-1]],
                    seed(g, b, 1696, k, f),
                    formulation,
                )
                ident = formulation + str(f)
                prob_models[ident] = fitted
                emb[ident] = embed(stack(d.x[held], fitted)[0])[0]
                meta[ident] = dict(loss=loss, **evaluate(d, ident, fitted, f))
        if b == 220:
            save_weights(d.folder / f"probability_{k}.npz", prob_models)
        rep = defaultdict(list)
        for f in (0, 1):
            policy = emb["policy" + str(f)]
            for method in (
                "frequencyQ",
                "probQ",
                "centeredQ",
                "terminalQ",
                "frequencyV",
                "terminalV",
            ):
                ident = method + str(f)
                other = method + str(1 - f)
                true = np.diag(emb["source"] @ emb[ident].T)
                if method in METHODS:
                    recorded = np.diag(
                        np.array(base["history"]["640"][method]["source"])
                    )
                    if f == 1:
                        np.testing.assert_allclose(
                            (true + rep[method + "/source"][0]) / 2, recorded, atol=1e-7
                        )
                rep[method + "/source"].append(true)
                rep[method + "/cross"].append(np.diag(policy @ emb[other].T))
                rep[method + "/same_start"].append(np.diag(policy @ emb[ident].T))
                rep[method + "/twin"].append(np.diag(emb[ident] @ emb[other].T))
            rep["policy/twin"].append(np.diag(policy @ emb["policy" + str(1 - f)].T))
        for name, model in models.items():
            hs = stack(d.x[held], model)[0]
            measures = []
            for h in hs:
                z = h.astype("d") - h.mean(0, dtype="d")
                eig = np.linalg.eigvalsh(z.T @ z).clip(0)
                measures.append(
                    [
                        eig.sum() ** 2 / max(1e-20, sum(eig**2)),
                        eig[-1] / max(1e-20, eig.sum()),
                    ]
                )
            effective[name] = measures
            if name == "source":
                continue
            role = name[:-1]
            twin = role + str(1 - int(name[-1]))
            for label, sender, recipient, mode in (
                ("original_to_fit", p, model, role),
                ("fit_to_original", model, p, "policy"),
                ("twin_to_fit", models[twin], model, role),
            ):
                val, n = translate(d, sender, recipient, mode, tr, held)
                trans[name + "/" + label] = val
                total_cases[name + "/" + label] = n
        geom = {k: np.mean(v, axis=0) for k, v in rep.items()}
        for method in ("probQ", "centeredQ", "frequencyQ"):
            geom[method + "/gap"] = (
                geom[method + "/twin"] + geom["policy/twin"]
            ) / 2 - geom[method + "/cross"]
        with gzip.open(dest, "wt") as fp:
            json.dump(
                dict(
                    geometry=geom,
                    substitute=trans,
                    effective=effective,
                    meta=meta,
                    cases=total_cases,
                ),
                fp,
                default=numeric,
                separators=(",", ":"),
                allow_nan=False,
            )
    return job


def report(ids):
    result = {}
    compare = []
    behavior = []
    for family, g in (
        ("deep", "tictactoe"),
        ("deep", "connect4"),
        ("native", "tictactoe"),
    ):
        vals = defaultdict(list)
        for b in ids:
            rows = [
                load(OUT / family / g / f"block_{b}" / f"audit_{k}.json.gz")
                for k in (0, 1)
            ]
            for k in rows[0]["geometry"]:
                vals[k].append(np.mean([r["geometry"][k] for r in rows], axis=0))
            for m in METHODS:
                for key in ("original_to_fit", "fit_to_original", "twin_to_fit"):
                    vals[m + "/" + key].append(
                        np.mean(
                            [
                                r["substitute"][m + str(f) + "/" + key]
                                for r in rows
                                for f in (0, 1)
                            ],
                            axis=0,
                        )
                    )
            for m in ("source", *METHODS):
                vals[m + "/effective"].append(
                    np.mean(
                        [
                            r["effective"][n]
                            for r in rows
                            for n in ([m] if m == "source" else [m + "0", m + "1"])
                        ],
                        axis=0,
                    )
                )
            direct = [
                load(OUT / family / g / f"block_{b}" / f"result_{k}.json.gz")[
                    "evaluated"
                ]
                for k in (0, 1)
            ]
            for role in ("frequencyQ", "probQ", "centeredQ"):
                records = direct if role == "frequencyQ" else [r["meta"] for r in rows]
                for m in ("loss", "agreement", "wdl", "self_draw"):
                    vals[role + "/" + m].append(
                        np.mean(
                            [r[role + str(f)][m] for r in records for f in (0, 1)],
                            axis=0,
                        )
                    )

        def stats(v):
            arr = np.array(v)
            if arr.ndim == 1:
                return stat(v, g)
            return [stats(x) for x in arr.swapaxes(0, 1)]

        result[family + "/" + g] = {k: stats(v) for k, v in vals.items()}
        for metric in ("agreement", "wdl"):
            delta = np.array(vals["probQ/" + metric]) - vals["frequencyQ/" + metric]
            if metric == "wdl":
                delta = delta[:, 0]
            behavior.append(
                dict(
                    family=family,
                    game=g,
                    metric="win" if metric == "wdl" else metric,
                    originals=delta.tolist(),
                    **stat(delta, g),
                )
            )
        for left, right in (
            ("frequencyQ", "probQ"),
            ("frequencyQ", "centeredQ"),
            ("centeredQ", "probQ"),
        ):
            for i, col in enumerate(
                (np.array(vals[left + "/gap"]) - vals[right + "/gap"]).T
            ):
                compare.append(
                    dict(
                        family=family,
                        game=g,
                        layer=i + 1,
                        left=left,
                        right=right,
                        **stat(col, g),
                    )
                )
    holm(compare)
    holm(behavior)
    with gzip.open(OUT / "audit.json.gz", "wt") as f:
        json.dump(
            dict(
                summary=result,
                output_rule_contrasts=compare,
                probability_minus_raw_behavior=behavior,
            ),
            f,
            separators=(",", ":"),
            allow_nan=False,
        )


if __name__ == "__main__":
    ids = json.loads((OUT / "plan.json").read_text())["blocks"]
    with ProcessPoolExecutor(5) as pool:
        for job in pool.map(
            run,
            [
                (g, b, family)
                for b in ids
                for family, g in (
                    ("deep", "tictactoe"),
                    ("deep", "connect4"),
                    ("native", "tictactoe"),
                )
            ],
        ):
            print(job, flush=True)
    report(ids)
