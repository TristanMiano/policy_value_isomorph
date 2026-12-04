"""Audit the actual saved detour networks and the tic-tac-toe payoff-supplied planning winner."""

from concurrent.futures import ProcessPoolExecutor
import gzip
import json

import numpy as np
import torch

from phase_viii_analyze import numeric, measure, intervention_panel
from phase_viii_data import data, concepts
from phase_viii_fit import OUT
from run_inverse_value import SMALL, LARGE, REFERENCE, BASES
from policy_value_isomorph.phase_iv_fit import masks, selected
from policy_value_isomorph.phase_iv_game import seed
from policy_value_isomorph.win_selection import FinitePlanner, standard_vnm
from policy_value_isomorph.visit_selection import FiniteVisitPlanner, standard_visit_vnm


def evaluate(d, z):
    scores = d.b.dense(np.clip(z, 0, 1))
    decoders = [
        d.b.greedy(scores),
        FiniteVisitPlanner(d.b, scores).law(standard_visit_vnm("V")),
        FinitePlanner(d.b, scores).law(standard_vnm("V")),
    ]
    out = []
    for law in decoders:
        wdl = d.ev.outcomes(law).mean(0)[:-1].T @ d.ev.weights
        out.append(
            dict(
                agreement=float((law.argmax(1)[d.test] == d.pick[d.test]).mean()),
                wdl=wdl,
                moves=law.argmax(1)[d.test],
            )
        )
    return out


def historical(d, f, cache):
    b = d.b
    tr, va, _ = masks(d.part, "V")
    allx = np.column_stack(([s.board for s in b.states], b.side))
    x = allx[b.after]
    y = d.freq[b.legal]
    z, setting = selected(x, y, tr, va, seed(d.block, 51, d.split, f))
    avg = x[tr].mean(0)
    scale = x[tr].std(0)
    scale[scale < 1e-9] = 1
    rng = np.random.default_rng(seed(d.block, 51, d.split, f))
    mat = rng.normal(0, 1 / np.sqrt(x.shape[1]), (x.shape[1], 192)) / scale[:, None]
    bias = rng.normal(0, 0.5, 192) - avg @ mat
    features = np.maximum(x @ mat + bias, 0)
    flat = np.arange(b.legal.size).reshape(b.legal.shape)[b.legal]
    eidx = np.full(b.legal.size, -1)
    eidx[flat] = np.arange(len(flat))
    etr, ete = [eidx[e] for e in d.probes]
    names, labels, testlabels, *_ = cache
    from policy_value_isomorph.hidden_units import characterize

    rows = {}
    for width in (2, 8, setting["width"]):
        if width in rows:
            continue
        h = features[:, :width]
        center = h[tr].mean(0)
        yh = y[tr].mean()
        design = h[tr] - center
        rhs = design.T @ (y[tr] - yh)
        best = float("inf")
        for reg in (0.01, 1.0, 100.0):
            w = np.linalg.solve(design.T @ design + reg * np.eye(width), rhs)
            c = yh - center @ w
            score = h @ w + c
            loss = np.mean((score[va] - y[va]) ** 2)
            if loss < best:
                best = loss
                pars = (w, c, score, reg)
        w, c, score, reg = pars
        if width == setting["width"]:
            np.testing.assert_allclose(score, z, atol=1e-7)
        actual = evaluate(d, score)
        impact = np.abs(w) * h[tr].std(0)
        anchor = int(impact.argmax())
        shift = (h[:, anchor] - center[anchor]) * w[anchor]
        other = (anchor + 1) % width
        shifted = (h[:, other] - center[other]) * w[other]
        if np.std(shifted[tr]):
            shifted *= np.std(shift[tr]) / np.std(shifted[tr])
        remove = evaluate(d, score - shift)
        control = evaluate(d, score - shifted)
        for a, r, ctrl in zip(actual, remove, control):
            a["anchor_flip"] = float(np.mean(r["moves"] != a["moves"]))
            a["control_flip"] = float(np.mean(ctrl["moves"] != a["moves"]))
            a.pop("moves")
        unit = characterize(h[etr], h[ete], labels, testlabels, names)[0]
        rows[width] = dict(
            actual=width == setting["width"],
            bias=c,
            weights=w,
            anchor=anchor,
            training_mse=float(np.mean((score[tr] - y[tr]) ** 2)),
            penalty=reg,
            interpretation=unit,
            decoders=actual,
            anchor_input_weights=mat[:, anchor],
            anchor_input_bias=bias[anchor],
        )
    return rows


def job(block):
    torch.set_num_threads(1)
    dest = OUT / "historical" / f"{block}.json.gz"
    if dest.exists():
        return block
    dest.parent.mkdir(parents=True, exist_ok=True)
    rows = {}
    for k in (0,) if block == 8 else (0, 1):
        for game in ("tictactoe", "connect4") if block == 8 else ("tictactoe",):
            folder = (
                (SMALL if game == "tictactoe" else LARGE / game) / f"block_{block:02}"
                if block == 8
                else None
            )
            d = data(game, block, k, folder)
            tr, te = d.probes
            names, y = concepts(d, tr)
            _, z = concepts(d, te)
            ids, a, flat, donor = intervention_panel(d)
            _, ic = concepts(d, flat)
            cache = names, y, z, ids, a, flat, donor, ic
            if game == "tictactoe":
                for f in (0,) if block == 8 else (0, 1):
                    rows[f"planner_{k}_{f}"] = historical(d, f, cache)
                    if block == 8:
                        with gzip.open(REFERENCE / "confirmation" / game / "block_08.json.gz") as fp:
                            archive = json.load(fp)
                        actual = next(r for r in rows["planner_0_0"].values() if r["actual"])
                        for r, m in zip(actual["decoders"], ("direct_V", "vnm_V", "supplied_V")):
                            ref = next(
                                v
                                for v in archive["rows"]
                                if v["split"] == v["fit"] == 0 and BASES.get(v["method"]) == m
                            )
                            np.testing.assert_allclose(r["agreement"], ref["agreement"], atol=1e-9)
            if block == 8:
                for role, method in (
                    ("constantV", "line_constant"),
                    ("frequencyQ", "line_frequency"),
                    ("pathV", "line_V"),
                ):
                    with np.load(
                        OUT.parent / "inverse_value" / "models" / game / (method + ".npz")
                    ) as archive:
                        p = [
                            (archive[f"readout.{i}.weight"].T, archive[f"readout.{i}.bias"])
                            for i in (0, 2, 4)
                        ]
                    rows[f"{game}_{role}"] = measure(d, (role, 64, 2, False), p, cache, 0)
    with gzip.open(dest, "wt") as fp:
        json.dump(dict(rows=rows), fp, default=numeric, allow_nan=False, separators=(",", ":"))
    return block


if __name__ == "__main__":
    ids = json.loads((OUT / "confirmation.json").read_text())["blocks"]
    with ProcessPoolExecutor(3) as pool:
        for result in pool.map(job, [8] + ids):
            print(result, flush=True)
