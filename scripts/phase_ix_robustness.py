"""Frozen-board probes, architecture and policy-training comparisons, and changed stopping rules."""

import json
import numpy as np
import torch
from phase_ix_game import OUT, NAMES, rng
from phase_ix_fit import folder, train_slot, restore, tensor
from phase_ix_evaluate import Evaluator
from phase_ix_readout import train_readers, pack
from phase_ix_matrix import inputs
from phase_ix_interact import interactive


def alignment(x, y):
    x = x - x.mean(1, keepdim=True)
    y = y - y.mean(1, keepdim=True)
    return (
        (
            (x.transpose(1, 2) @ y).square().sum((1, 2))
            / (
                (x.transpose(1, 2) @ x).norm(dim=(1, 2))
                * (y.transpose(1, 2) @ y).norm(dim=(1, 2))
            ).clamp_min(1e-12)
        )
        .cpu()
        .numpy()
    )


def quantize(h, train):
    lo = h[train].amin(0)
    hi = h[train].amax(0)
    scale = (hi - lo).clamp_min(1e-8) / 15
    return ((h - lo) / scale).round().clamp(0, 15) * scale + lo


def all_conditions(block, k, f, stage):
    dst = folder(block, k, f)
    dest = dst / f"robust_{stage}.npz"
    if dest.exists():
        return
    pilot = stage == "pilot"
    plan = json.loads(
        (OUT / ("development.json" if pilot else "confirmation.json")).read_text()
    )
    layer = plan["layer"]
    panel = (100 if pilot else 1000) + block
    g, part, tr, te, names, groups, ev = inputs(block, k, f, panel=panel, extra=pilot)
    targets = np.arange(len(names))
    x = tensor(g.x)
    interactive(g, ev.r[:16], part, block, k, f, dst)
    modes = (
        ["q64_640", "online64_384", "common64_384", "exchange64_384"]
        if pilot
        else [
            "q64_64",
            "q64_256",
            "q64_640",
            "q64_1280",
            "choice64_640",
            "joint64_640",
            "q8_640",
            "online64_384",
            "common64_384",
            "exchange64_384",
        ]
    )
    if not pilot:
        train_slot(block, k, f, extra=True)
    payload = {}
    q = ev.q[:16]
    m = g.legal
    mask = m[None]
    d = m.sum(1).clip(1)

    def transfer(name, features, evaluator=ev, training=tr, test=te):
        allrows = []
        for i, h in enumerate(features):
            save = None
            if block == 100 and k == f == 0 and i in (0, plan["selected"]):
                samples = dst / "robust_weights"
                samples.mkdir(exist_ok=True)
                save = samples / (name + "_" + NAMES[i])
            z, _ = train_readers(
                h,
                evaluator,
                training,
                test,
                targets,
                block,
                k,
                f,
                budgets=(128,),
                nonlinear=False,
                save=save,
            )
            allrows.append(z["affine"][0])
        payload[name + "_transfer"] = np.array(allrows)

    for mode in modes:
        net = restore(dst / (mode + ".npz"))
        with torch.no_grad():
            h = net(x[None], True)
            scores = net(x[None])
            pred = scores[:, :, :9] if mode.startswith(("joint", "choice")) else scores
            picks = pred.masked_fill(~ev.legal, -torch.inf).argmax(2)
            val = ev.evaluate(picks, np.arange(16))
            payload[mode + "_own"] = val
            pred = pred.cpu().numpy()
            moves = picks.cpu().numpy()
            err = ((pred - q) ** 2 * mask).sum(2) / d
            payload[mode + "_moves"] = moves.astype("u1")
            payload[mode + "_precision"] = np.stack(
                [err[:, ids].mean(1) for ids in (tr, te)], axis=1
            )
            if mode.startswith("joint"):
                value = scores[:, :, 9:].cpu().numpy()
                payload[mode + "_value_error"] = np.stack(
                    [
                        (((value - q) ** 2 * mask).sum(2) / d)[:, ids].mean(1)
                        for ids in (tr, te)
                    ],
                    1,
                )
        transfer(mode, h[layer])
        if mode == "q64_640" and not pilot:
            quant = [quantize(a, tr) for a in h[layer]]
            transfer("quant16", quant)
            order = rng(block, k, f, 517).permutation(len(x))
            transfer("shuffled", h[layer][:, order])
            for name, ls in (("original", h[layer]), ("quant16", quant)):
                diag = []
                for a in ls:
                    u = a.detach().cpu().numpy().astype("d")
                    center = u[tr].mean(0)
                    v = u - center
                    avg = g.x[tr].mean(0)
                    gram = v[tr].T @ v[tr]
                    co = np.linalg.solve(
                        gram
                        + np.eye(len(gram))
                        * max(1e-6, np.trace(gram) / len(gram) * 0.001),
                        v[tr].T @ (g.x[tr] - avg),
                    )
                    mse = np.mean(((v[te] @ co + avg) - g.x[te]) ** 2)
                    diag.append([mse, len(np.unique(u[te], axis=0)), len(te)])
                payload[name + "_board_recovery"] = np.array(diag)
    if not pilot:
        train_slot(block, k, f, fixed=True)
        nine, npart, ntr, nte, _, _, base = inputs(block, k, f, fixed=True, panel=panel)
        ne = Evaluator(
            nine, base.r, npart, common=g.ids[(part == 2) & ~g.end & (g.ply > 0)]
        )
        payload["nine_reference"] = ne.reference
        net = restore(folder(block, k, f, True) / "q64_640.npz")
        with torch.no_grad():
            h = net(tensor(nine.x)[None], True)[layer]
            scores = net(tensor(nine.x)[None])
        payload["nine_own"] = ne.evaluate(
            scores.masked_fill(~ne.legal, -torch.inf).argmax(2), np.arange(16)
        )
        transfer("nine", h, ne, ntr, nte)
        if f == 1:
            sub = te[:256]
            sources = {}
            for mode in ("q", "choice"):
                for idx in (0, 1):
                    net = restore(folder(block, k, idx) / (mode + "64_640.npz"))
                    with torch.no_grad():
                        sources[mode + str(idx)] = net(x[sub][None], True)
            for a, b in (
                ("q0", "q1"),
                ("choice0", "choice1"),
                ("q0", "choice1"),
                ("q1", "choice0"),
            ):
                payload[a + "_" + b] = np.stack(
                    [alignment(u, v) for u, v in zip(sources[a], sources[b])]
                )
    pack(dest, names=names, groups=groups, reference=ev.reference, **payload)


if __name__ == "__main__":
    import sys

    stage = sys.argv[1]
    for block in range(int(sys.argv[2]), int(sys.argv[2]) + int(sys.argv[3])):
        for k in range(1 if stage == "pilot" else 2):
            for f in range(1 if stage == "pilot" else 2):
                all_conditions(block, k, f, stage)
        print("conditions", block, flush=True)
