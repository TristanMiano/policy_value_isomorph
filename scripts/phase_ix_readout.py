"""Train action-value readers using frozen activity only; solve affine heads and fit nonlinear ones."""

import hashlib
import numpy as np
import torch
from phase_ix_game import rng
from phase_ix_fit import Bank, DEVICE, tensor, seed


def fitted_affine(x, y, mask, penalty=0.01):
    """Weighted ridge per legal move, with an unpenalized intercept and equal root weight."""
    x = torch.cat([x, torch.ones_like(x[:, :1])], 1)
    w = (mask / mask.sum(1, keepdim=True).clamp_min(1)).T
    weighted = x.T[None] * w[:, None, :]
    gram = weighted @ x
    diag = torch.eye(x.shape[1], device=DEVICE)
    diag[-1, -1] = 0
    gram = (
        gram
        + diag[None] * penalty * w.sum(1)[:, None, None]
        + torch.eye(x.shape[1], device=DEVICE)[None] * 1e-6
    )
    rhs = weighted @ y.permute(2, 1, 0)
    return torch.linalg.solve(gram, rhs).permute(2, 1, 0)


def pack(path, **arrays):
    np.savez_compressed(
        path,
        **{
            k: (v.detach().cpu().numpy() if isinstance(v, torch.Tensor) else v)
            for k, v in arrays.items()
        },
    )


def fingerprints(parts, common):
    """SHA-256 over each target's fitted parameters and the shared input calibration."""
    arrays = [a.detach().cpu().contiguous().numpy() for a in parts]
    prefix = b"".join(a.detach().cpu().contiguous().numpy().tobytes() for a in common)
    return [
        hashlib.sha256(prefix + b"".join(a[j].tobytes() for a in arrays)).hexdigest()
        for j in range(len(arrays[0]))
    ]


@torch.enable_grad()
def train_readers(
    x,
    ev,
    train,
    test,
    targets,
    block,
    k,
    f,
    budgets=(32, 128, 512, -1),
    starts=(0, 1),
    affine=True,
    nonlinear=True,
    steps=64,
    save=None,
    keep_hidden=False,
    shuffle_labels=False,
    hashes=None,
):
    """One frozen representation. Targets share fitting boards, independent downstream parameters."""
    x = x.detach()
    if x.ndim != 2:
        raise ValueError("Reader input must contain only board activations")
    mask = ev.legal
    y = tensor(ev.q[targets])
    nt = len(targets)
    nr = len(starts)
    nb = len(budgets)
    tr = [train[:n] if n > 0 else train for n in budgets]
    norms = []
    scaled = []
    coeff = []
    acenter = []
    ascale = []
    for ids in tr:
        xx = x[ids]
        mean = xx.mean(0)
        sd = xx.std(0, unbiased=False).clamp_min(0.01)
        norms.append((mean, sd))
        v = (x - mean) / sd
        scaled.append(v)
        m = mask[ids]
        yy = y[:, ids]
        if shuffle_labels:
            # Permute whole target rows within the same legal menu, preserving every label's legality.
            pop = np.packbits(ev.g.legal[ids], axis=1)
            keys = pop[:, 0].astype(int) * 256 + pop[:, 1]
            order = np.arange(len(ids))
            rand = rng(block, k, f, 205, len(ids))
            for key in np.unique(keys):
                sel = np.flatnonzero(keys == key)
                order[sel] = rand.permutation(sel)
            yy = yy[:, order]
        if affine:
            coeff.append(fitted_affine(v[ids], yy, m))
        weight = m / m.sum(1, keepdim=True)
        ym = (yy * weight).sum((1, 2)) / len(ids)
        ys = (
            (((yy - ym[:, None, None]).square() * weight).sum((1, 2)) / len(ids))
            .sqrt()
            .clamp_min(0.03)
        )
        acenter.append(ym)
        ascale.append(ys)
    scores = {}
    hiddens = {}

    def evaluate(z, b, tids, observed):
        m = mask[None]
        square = ((z - observed).square() * m).sum(2) / m.sum(2).clamp_min(1)
        picks = z.masked_fill(~m, -torch.inf).argmax(2)
        result = ev.evaluate(picks, tids)
        return (
            result,
            torch.stack([square[:, tr[b]].mean(1), square[:, test].mean(1)], 1)
            .cpu()
            .numpy(),
            picks,
        )

    if affine:
        results = []
        losses = []
        with torch.no_grad():
            for b, co in enumerate(coeff):
                if hashes is not None:
                    hashes[f"affine_{budgets[b]}"] = fingerprints([co], norms[b])
                z = scaled[b] @ co[:, :-1] + co[:, -1:]
                result, loss, _ = evaluate(z, b, targets, y)
                results.append(result)
                losses.append(loss)
                if save and budgets[b] == 128:
                    pack(
                        str(save) + "_affine.npz",
                        weight=co,
                        mean=norms[b][0],
                        sd=norms[b][1],
                        targets=targets,
                    )
        scores["affine"] = np.array(results)
        scores["affine_loss"] = np.array(losses)
    if nonlinear:
        total = nb * nr * nt
        model = Bank(total, [x.shape[1], 32, 9], seed(block, k, f, 198, starts[0]))
        with torch.no_grad():
            for h, start in enumerate(starts):
                single = Bank(1, [x.shape[1], 32, 9], seed(block, k, f, 198, start))
                for b in range(nb):
                    sub = slice((b * nr + h) * nt, (b * nr + h + 1) * nt)
                    for target, orig in zip(model.parameters(), single.parameters()):
                        target[sub].copy_(orig.expand_as(target[sub]))
        opt = torch.optim.Adam(model.parameters(), lr=0.006, fused=DEVICE == "cuda")
        bidx = torch.arange(nb, device=DEVICE).repeat_interleave(nr * nt)
        tid = torch.arange(nt, device=DEVICE).repeat(nb * nr)
        draws = []
        label_ids = []
        for b, ids in enumerate(tr):
            order = np.arange(len(ids))
            if shuffle_labels:
                pop = np.packbits(ev.g.legal[ids], axis=1)
                keys = pop[:, 0].astype(int) * 256 + pop[:, 1]
                rand = rng(block, k, f, 205, len(ids))
                for key in np.unique(keys):
                    sel = np.flatnonzero(keys == key)
                    order[sel] = rand.permutation(sel)
            for start in starts:
                sample = rng(block, k, f, 207, start, len(ids)).integers(
                    len(ids), size=(steps, 96)
                )
                draws.append(ids[sample])
                label_ids.append(ids[order[sample]])
        draw = tensor(np.array(draws).transpose(1, 0, 2).copy(), torch.long)
        labels = (
            tensor(np.array(label_ids).transpose(1, 0, 2).copy(), torch.long)
            if shuffle_labels
            else draw
        )
        group = torch.arange(nb * nr, device=DEVICE).repeat_interleave(nt)
        values = torch.stack(scaled)
        center = torch.stack(acenter)[bidx, tid, None, None]
        stretch = torch.stack(ascale)[bidx, tid, None, None]
        for j in range(steps):
            ids = draw[j, group]
            z = model(values[bidx[:, None], ids])
            desired = (y[tid[:, None], labels[j, group]] - center) / stretch
            m = mask[ids]
            loss = ((z - desired).square() * m).sum(2) / m.sum(2)
            opt.zero_grad(set_to_none=True)
            loss.mean(1).sum().backward()
            opt.step()
        results = []
        losses = []
        with torch.no_grad():
            for b in range(nb):
                br = []
                bl = []
                for h, start in enumerate(starts):
                    sub = slice((b * nr + h) * nt, (b * nr + h + 1) * nt)
                    v = (scaled[b] @ model.w[0][sub] + model.b[0][sub]).relu()
                    if hashes is not None:
                        hashes[f"nonlinear_{budgets[b]}_{start}"] = fingerprints(
                            [
                                model.w[0][sub],
                                model.b[0][sub],
                                model.w[1][sub],
                                model.b[1][sub],
                                center[sub],
                                stretch[sub],
                            ],
                            norms[b],
                        )
                    z = (v @ model.w[1][sub] + model.b[1][sub]) * stretch[sub] + center[
                        sub
                    ]
                    result, loss, picks = evaluate(z, b, targets, y)
                    br.append(result)
                    bl.append(loss)
                    if keep_hidden:
                        hiddens[(budgets[b], start)] = v.detach()
                    if save and budgets[b] == 128 and h == 0:
                        pack(
                            str(save) + "_nonlinear.npz",
                            w0=model.w[0][sub],
                            b0=model.b[0][sub],
                            w1=model.w[1][sub],
                            b1=model.b[1][sub],
                            ym=center[sub],
                            ys=stretch[sub],
                            mean=norms[b][0],
                            sd=norms[b][1],
                            targets=targets,
                        )
                results.append(br)
                losses.append(bl)
        scores["nonlinear"] = np.array(results)
        scores["nonlinear_loss"] = np.array(losses)
    return scores, hiddens
