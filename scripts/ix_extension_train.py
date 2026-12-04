"""Matched sources, frozen readers and three-generation players for the cross-game study."""

import argparse
import json
import time
import numpy as np
import torch
from ix_extension_data import (
    ANCESTORS,
    BUDGETS,
    FIT,
    GAMES,
    MIDDLE,
    OUT,
    TEACHERS,
    prepare,
)
from phase_ix_fit import Bank, DEVICE, archive, restore, seed, tensor
from phase_ix_game import rng
from phase_ix_readout import fitted_affine


def array(x: torch.Tensor) -> np.ndarray:
    return x.detach().cpu().contiguous().numpy()


def layer(w: torch.Tensor, b: torch.Tensor) -> np.ndarray:
    """Native weights store output, input, then an intercept as the final input column."""
    return np.ascontiguousarray(
        np.concatenate(
            (array(w).transpose(0, 2, 1), array(b).transpose(0, 2, 1)), axis=2
        )
    )


def network_layers(net: Bank) -> list[np.ndarray]:
    return [layer(w, b) for w, b in zip(net.w, net.b)]


def standard(x, ids):
    avg = x[ids].mean(0)
    sd = x[ids].std(0, unbiased=False).clamp_min(0.01)
    return (x - avg) / sd, avg, sd


def squared_error(pred, y, mask, ids):
    board_loss = ((pred[:, ids] - y[:, ids]).square() * mask[ids]).sum(-1) / mask[
        ids
    ].sum(-1)
    return array(board_loss.mean(-1))


def linear_reader(x, q, mask, train, test):
    z, avg, sd = standard(x, train)
    coeff = fitted_affine(z[train], q[:, train], mask[train])
    w = coeff[:, :-1] / sd[None, :, None]
    b = coeff[:, -1:] - (avg @ w).unsqueeze(1)
    pred = x @ w + b
    return layer(w, b), np.stack(
        [squared_error(pred, q, mask, ix) for ix in (train, test)], axis=-1
    )


def source_models(x, q, mask, game, block, d, *, single_only=False):
    n, _, a = q.shape
    for tag, count, width in [
        ("single", n, a),
        ("shared_matched", 1, n * a),
        ("shared_all", 1, n * a),
    ]:
        if single_only and tag != "single":
            continue
        dest = d / (tag + ".npz")
        if dest.exists():
            continue
        net = Bank(
            count,
            [x.shape[1], 64, 64, 64, 64, width],
            seed(781, GAMES.index(game), block),
        )
        optimizer = torch.optim.Adam(
            net.parameters(),
            lr=0.002,
            fused=DEVICE == "cuda",
            capturable=DEVICE == "cuda",
        )
        samples = tensor(
            rng(319, GAMES.index(game), block).integers(FIT, size=(640, 128)),
            torch.long,
        )
        byreward = torch.arange(128, device=DEVICE) % n
        byboard = torch.arange(128, device=DEVICE)

        def objective(ids):
            pred = net(x[None, ids])
            if tag != "single":
                pred = pred[0].reshape(len(ids), n, a).transpose(0, 1)
            err = ((pred - q[:, ids]).square() * mask[ids]).sum(2) / mask[ids].sum(1)
            if tag == "shared_matched":
                return err[byreward, byboard].mean()
            return err.mean(1).sum()

        def step(ids):
            optimizer.zero_grad(set_to_none=True)
            objective(ids).backward()
            optimizer.step()

        capture = None
        for i, ids in enumerate(samples):
            if DEVICE == "cuda" and i >= 5:
                if capture is None:
                    static = ids.clone()
                    capture = torch.cuda.CUDAGraph()
                    optimizer.zero_grad(set_to_none=True)
                    with torch.cuda.graph(capture):
                        objective(static).backward()
                        optimizer.step()
                static.copy_(ids)
                capture.replay()
            else:
                step(ids)
        archive(dest, net)
    return {
        name: restore(d / (name + ".npz"))
        for name in (
            ("single",) if single_only else ("single", "shared_matched", "shared_all")
        )
    }


def nonlinear(x, q, mask, ids, game, block):
    z, avg, sd = standard(x, ids)
    m = mask[ids]
    valid = m / m.sum(1, keepdim=True)
    y = q[:, ids]
    center = (y * valid).sum((1, 2)) / len(ids)
    scale = (
        (((y - center[:, None, None]).square() * valid).sum((1, 2)) / len(ids))
        .sqrt()
        .clamp_min(0.03)
    )
    net = Bank(
        len(q), [x.shape[1], 32, q.shape[-1]], seed(186, GAMES.index(game), block)
    )
    initial_w = net.w[0].detach() / sd[None, :, None]
    initial = layer(initial_w, net.b[0].detach() - (avg @ initial_w).unsqueeze(1))
    opt = torch.optim.Adam(net.parameters(), lr=0.006, fused=DEVICE == "cuda")
    labels = (y - center[:, None, None]) / scale[:, None, None]
    for sample in rng(992, block, GAMES.index(game)).integers(len(ids), size=(64, 96)):
        pred = net(z[None, ids[sample]])
        loss = (
            ((pred - labels[:, sample]).square() * valid[sample]).sum(2).mean(1).sum()
        )
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    with torch.no_grad():
        w = net.w[0] / sd[None, :, None]
        b = net.b[0] - (avg @ w).unsqueeze(1)
        hidden = (x @ w + b).relu()
        v = net.w[1] * scale[:, None, None]
        c = net.b[1] * scale[:, None, None] + center[:, None, None]
        pred = hidden @ v + c
        errors = np.stack(
            [squared_error(pred, q, mask, it) for it in (ids, np.arange(FIT, len(x)))],
            -1,
        )
    return hidden, layer(w, b), layer(v, c), initial, errors


class Games:
    def __init__(self, engine, data, d, block):
        self.engine = engine
        self.cases = data["cases"].tolist()
        self.seats = data["seats"].tolist()
        self.keys = data["keys"].tolist()
        self.d = d
        self.example = block in (1, 100)
        self.saved = {}

    def play(self, tag, targets, weights):
        # Store compact, loadable examples of every deployed selector; identical layers share an entry.
        if self.example:
            import hashlib

            names = []
            for w in weights:
                key = hashlib.sha256(w.tobytes()).hexdigest()
                self.saved[key] = w
                names.append(key)
            self.catalog[tag] = dict(targets=list(map(int, targets)), weights=names)
        return self.engine.play(weights, targets, self.cases, self.seats, self.keys)

    def finish(self):
        if self.example:
            np.savez_compressed(self.d / "players.npz", **self.saved)
            (self.d / "players.json").write_text(json.dumps(self.catalog, indent=1))


@torch.no_grad()
def representations(x, mask, game, block, nets):
    """Pair each frozen input representation with exactly the layers used in deployment."""
    source = nets["single"]
    h = (x @ source.w[0] + source.b[0]).relu()
    first_layer = layer(source.w[0], source.b[0])
    reps = {
        name: (h[i].detach(), [first_layer[i : i + 1]])
        for i, name in enumerate(TEACHERS)
    }
    reps["cells"] = (x, [])
    zero = torch.zeros((1, x.shape[1], 1), device=DEVICE)
    reps["menu"] = (torch.zeros_like(x[:, :1]), [layer(zero, zero[:, :1])])
    rand = Bank(
        1,
        [x.shape[1], 64, 64, 64, 64, mask.shape[1]],
        seed(781, GAMES.index(game), block),
    )
    for name, net in (
        ("random", rand),
        ("shared_matched", nets["shared_matched"]),
        ("shared_all", nets["shared_all"]),
    ):
        with torch.no_grad():
            reps[name] = (
                (x @ net.w[0][0] + net.b[0][0]).relu(),
                [layer(net.w[0], net.b[0])],
            )
    return reps


def run(game: str, block: int, exact: bool = False) -> None:
    torch.set_num_threads(1)
    engine, data = prepare(game, block)
    d = OUT / game / f"b{block:03d}" / ("exact" if exact else "sampled")
    d.mkdir(exist_ok=True)
    dest = d / "results.npz"
    if dest.exists():
        return
    clock = time.monotonic()
    x = tensor(data["x"])
    mask = tensor(data["mask"])
    q = tensor(data["exact" if exact else "q"])
    train = np.arange(FIT)
    test = np.arange(FIT, len(x))
    targets = np.arange(44)
    fresh = targets[32:]
    nets = source_models(x, q[:32], mask, game, block, d)
    play = Games(engine, data, d, block)
    play.catalog = {}
    source = nets["single"]
    weights = network_layers(source)
    with torch.no_grad():
        pred = source(x[None])
        loss = np.stack(
            [squared_error(pred, q[:32], mask, ids) for ids in (train, test)], -1
        )
        own = play.play("own", np.arange(32), weights)
    sources = TEACHERS + ["cells", "menu", "random", "shared_matched", "shared_all"]
    reps = representations(x, mask, game, block, nets)
    direct = []
    direct_loss = []
    for name in sources:
        inputs, base = reps[name]
        last, error = linear_reader(inputs, q, mask, train[:128], test)
        direct_loss.append(error)
        direct.append(play.play(name, targets, base + [last]))
    curve = []
    chain = []
    midloss = []
    deep = []
    random_mid = []
    chainloss = []
    boarderr = []
    middle_ids = rng(915, GAMES.index(game), block).permutation(train)[:128]
    for name in ANCESTORS:
        inputs, base = reps[name]
        hidden, middle, _, initial, err = nonlinear(
            inputs, q[MIDDLE], mask, middle_ids, game, block
        )
        midloss.append(err)
        curves = []
        chains = []
        errors = []
        for budget in BUDGETS:
            if budget == 128:
                curves.append(direct[sources.index(name)][32:])
            else:
                last, _ = linear_reader(inputs, q[32:], mask, train[:budget], test)
                curves.append(play.play(f"curve/{name}/{budget}", fresh, base + [last]))
            outcomes = []
            errs = []
            for mid, pos in enumerate(MIDDLE):
                last, err = linear_reader(
                    hidden[mid], q[32:], mask, train[:budget], test
                )
                outcomes.append(
                    play.play(
                        f"chain/{name}/{pos}/{budget}",
                        fresh,
                        base + [middle[mid : mid + 1], last],
                    )
                )
                errs.append(err)
            chains.append(outcomes)
            errors.append(errs)
        curve.append(curves)
        chain.append(chains)
        chainloss.append(errors)
        # Read signed cells and turn from each representation with the same linear, regularized fit.
        rec = []
        for u in [inputs, *hidden]:
            z, _, _ = standard(u, train[:512])
            one = torch.cat((z, torch.ones_like(z[:, :1])), 1)
            fit = one[:512]
            gram = fit.T @ fit
            reg = 0.01 * len(fit) * torch.eye(len(gram), device=DEVICE)
            reg[-1, -1] = 0
            w = torch.linalg.solve(gram + reg, fit.T @ x[:512])
            rec.append(float((one[test] @ w - x[test]).square().mean()))
        boarderr.append(rec)
        if name in ("win", "cells"):
            _, mw, fw, _, _ = nonlinear(inputs, q[32:], mask, train[:128], game, block)
            deep.append(play.play("deep/" + name, fresh, base + [mw, fw]))
            pre = tensor(initial[0])
            h0 = (inputs @ pre[:, :-1].T + pre[:, -1]).relu()
            last, _ = linear_reader(h0, q[32:], mask, train[:128], test)
            random_mid.append(
                play.play("random_middle/" + name, fresh, base + [initial[:1], last])
            )
    play.finish()
    staging = dest.with_suffix(".part.npz")
    np.savez_compressed(
        staging,
        sources=sources,
        ancestors=ANCESTORS,
        middle=MIDDLE,
        budgets=BUDGETS,
        direct=np.array(direct),
        curve=np.array(curve),
        chain=np.array(chain),
        own=own,
        deep=np.array(deep),
        random_middle=np.array(random_mid),
        source_loss=loss,
        direct_loss=np.array(direct_loss),
        middle_loss=np.array(midloss),
        chain_loss=np.array(chainloss),
        board_error=np.array(boarderr),
        middle_ids=middle_ids,
        seconds=time.monotonic() - clock,
    )
    staging.replace(dest)
    print(
        game,
        block,
        "exact" if exact else "sampled",
        round(time.monotonic() - clock, 1),
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("begin", type=int)
    p.add_argument("end", type=int)
    p.add_argument("--games", nargs="+", default=GAMES)
    a = p.parse_args()
    for b in range(a.begin, a.end + 1):
        for game in a.games:
            run(game, b)
            if game == "tictactoe":
                run(game, b, True)
