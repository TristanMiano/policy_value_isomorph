"""Audit the native policy readouts and narrow imitation policies on the Phase VIII boards."""

import gzip
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch
from scipy.sparse import csr_matrix
from torch import nn

from phase_viii_alignment import gen_controls, unique_nonterminal
from phase_viii_analyze import load_params, numeric
from phase_viii_data import concepts, data
from phase_viii_fit import OUT, jobs, key, stack
from policy_value_isomorph.hidden_units import corr, linear, r2
from policy_value_isomorph.inverse_afterstate import lines
from policy_value_isomorph.phase_v import seed

DEST = OUT / "checkpoint_i"


def board_groups(d, ids, roots=False):
    if d.game == "tictactoe":
        return d.b.orbit[ids].tolist()
    states = d.roots if roots else d.unique
    return [d.e.canonical(states[i]) for i in ids]


def shared_boards(d, edge):
    parent, act = np.divmod(edge, d.actions)
    child = d.child[parent, act]
    _, y = concepts(d, edge)
    n = d.cells
    # The policy now chooses the reply. The arriving value was scored for the previous mover.
    cells = d.fx[parent, act, : 2 * n]
    prev, current = np.hsplit(cells, 2)
    seat = (1 - d.input[parent, -1]).astype(int)
    inputs = np.column_stack((current, prev, seat)).astype("f")
    legal = d.childlegal[child]
    original = np.where(legal, d.childlogits[child], -np.inf).argmax(1)
    next_y = [
        y[:, 7],
        y[:, 6],
        y[:, 3],
        y[:, 5],
        y[:, 4],
        y[:, 8],
        y[:, 11],
        seat,
        y[:, 13],
        y[:, 12],
    ]
    labels = [
        "next_win",
        "previous_win",
        "X_win",
        "O_win",
        "draw",
        "arrival_favorite",
        "pieces",
        "O_to_play",
        "next_open_line",
        "previous_open_line",
    ]
    cells_by_action = np.arange(d.actions)[None, :]
    if d.game == "connect4":
        heights = np.sum((current + prev).reshape(-1, 7, 6), axis=2).astype(int)
        cells_by_action = 6 * cells_by_action + np.minimum(heights, 5)
    groups, _ = lines(d.game)
    masks = np.eye(n, dtype=bool)[np.broadcast_to(cells_by_action, legal.shape)]
    win, block = [
        np.any(((own[:, None, :] + masks)[:, :, groups] == 1).all(axis=-1), axis=-1)
        & legal
        for own in (current, prev)
    ]
    for name, matrix in (
        ("next_choice", np.eye(d.actions)[original]),
        ("legal", legal),
        ("win_here", win),
        ("block_here", block),
        ("next_cell", current),
        ("previous_cell", prev),
    ):
        labels.extend(f"{name}_{i}" for i in range(matrix.shape[1]))
        next_y.extend(matrix.T)
    return dict(
        edge=edge,
        child=child,
        parent=parent,
        action=act,
        x=inputs,
        legal=legal,
        choice=original,
        y=np.stack(next_y, 1),
        labels=labels,
        win=win,
        block=block,
    )


def narrow(d, tr, va, width, start):
    torch.manual_seed(start)
    rng = np.random.default_rng(start)
    x = torch.from_numpy(d.input)
    y = torch.tensor(d.count.argmax(1))
    legal = torch.tensor(d.legal)
    net = nn.Sequential(
        nn.Linear(x.shape[1], 64),
        nn.ReLU(),
        nn.Linear(64, width),
        nn.ReLU(),
        nn.Linear(width, d.actions),
    )
    opt = torch.optim.Adam(net.parameters(), lr=0.003)

    def loss(ids):
        return nn.functional.cross_entropy(
            net(x[ids]).masked_fill(~legal[ids], -torch.inf), y[ids]
        )

    best = np.inf
    for step in range(1, 481):
        opt.zero_grad()
        loss(rng.choice(tr, 192)).backward()
        opt.step()
        if step in (120, 240, 480):
            with torch.no_grad():
                val = loss(va).item()
                if val < best:
                    best = val
                    params = [
                        (
                            l.weight.detach().numpy().T.copy(),
                            l.bias.detach().numpy().copy(),
                        )
                        for l in net
                        if isinstance(l, nn.Linear)
                    ]
                    record = dict(
                        step=step,
                        training_loss=loss(tr).item(),
                        validation_loss=val,
                        training_boards=len(tr),
                        validation_boards=len(va),
                    )
    return params, record


def matches(panel, rng):
    count = panel["y"][:, 6]
    turn = panel["x"][:, -1]
    result = []
    for i in range(len(turn)):
        candidates = np.flatnonzero((turn == turn[i]) & (np.arange(len(turn)) != i))
        dist = abs(count[candidates] - count[i])
        result.append(rng.choice(candidates[dist == dist.min()]))
    return np.asarray(result)


def audit(h, t, train, held):
    y, z = train["y"], held["y"]
    assoc = corr(h, y)
    selected = abs(assoc).argmax(1)
    unit = abs(assoc).argmax(0)
    test_r = corr(t, z)
    outcome = linear(h, y[:, :5], t)
    fit = r2(outcome, z[:, :5], y[:, :5].mean(0))
    routed = outcome.copy()
    for seat in (0, 1):
        ok, test = train["x"][:, -1] == seat, held["x"][:, -1] == seat
        routed[test] = linear(h[ok], y[ok, :5], t[test])
    a = train["legal"].shape[1]
    pred = linear(h, np.eye(a)[train["choice"]], t)
    accuracy = np.mean(
        np.where(held["legal"], pred, -np.inf).argmax(1) == held["choice"]
    )
    return dict(
        labels=selected,
        r=test_r[np.arange(len(selected)), selected],
        sd=t.std(0),
        single_units=unit,
        single_r=test_r[unit, np.arange(len(unit))],
        outcome_r2=fit,
        routed_r2=r2(routed, z[:, :5], y[:, :5].mean(0)),
        next_choice=accuracy,
    )


def policy_effect(h, t, w, b, train, held, donors, rng, earlier=None):
    """Patch the entire vector of move scores that one genuine policy unit influences."""
    score = t @ w + b
    legal = held["legal"]
    choice = np.where(legal, score, -np.inf).argmax(1)
    # For each unit take the RMS of its output-weight differences across legal alternatives.
    m = train["legal"].astype(float)
    avg = (m @ w.T) / m.sum(1)[:, None]
    var = (m @ (w.T**2)) / m.sum(1)[:, None] - avg**2
    importance = h.std(0) * np.sqrt(np.maximum(0, var.mean(0)))
    anchor = int(importance.argmax())
    wt = w[anchor]
    random_unit = int(rng.choice(np.delete(np.arange(len(w)), anchor)))
    delta = t[donors] - t
    flips = []
    for i, weight in enumerate(w):
        changed = score + delta[:, i : i + 1] * weight
        flips.append(np.mean(np.where(legal, changed, -np.inf).argmax(1) != choice))
    # Avoid two kinds of unfair control: a random coordinate can have a very different
    # natural spread, and a common shift of all action scores can never change a move.
    changed = score + delta[:, anchor, None] * w[random_unit]
    ctrl = np.where(legal, changed, -np.inf).argmax(1)
    eligible = np.flatnonzero(legal.sum(1) >= 2)
    altered = score + delta[:, anchor, None] * wt
    flip = np.where(legal, altered, -np.inf).argmax(1) != choice
    candidates = eligible[flip[eligible]]
    i = int(candidates[0] if len(candidates) else eligible[0])
    a = choice[i]
    others = legal[i].copy()
    others[a] = False
    c = np.where(others, altered[i], -np.inf).argmax()
    displayed = dict(
        row=i,
        a=a,
        c=c,
        weight_a=wt[a],
        weight_c=wt[c],
        bias_difference=b[a] - b[c],
        weights_difference=w[:, a] - w[:, c],
        h=t[i],
        donor_h=t[donors[i]],
        margin=score[i, a] - score[i, c],
        new_margin=altered[i, a] - altered[i, c],
        donor_row=donors[i],
    )
    np.testing.assert_allclose(
        altered[i, a] - altered[i, c],
        score[i, a] - score[i, c] + delta[i, anchor] * (wt[a] - wt[c]),
        atol=1e-5,
    )
    result = dict(
        anchor=anchor,
        influence=importance,
        flips=flips,
        selected_flip=flips[anchor],
        control_unit=random_unit,
        equal_step_control=float(np.mean(ctrl != choice)),
        random_expected_flip=float(np.mean(np.delete(flips, anchor))),
        copy_rate=float(np.mean(choice == held["choice"])),
        example=displayed,
    )
    if earlier is not None:
        hs, ts, incoming = earlier
        ids = np.argsort(-abs(incoming[:, anchor]) * hs.std(0))[:3]
        assoc = corr(hs, train["y"])
        top = np.abs(assoc[ids]).argmax(1)
        result["earlier"] = dict(
            ids=ids,
            weights=incoming[ids, anchor],
            labels=top,
            r=corr(ts, held["y"])[ids, top],
        )
    return result


def detector_audit(d, train, held, weights):
    """Exact binary detector identities, associations and the effect of deleting a detector."""
    codes = [
        d.e.features([d.unique[i] for i in t["child"]], True, 0) for t in (train, held)
    ]
    ids = np.unique(codes[0][codes[0] >= 0])
    size = len(weights)

    def presence(arr):
        row, _, _ = np.nonzero(arr >= 0)
        mat = csr_matrix(
            (np.ones(len(row)), (row, arr[arr >= 0])), shape=(len(arr), size)
        )[:, ids]
        mat.data[:] = 1
        return mat

    def associations(mat, y):
        p = np.asarray(mat.mean(0)).ravel()
        yc = y - y.mean(0)
        return (mat.T @ yc / len(y)) / (
            np.sqrt(np.maximum(0, p * (1 - p)))[:, None] * yc.std(0)
        ).clip(min=1e-12)

    matrices = [presence(arr) for arr in codes]
    assoc = associations(matrices[0], train["y"])
    labels = abs(assoc).argmax(1)
    test = associations(matrices[1], held["y"])
    influence = np.zeros(size)
    flips = np.zeros(size)
    present = np.zeros(size, int)
    for k, (panel, arr) in enumerate(zip((train, held), codes)):
        legal = panel["legal"]
        logits = d.childlogits[panel["child"]]
        active = np.where(arr >= 0, weights[arr.clip(min=0)], 0)
        np.testing.assert_allclose(active.sum(2)[legal], logits[legal], atol=1e-8)
        for slot in range(12):
            slot_ids = arr[:, :, slot]
            for action in range(d.actions):
                ids_here = slot_ids[:, action]
                match = (slot_ids == ids_here[:, None]) & legal
                valid = legal[:, action] & ~match[:, :action].any(1)
                rows = np.flatnonzero(valid)
                unit = ids_here[rows]
                if k == 0:
                    p = match[rows].sum(1) / legal[rows].sum(1)
                    np.add.at(influence, unit, weights[unit] ** 2 * p * (1 - p))
                else:
                    reduced = active[rows].copy()
                    reduced[:, :, slot] = np.where(match[rows], 0, reduced[:, :, slot])
                    altered = np.add.accumulate(reduced, axis=2)[:, :, -1]
                    chosen = np.where(legal[rows], altered, -np.inf).argmax(1)
                    np.add.at(flips, unit, chosen != panel["choice"][rows])
                    np.add.at(present, unit, 1)
    anchor = int(ids[influence[ids].argmax()])
    return dict(
        ids=ids,
        labels=labels,
        r=test[np.arange(len(ids)), labels],
        weights=weights[ids],
        present=present[ids],
        change=flips[ids],
        anchor=anchor,
        anchor_change=flips[anchor] / len(held["child"]),
        anchor_active=present[anchor],
        anchor_flips=flips[anchor],
        groups=anchor // 8192,
        unique_fit=len(ids),
        unique_held=len(np.unique(codes[1][codes[1] >= 0])),
    )


def run(job):
    g, block, split, _ = job
    torch.set_num_threads(1)
    d = data(g, block, split)
    train, held = [shared_boards(d, unique_nonterminal(d, e)) for e in d.probes]
    trgroups, tegroups = [set(board_groups(d, p["child"])) for p in (train, held)]
    assert trgroups.isdisjoint(tegroups)
    forbidden = tegroups
    root_ok = np.array(
        [
            group not in forbidden
            for group in board_groups(d, np.arange(len(d.input)), True)
        ]
    )
    tr = np.flatnonzero(d.tr.any(1) & root_ok)
    va = np.flatnonzero(d.va.any(1) & root_ok)
    rng = np.random.default_rng(seed(g, block, 841, split))
    donors = matches(held, rng)
    rows = {}
    extra = {}

    def record(name, h, t):
        rows[name] = audit(h, t, train, held)
        return rows[name]

    def policy(name, h, t, w, b, earlier=None):
        row = record(name, h, t)
        row["effect"] = policy_effect(h, t, w, b, train, held, donors, rng, earlier)
        return row

    trc, tec = train["child"], held["child"]
    hs, ts = d.policy[-1][trc], d.policy[-1][tec]
    if g == "tictactoe":
        pars = torch.load(
            OUT / "sources" / g / f"block_{block}" / "source.pt", weights_only=True
        )
        w, b = pars["4.weight"].numpy().T, pars["4.bias"].numpy()
        early = (d.policy[0][trc], d.policy[0][tec], pars["2.weight"].numpy().T)
        record("original_first", early[0], early[1])
    else:
        w = np.repeat(np.eye(d.actions), 12, axis=0)
        b = np.zeros(d.actions)
        early = None
        with np.load(OUT / "sources" / g / f"block_{block}" / "source.npz") as source:
            source_weights = source["source"]
        extra = detector_audit(d, train, held, source_weights)

        # Use the original's double-precision weighted features, including exact handling of ties.
        def terms(panel):
            ids = d.e.features([d.unique[i] for i in panel["child"]], True, 0)
            return np.where(ids >= 0, source_weights[ids.clip(min=0)], 0).reshape(
                len(ids), -1
            )

        hs, ts = terms(train), terms(held)
    orig = policy("original", hs, ts, w, b, early)
    assert orig["effect"]["copy_rate"] == 1.0
    rnd = gen_controls(d, block)[-1]
    record("untrained", rnd[trc], rnd[tec])
    record("cells", train["x"], held["x"])
    for f in (0, 1):
        archive = OUT / "fits" / g / f"{block}_{split}" / f"weights_{f}.npz"
        nets = {}
        with np.load(archive) as weights:
            for width in (2, 8):
                p, training = narrow(
                    d, tr, va, width, seed(g, block, 842, split, f, width)
                )
                h, _ = stack(train["x"], p)
                t, _ = stack(held["x"], p)
                r = policy(
                    f"policy{width}_{f}", h[-1], t[-1], *p[-1], (h[0], t[0], p[1][0])
                )
                r["fit"] = training
                for j, (a, b) in enumerate(p):
                    nets[f"w{width}_{j}"] = a
                    nets[f"b{width}_{j}"] = b
                for role in ("frequencyQ", "constantV"):
                    name = key(role, width, 2, False)
                    p = load_params(weights, name, 2)
                    x = d.fx if role == "frequencyQ" else d.fx[:, :, : -d.actions]
                    xf = x.reshape(-1, x.shape[-1])
                    h, _ = stack(xf[train["edge"]], p)
                    t, _ = stack(xf[held["edge"]], p)
                    record(f"{role}{width}_{f}", h[-1], t[-1])
        path = DEST / g / f"{block}_{split}_{f}.npz"
        path.parent.mkdir(exist_ok=True, parents=True)
        np.savez_compressed(path, **nets)

    def describe(i):
        ch = held["child"][i]
        return str(d.b.states[ch].board) if g == "tictactoe" else list(d.unique[ch])

    example = orig["effect"]["example"]
    example["board"] = describe(example["row"])
    example["donor_board"] = describe(example["donor_row"])
    result = dict(
        rows=rows,
        detectors=extra,
        labels=train["labels"],
        train=len(trc),
        held=len(tec),
        train_edges=train["edge"],
        held_edges=held["edge"],
        donors=donors,
    )
    dest = DEST / g / f"{block}_{split}.json.gz"
    temporary = dest.with_suffix(".tmp")
    with gzip.open(temporary, "wt") as out:
        json.dump(result, out, default=numeric, allow_nan=False, separators=(",", ":"))
    temporary.replace(dest)
    return job[:3]


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("pilot", "confirm"))
    parser.add_argument("--game", choices=("connect4", "tictactoe"))
    args = parser.parse_args()
    tasks = jobs(args.stage)
    if args.game:
        tasks = [job for job in tasks if job[0] == args.game]
    with ProcessPoolExecutor(4) as pool:
        for completed in pool.map(run, tasks):
            print(completed, flush=True)
