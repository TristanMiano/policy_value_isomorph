"""Learn source players from actual terminal prizes under controlled game-collection budgets."""

import numpy as np
import torch
from phase_ix_game import rng
from phase_ix_fit import Bank, DEVICE, tensor, seed, archive

ROUNDS = 8
LANES = 64
TICKS = 24
UPDATES = 48


def collect(g, part, moves, block, k, round_id, uniform=False):
    """Exactly LANES*TICKS paid placements per teacher, with complete episodes in every lane."""
    random = rng(block, k, round_id, 350)
    count = len(moves)
    grid = np.arange(count)[:, None]
    pos = np.zeros((count, LANES), int)
    seat = np.broadcast_to(np.arange(LANES) % 2, pos.shape).copy()
    fresh = np.ones_like(pos, bool)
    eligible = np.flatnonzero((part == 0) & ~g.end)
    boards = []
    actions = []
    focals = []
    endings = []
    for tick in range(TICKS):
        left = TICKS - tick
        # New starts near the end fit in the remaining budget without truncating a game.
        pool = eligible[(9 - g.ply[eligible]) <= left]
        new = random.choice(pool, pos.shape)
        if left >= 9:
            new = np.where(random.random(pos.shape) < 0.5, 0, new)
        pos = np.where(fresh, new, pos)
        seat = np.where(fresh, 1 - seat, seat)
        m = g.legal[pos]
        rank = (random.random(pos.shape) * m.sum(2)).astype(int)
        unif = (m.cumsum(2) > rank[:, :, None]).argmax(2)
        own = g.ply[pos] % 2 == seat
        explore = random.random(pos.shape) < 0.20
        action = unif if uniform else np.where(own & ~explore, moves[grid, pos], unif)
        boards.append(pos.copy())
        actions.append(action)
        focals.append(seat.copy())
        pos = g.child[pos, action]
        fresh = g.end[pos]
        endings.append(np.where(fresh, pos, -1))
    assert fresh.all()
    # Carry each completed terminal board back to the earlier moves of that episode.
    term = np.stack(endings, 2)
    for j in range(TICKS - 2, -1, -1):
        term[:, :, j] = np.where(term[:, :, j] < 0, term[:, :, j + 1], term[:, :, j])
    arrays = [
        np.stack(a, 2).astype(np.int16) for a in (boards, actions, focals, endings)
    ]
    return (*arrays, term.astype(np.int16))


def interactive(g, r, part, block, k, f, dst):
    roles = ("online", "common", "exchange")
    if (dst / "interaction.npz").exists() and all(
        (dst / (n + "64_384.npz")).exists() for n in roles
    ):
        return
    total = 16
    x = tensor(g.x)
    legal = tensor(g.legal, torch.bool)
    nets = {
        n: Bank(total, [10, 64, 64, 64, 64, 9], seed(block, k, f, 108)) for n in roles
    }
    opts = {
        n: torch.optim.Adam(net.parameters(), lr=0.002, fused=DEVICE == "cuda")
        for n, net in nets.items()
    }
    history = {n: [] for n in roles}
    traces = {n: [] for n in ("online", "uniform")}
    logs = {n: [] for n in roles}
    cross = (np.arange(total) + 7) % total
    for t in range(ROUNDS):
        with torch.no_grad():
            moves = (
                nets["online"](x[None])
                .masked_fill(~legal, -torch.inf)
                .argmax(2)
                .cpu()
                .numpy()
            )
        active = collect(g, part, moves, block, k, t)
        # A single common collection for every reward, including the same starts and opponent.
        unif = collect(g, part, moves[:1], block, k, t, True)
        traces["online"].append(active[:4])
        traces["uniform"].append(unif[:4])
        for name, records, donor in (
            ("online", active, np.arange(total)),
            ("common", unif, np.zeros(total, int)),
            ("exchange", active, cross),
        ):
            root, act, seat, _, end = [a[donor].reshape(total, -1) for a in records]
            ret = r[np.arange(total)[:, None], end, seat]
            history[name].append((root, act, seat, ret))
            p, a, s, y = [np.concatenate(z, axis=1) for z in zip(*history[name])]
            keep = (g.ply[p] % 2 == s) & (part[p] == 0)
            rand = rng(block, k, f, 351, t)
            orders = np.stack(
                [rand.choice(np.flatnonzero(v), (UPDATES, 128)) for v in keep], axis=1
            )
            rows = np.arange(total)[None, :, None]
            pp = tensor(p[rows, orders], torch.long)
            aa = tensor(a[rows, orders], torch.long)
            yy = tensor(y[rows, orders])
            for step in range(UPDATES):
                pred = nets[name](x[pp[step]]).gather(2, aa[step][:, :, None])[:, :, 0]
                loss = (pred - yy[step]).square().mean(1)
                opt = opts[name]
                opt.zero_grad(set_to_none=True)
                loss.sum().backward()
                opt.step()
            with torch.no_grad():
                pred = nets[name](x[None]).cpu().numpy()
                err = (pred[np.arange(total)[:, None], p, a] - y) ** 2
            logs[name].append(
                [
                    [
                        int(m.sum()),
                        len(np.unique(q[m])),
                        len(np.unique(q[m] * 9 + c[m])),
                        float(e[m].mean()),
                    ]
                    for m, q, c, e in zip(keep, p, a, err)
                ]
            )
    for name in roles:
        archive(dst / (name + "64_384.npz"), nets[name])
    data = {name: np.asarray(row) for name, row in logs.items()}
    for name, trace in traces.items():
        for j, key in enumerate(("root", "action", "seat", "ending")):
            data[name + "_" + key] = np.stack([rr[j] for rr in trace])
    np.savez_compressed(dst / "interaction.npz", donor=cross, **data)
