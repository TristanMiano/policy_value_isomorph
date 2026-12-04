"""Direct action-value fits from choice counts and legal continuations, without outcome labels."""

from copy import deepcopy
from dataclasses import dataclass
from time import perf_counter

import numpy as np
import torch
from torch import nn

GAMMA = 0.9
TEMPERATURE = 0.25
METHODS = (
    "frequency",
    "clone",
    "terminal",
    "path",
    "teacher",
    "hard",
    "soft",
    "inverse",
)


@dataclass
class Transitions:
    x: torch.Tensor
    legal: torch.Tensor
    root: torch.Tensor
    child: torch.Tensor
    reply: torch.Tensor
    frequency: torch.Tensor
    path: torch.Tensor | None = None
    teacher: torch.Tensor | None = None
    constant: torch.Tensor | None = None

    @classmethod
    def build(cls, roots, counts, encode, moves, advance):
        """Expand public transitions to the mover's next turn. Index zero is padding."""
        actions = counts.shape[1]
        known = {}
        states = []
        masks = [np.zeros(actions, dtype=bool)]

        def index(s):
            if s not in known:
                known[s] = len(states) + 1
                states.append(s)
                masks.append(np.asarray(moves(s), dtype=bool))
            return known[s]

        ids = np.array([index(s) for s in roots])
        child = np.zeros((len(roots), actions), dtype=int)
        reply = np.zeros((len(roots), actions, actions), dtype=int)
        for i, s in enumerate(roots):
            for a in np.flatnonzero(masks[ids[i]]):
                c = advance(s, int(a))
                j = child[i, a] = index(c)
                for b in np.flatnonzero(masks[j]):
                    reply[i, a, b] = index(advance(c, int(b)))
        x = encode(states)
        freq = counts / counts.sum(axis=1, keepdims=True).clip(min=1)
        return cls(
            torch.from_numpy(np.vstack((np.zeros_like(x[:1]), x))).float(),
            torch.tensor(np.stack(masks)),
            torch.from_numpy(ids),
            torch.from_numpy(child),
            torch.from_numpy(reply),
            torch.tensor(freq, dtype=torch.float32),
        )


def network(width, actions, seed):
    torch.manual_seed(int(seed))
    return nn.Sequential(
        nn.Linear(width, 64),
        nn.ReLU(),
        nn.Linear(64, 64),
        nn.ReLU(),
        nn.Linear(64, actions),
    )


def continuation(scores, mask, method):
    """Hard maximum or entropy-regularized value relative to uniform legal moves."""
    k = mask.sum(-1).clamp_min(1)
    z = scores.masked_fill(~mask, -1e5)
    if method == "hard":
        v = z.max(-1).values
    else:
        v = TEMPERATURE * (torch.logsumexp(z / TEMPERATURE, -1) - k.log())
    return torch.where(mask.any(-1), v, 0.0)


def components(net, later, g, rows, actions, method):
    state = g.root[rows]
    mask = g.legal[state]
    z = net(g.x[state])
    q = z.gather(1, actions[:, None]).squeeze(1)
    p = g.frequency[rows, actions]
    if method == "frequency":
        return (q - p).square()
    if method in ("path", "teacher"):
        return (q - getattr(g, method)[rows, actions]).square()
    ce = -(
        g.frequency[rows]
        * torch.log_softmax(
            (z / (TEMPERATURE if method == "inverse" else 1)).masked_fill(~mask, -1e5),
            -1,
        )
    ).sum(-1)
    if method == "clone":
        return ce
    c = g.child[rows, actions]
    legal_reply = g.legal[c]
    n = legal_reply.sum(-1).clamp_min(1)
    if method == "terminal":
        other = (later(g.x[c]) * legal_reply).sum(-1) / n
        target = torch.where(legal_reply.any(-1), -GAMMA * other, p.sqrt())
        return (q - target).square()
    following = g.reply[rows, actions]
    v = continuation(later(g.x[following]), g.legal[following], method)
    future = GAMMA**2 * (v * legal_reply).sum(-1) / n
    reward = q - future
    if method == "inverse":
        return ce + 0.25 * reward.square()
    # Balanced demonstration (+1) and uniform exploration (0). Caller samples
    # legal actions uniformly, hence k*p is the demonstration importance weight.
    return 0.5 * (mask.sum(1) * p * (reward - 1).square() + reward.square())


def evaluation_loss(net, g, ids, method):
    with torch.no_grad():
        mask = g.legal[g.root[ids]].numpy()
        i, a = np.where(mask)
        weight = (
            g.frequency[ids[i], a].numpy()
            if method == "inverse"
            else 1 / mask.sum(1)[i]
        )
        total = 0.0
        for off in range(0, len(a), 512):
            part = slice(off, off + 512)
            values = components(
                net, net, g, ids[i[part]], torch.as_tensor(a[part]), method
            )
            total += float(weight[part] @ values.double().numpy())
    return total / len(ids)


def train(g, train_ids, valid_ids, seed, method):
    start = perf_counter()
    rng = np.random.default_rng(seed)
    net = network(g.x.shape[1], g.legal.shape[1], seed)
    target = deepcopy(net).requires_grad_(False)
    opt = torch.optim.Adam(net.parameters(), lr=0.002)
    best = None
    curve = []
    for step in range(1, 321):
        rows = rng.choice(train_ids, 96)
        legal = g.legal[g.root[rows]].numpy()
        if method == "inverse":
            actions = g.frequency[rows].argmax(1)
        else:
            actions = torch.from_numpy(
                np.where(legal, rng.random(legal.shape), -1).argmax(1)
            )
        loss = components(
            net, net if method == "inverse" else target, g, rows, actions, method
        ).mean()
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 5)
        opt.step()
        if step % 20 == 0:
            target.load_state_dict(net.state_dict())
        if step in (80, 160, 320):
            val = evaluation_loss(net, g, valid_ids, method)
            curve.append((step, val))
            if best is None or val < best[0]:
                best = val, step, deepcopy(net).requires_grad_(False)
    val, step, fitted = best
    return fitted, dict(
        step=step,
        training_loss=evaluation_loss(fitted, g, train_ids, method),
        validation_loss=val,
        curve=curve,
        training_seconds=perf_counter() - start,
    )
