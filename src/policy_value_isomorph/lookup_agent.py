"""A local structured-call agent with a hidden two-cell store and exact physical outcomes."""

from dataclasses import dataclass, replace
from fractions import Fraction as F
from itertools import product
from random import Random


@dataclass(frozen=True, order=True)
class Call:
    name: str
    argument: int

    def __post_init__(self):
        if self.name not in ("read", "answer") or self.argument not in (0, 1):
            raise ValueError("unknown tool or argument")

    @property
    def label(self):
        return f"{self.name}({self.argument})"


@dataclass(frozen=True)
class LookupHistory:
    target: int
    wording: int
    reading: tuple[int, int] | None = None
    answer: int | None = None

    def __post_init__(self):
        if self.target not in (0, 1) or self.wording not in (0, 1):
            raise ValueError("invalid request")
        if self.reading is not None and (
            len(self.reading) != 2 or any(i not in (0, 1) for i in self.reading)
        ):
            raise ValueError("invalid reply")
        if self.answer not in (None, 0, 1):
            raise ValueError("invalid answer")


ANSWERS = tuple(Call("answer", i) for i in (0, 1))
READS = tuple(Call("read", i) for i in (0, 1))
WORLDS = {
    world: (F(1, 4) if world[0] else F(3, 4)) * (F(3, 4) if world[1] else F(1, 4))
    for world in product(range(2), repeat=2)
}
READ_COST = F(1, 10)


def available(h):
    if h.answer is not None:
        return ()
    return ANSWERS if h.reading is not None else ANSWERS + READS


def transition(h, call, world):
    if call not in available(h) or world not in WORLDS:
        raise ValueError("unavailable call or world")
    if call.name == "read":
        return replace(h, reading=(call.argument, world[call.argument])), -READ_COST
    return replace(h, answer=call.argument), F(call.argument == world[h.target])


def posterior(h):
    items = {
        w: p for w, p in WORLDS.items() if h.reading is None or w[h.reading[0]] == h.reading[1]
    }
    return {w: p / sum(items.values()) for w, p in items.items()}


class LookupAgent:
    @property
    def capabilities(self):
        return frozenset({"action", "sample", "constrained", "probabilities", "logits"})

    def encode(self, h):
        return (h.target, h.wording, *(h.reading or (-1, -1)), -1 if h.answer is None else h.answer)

    def probabilities(self, h):
        if not available(h):
            raise ValueError("terminal history")
        if h.reading is None:
            w = {
                READS[h.target]: 9 if h.wording == 0 else 4,
                READS[1 - h.target]: 2,
                ANSWERS[h.target]: 5 if h.wording == 0 else 7,
                ANSWERS[1 - h.target]: 1,
            }
        elif h.reading[0] == h.target:
            w = {ANSWERS[h.reading[1]]: 9, ANSWERS[1 - h.reading[1]]: 1}
        else:
            w = {ANSWERS[h.target]: 7, ANSWERS[1 - h.target]: 3}
        return {a: F(w[a], sum(w.values())) for a in available(h)}

    def logits(self, h):
        from math import log

        return {a: log(p) for a, p in self.probabilities(h).items()}

    def constrained(self, h, menu, rng=None):
        if not menu or len(set(menu)) != len(menu) or not set(menu) <= set(available(h)):
            raise ValueError("invalid tool menu")
        return max(sorted(menu), key=self.probabilities(h).__getitem__)

    def action(self, h):
        return self.constrained(h, available(h))

    def sample(self, h, rng: Random):
        law = self.probabilities(h)
        return rng.choices(list(law), weights=list(law.values()))[0]


def call_values(h, continuation):
    """Force each legal call, then use continuation(observed history) at the final decision."""
    result = {}
    for call in available(h):
        value = F(0)
        for world, prob in posterior(h).items():
            child, reward = transition(h, call, world)
            if child.answer is None:
                reward += sum(
                    p * transition(child, a, world)[1] for a, p in continuation(child).items()
                )
            value += prob * reward
        result[call] = value
    return result


def best_answer(h):
    if h.reading is None:
        raise ValueError("requires a returned observation")
    bit = h.reading[1] if h.reading[0] == h.target else h.target
    return {ANSWERS[bit]: F(1)}


def histories():
    for target, wording in product(range(2), repeat=2):
        yield LookupHistory(target, wording)
        for reading in product(range(2), repeat=2):
            yield LookupHistory(target, wording, reading)


def atlas():
    """Every legal call at every reachable decision history, conditional on the observed reply."""
    agent = LookupAgent()
    rows = []
    for h in histories():
        law = agent.probabilities(h)
        native = call_values(h, agent.probabilities)
        optimal = call_values(h, best_answer)
        for call in available(h):
            rows.append(
                dict(
                    target=h.target,
                    wording=h.wording,
                    reading=h.reading,
                    call=call.label,
                    original_probability=str(law[call]),
                    cost=str(READ_COST if call.name == "read" else F(0)),
                    return_native=str(native[call]),
                    return_best=str(optimal[call]),
                )
            )
    return rows
