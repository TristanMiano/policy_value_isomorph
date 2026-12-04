"""Two bounded motors driving one joint. The load feels the sum of the two torques."""

from __future__ import annotations

import numpy as np

from .continuous_adapter import ContinuousAdapter, History, Vector
from .pendulum import advance, teacher


def allocate(total: float, left_first: bool) -> Vector:
    """Apply as much of the signed desired torque as possible with the preferred motor."""
    if not -2 <= total <= 2:
        raise ValueError("infeasible net torque")
    first = float(np.clip(total, -1, 1))
    return (first, total - first) if left_first else (total - first, first)


def robot(left_first: bool) -> ContinuousAdapter:
    def command(h: History) -> Vector:
        return allocate(float(teacher(np.asarray(h.observations[-1]))), left_first)

    def transition(h: History, motors: Vector) -> Vector:
        result, _ = advance(np.asarray(h.observations[-1]), sum(motors))
        return tuple(map(float, result))

    return ContinuousAdapter(((-1.0, 1.0), (-1.0, 1.0)), command, transition)


def enumeration() -> dict:
    """Exact finite set of matched first actions followed by the same feedback controller."""
    motors = [-1.0, -0.5, 0.0, 0.5, 1.0]
    pairs = [(left, right) for left in motors for right in motors]
    equivalent = [(a, b) for i, a in enumerate(pairs) for b in pairs[:i] if sum(a) == sum(b)]
    largest_path = largest_reward = largest_distance = largest_effort = 0.0
    left, right = robot(True), robot(False)
    for angle in (-1.0, 0.0, 1.0):
        for speed in (-1.0, 0.0, 1.0):
            start = History(((angle, speed),))
            for a, b in equivalent:
                h, k = start, start
                ra = rb = 0.0
                for step in range(12):
                    u = a if step == 0 else left.action(h)
                    v = b if step == 0 else right.action(k)
                    _, r = advance(np.array(h.observations[-1]), sum(u))
                    _, s = advance(np.array(k.observations[-1]), sum(v))
                    ra, rb = ra + float(r), rb + float(s)
                    h, k = left.transition(h, u), right.transition(k, v)
                    largest_path = max(
                        largest_path,
                        float(np.linalg.norm(np.subtract(h.observations[-1], k.observations[-1]))),
                    )
                largest_reward = max(largest_reward, abs(ra - rb))
                largest_distance = max(largest_distance, float(np.linalg.norm(np.subtract(a, b))))
                largest_effort = max(
                    largest_effort, abs(sum(x * x for x in a) - sum(y * y for y in b))
                )
    return dict(
        initial_states=9,
        motor_pairs=len(pairs),
        distinct_net_commands=len(set(map(sum, pairs))),
        equal_net_pairs_per_state=len(equivalent),
        episodes_per_pair=2,
        steps=12,
        max_motor_command_distance=largest_distance,
        max_state_distance=largest_path,
        max_return_difference=largest_reward,
        max_first_step_squared_motor_effort_difference=largest_effort,
    )
