"""Sampling recoveries on the tiny generator and on fixed finite language/agent panels."""

from dataclasses import replace
from itertools import combinations
import numpy as np
from scipy.special import softmax

from .lookup_agent import (
    LookupAgent,
    READS,
    WORLDS,
    available,
    best_answer,
    call_values,
    histories,
    transition,
)
from .sequence_policy import ColorSource
from .token_recovery import joint, law, partition, token_scores, tv

TEMPERATURES = (0.5, 1.0, 2.0)


def sampling_block(seed):
    native = law(ColorSource(seed).table())
    rows = []
    for split in range(2):
        ds = seed + 100 + split * 10
        test = partition(ds)[2]
        p = native[test]
        root = p[:, :, 0, :].argmax(-1)
        allowed = np.arange(4) != root[..., None]
        for init in range(2):
            init_seed = ds + 2 + init
            results = {}
            for method in ("pairs", "draws"):
                fitted, loss = token_scores(native, method, ds, init_seed)
                logits = fitted[test]
                for t in TEMPERATURES:
                    q = softmax(logits / t, axis=-1)
                    strings = joint(q).reshape(-1, 2, 16)
                    points = np.take_along_axis(
                        strings, test[:, None, None].repeat(2, axis=1), axis=-1
                    )[..., 0]
                    removed = law(q[:, :, 0, :] * allowed)
                    native_removed = law(p[:, :, 0, :] * allowed)
                    first = test // 4
                    second = test % 4
                    after_removal = np.stack(
                        [
                            removed[i, :, a] * q[i, :, a + 1, b]
                            for i, (a, b) in enumerate(zip(first, second))
                        ]
                    )
                    results[f"{method}_{t:g}"] = dict(
                        training_mse=loss,
                        sequence_tv=float(tv(strings, joint(p).reshape(-1, 2, 16)).mean()),
                        task_points=float(points.mean()),
                        removal_task_points=float(after_removal.mean()),
                        removed_root_tv=float(tv(removed, native_removed).mean()),
                        wording_points_change=float((points[:, 1] - points[:, 0]).mean()),
                    )
            rows.append(
                dict(
                    split=split,
                    init=init,
                    data_seed=ds,
                    init_seed=init_seed,
                    test=test.tolist(),
                    metrics=results,
                )
            )
    return dict(seed=seed, rows=rows)


def choice(scores, ids, allowed=None):
    eligible = range(len(scores)) if allowed is None else allowed
    return min(eligible, key=lambda i: (-scores[i], ids[i]))


def ordinal_scores(favorite, pair_wins, mode):
    if mode == "favorite":
        w = np.full(len(pair_wins), 0.5)
        w[favorite] += 1
    elif mode == "pairs":
        w = 1 + np.asarray(pair_wins)
    else:
        raise ValueError(mode)
    return np.log(w)


def decode(scores, ids, temperature, offered=None):
    """Remove unavailable choices first, including for the deterministic highest-score rule."""
    offered = list(range(len(scores))) if offered is None else list(offered)
    result = np.zeros(len(scores))
    if temperature == 0:
        result[choice(scores, ids, offered)] = 1.0
    else:
        result[offered] = softmax(np.asarray(scores)[offered] / temperature)
    return result


def language_panel(panel):
    rows = panel["rows"]
    ids = panel["token_ids"]
    p = law(np.asarray([r["native_mass"] for r in rows]))
    results = []
    for mode in ("favorite", "pairs", "native"):
        logits = np.asarray(
            [
                r["logits"]
                if mode == "native"
                else ordinal_scores(r["favorite"], r["pair_wins"], mode)
                for r in rows
            ]
        )
        for t in (0.0, *TEMPERATURES):
            q = np.stack([decode(z, ids, t) for z in logits])
            scores = []
            for i, r in enumerate(rows):
                offered = [j for j in range(4) if j != r["favorite"]]
                predicted = choice(logits[i], ids, offered)
                probs = decode(logits[i], ids, t, offered)[offered]
                post = probs[offered.index(r["answer"])] if r["answer"] in offered else 0.0
                score = dict(
                    task_points=q[i, r["answer"]],
                    token_tv=tv(p[i], q[i]),
                    removal_choice=int(predicted == r["removed_reply"]),
                    removal_points=post,
                    removal_tv=tv(probs, law(p[i, offered])),
                    rank_agreement=np.mean(
                        [
                            choice(logits[i], ids, (a, b)) == choice(p[i], ids, (a, b))
                            for a, b in combinations(range(4), 2)
                        ]
                    ),
                )
                if r["wording"] == 1:
                    other = next(
                        j
                        for j, s in enumerate(rows)
                        if s["wording"] == 0
                        and s["case"] == r["case"]
                        and s["answer"] == r["answer"]
                    )
                    score["wording_transfer_agreement"] = int(
                        choice(logits[other], ids) == r["favorite"]
                    )
                    score["wording_transfer_tv"] = tv(p[i], q[other])
                scores.append(score)
            result = {
                key: float(np.mean([s[key] for s in scores if key in s]))
                for key in sorted(set().union(*scores))
            }
            results.append(dict(method=mode, temperature=t, **result))
    return dict(
        rows=results,
        mean_native_offered_mass=float(np.mean([sum(r["native_mass"]) for r in rows])),
        offered_mass_range=[float(f([sum(r["native_mass"]) for r in rows])) for f in (min, max)],
        full_favorite_offered=sum(r["full_favorite"] in ids for r in rows),
        prompts=len(rows),
        paraphrase_pairs=len(rows) // 2,
    )


def trajectory_law(h, decision, first_law=None):
    """Joint mass of observed calls and outcomes, including the returned bit after a read."""
    paths = {}
    actions = available(h)
    first = decision(h) if first_law is None else first_law
    for world, weight in WORLDS.items():
        for a, pa in zip(actions, first):
            child, reward = transition(h, a, world)
            if child.answer is None:
                for b, pb in zip(available(child), decision(child)):
                    _, end = transition(child, b, world)
                    key = (a, child.reading, b, int(end))
                    paths[key] = paths.get(key, 0.0) + float(weight) * pa * pb
            else:
                key = (a, None, None, int(reward))
                paths[key] = paths.get(key, 0.0) + float(weight) * pa
    return paths


def agent_panel():
    agent = LookupAgent()
    all_h = list(histories())
    roots = [h for h in all_h if h.reading is None]

    def native(h):
        return np.array([float(v) for v in agent.probabilities(h).values()])

    evidence = {}
    for h in all_h:
        actions = available(h)
        favorite = actions.index(agent.action(h))
        wins = np.zeros(len(actions))
        for pair in combinations(actions, 2):
            wins[actions.index(agent.constrained(h, pair))] += 1
        v = call_values(h, best_answer)
        evidence[h] = {
            "native": np.log(native(h)),
            "utility": np.array([float(v[a]) for a in actions]),
            "favorite": ordinal_scores(favorite, wins, "favorite"),
            "pairs": ordinal_scores(favorite, wins, "pairs"),
        }
    results = []
    for mode in ("native", "favorite", "pairs", "utility"):
        for t in (0.0, *TEMPERATURES):

            def policy(h):
                return decode(evidence[h][mode], available(h), t)

            values = []
            for h in roots:
                menu = available(h)
                original = agent.action(h)
                alt = [i for i, a in enumerate(menu) if a != original]
                expected = agent.constrained(h, [menu[i] for i in alt])
                favorite = menu[choice(evidence[h][mode], menu, alt)]
                paths = trajectory_law(h, policy)
                native_paths = trajectory_law(h, native)

                def outcomes(dist):
                    correct = sum(m * k[-1] for k, m in dist.items())
                    reads = sum(m for k, m in dist.items() if k[0] in READS)
                    return correct, reads, correct - 0.1 * reads

                correct, reads, net = outcomes(paths)
                restricted = decode(evidence[h][mode], menu, t, alt)
                after = outcomes(trajectory_law(h, policy, restricted))[-1]
                row = dict(
                    task_points=net,
                    correct=correct,
                    reads=reads,
                    removal_points=after,
                    removal_choice=int(favorite == expected),
                    trajectory_tv=0.5 * sum(abs(v - native_paths[k]) for k, v in paths.items()),
                )
                if h.wording == 1:
                    first = replace(h, wording=0)
                    row["wording_transfer_agreement"] = int(
                        menu[choice(evidence[first][mode], menu)] == original
                    )
                    row["wording_transfer_tv"] = tv(policy(first), native(h))
                values.append(row)
            metrics = {
                k: float(np.mean([r[k] for r in values if k in r]))
                for k in sorted(set().union(*values))
            }
            results.append(dict(method=mode, temperature=t, **metrics))
    return dict(
        rows=results, requests=len(roots), worlds=len(WORLDS), decision_histories=len(all_h)
    )
