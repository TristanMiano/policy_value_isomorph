"""Run the reward-blind detour on archived original players, splits and paired external games."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import gzip
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from policy_value_isomorph.inverse_value import (
    GAMMA,
    METHODS,
    TEMPERATURE,
    Transitions,
    train,
)
from policy_value_isomorph.inverse_afterstate import EXTRA, train_afterstate
from policy_value_isomorph.phase_v_study import masks as connect_masks
from policy_value_isomorph.phase_iv_game import (
    game as finite_game,
    seed as small_seed,
    OUT as SMALL,
)
from policy_value_isomorph.phase_iv_source import actors
from policy_value_isomorph.phase_iv_metrics import Evaluation
from policy_value_isomorph.phase_iv_fit import masks, selected
from policy_value_isomorph.phase_v import (
    OUT as LARGE,
    SIZE,
    install_source,
    native,
    seed,
    fit_table,
)

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "experiments/inverse_value"
REFERENCE = ROOT / "experiments/visit_utility/cells/refinement"
BASES = {
    "original": "original",
    "reference/V/copies/direct": "direct_V",
    "reference/Q/copies/direct": "direct_Q",
    "V/uniform_both/sqrt_last_90/paths64": "vnm_V",
    "Q/uniform_both/sqrt_last_90/paths64": "vnm_Q",
    "reference/V/guarded_mixture/hybrid/paths16": "supplied_V",
}


def cc_inputs(states):
    s = np.asarray(states, dtype=np.uint64)
    who = s[:, 2].astype(int)
    shifts = np.array(
        [7 * col + row for col in range(7) for row in range(6)], dtype=np.uint64
    )
    me, other = (s[np.arange(len(s)), j, None] for j in (who, 1 - who))
    return np.column_stack(((me >> shifts) & 1, (other >> shifts) & 1, who)).astype(
        np.float32
    )


def terminal_target(b, last_score):
    result = np.zeros_like(last_score)
    mean = np.zeros(b.n)
    for ids in reversed(b.layers):
        c = b.child[ids]
        result[ids] = (
            np.where(b.ends[c], last_score[ids], -GAMMA * mean[c]) * b.legal[ids]
        )
        mean[ids] = (result[ids] * b.uniform[ids]).sum(1)
    return result


def exact_targets(b, source):
    """Evaluator's targets. No true game rewards enter any of these calculations."""
    optimum = {m: np.zeros_like(source) for m in ("hard", "soft")}
    future = {m: np.zeros(b.n) for m in optimum}
    k = b.legal.sum(1)
    for ids in reversed(b.layers):
        c = b.child[ids]
        reward = source[ids] * (k[ids] / (1 + k[ids]))[:, None]
        for m in optimum:
            after_reply = (future[m][b.child] * b.uniform).sum(1)
            z = reward + GAMMA**2 * after_reply[c]
            optimum[m][ids] = np.where(b.legal[ids], z, 0)
            peak = np.where(b.legal[ids], z, -np.inf).max(1)
            future[m][ids] = peak
            if m == "soft":
                future[m][ids] += TEMPERATURE * np.log(
                    (np.exp((z - peak[:, None]) / TEMPERATURE) * b.uniform[ids]).sum(1)
                )
    return {"terminal": terminal_target(b, source), **optimum}


def play_panel(engine, net, pairs):
    """Play the archive's exact openings and opponent random streams in batches."""
    cases = [
        (s, seat, opponent, u, False) for s, opponent, u in pairs for seat in (0, 1)
    ]
    cases += [(s, 0, opponent, u, True) for s, opponent, u in pairs]
    states = [s for s, *_ in cases]
    ended = np.zeros(len(states), dtype=bool)
    score = np.zeros(len(states))
    for ply in range(1, 44):
        pending = []
        for i in np.flatnonzero(~ended):
            s = states[i]
            _, seat, opp, salt, mirror = cases[i]
            if not engine.legal(s):
                ended[i] = True
                score[i] = engine.outcome(s) * (1 - 2 * seat)
            elif mirror or s[2] == seat:
                pending.append(i)
            else:
                a = engine.panel_reply(s, opp, salt, ply)
                states[i] = engine.next(s, a)
        if pending:
            boards = [states[i] for i in pending]
            mask = np.array([engine.legal(s) for s in boards])[:, None] & (
                1 << np.arange(7)
            )
            z = net(torch.from_numpy(cc_inputs(boards))).detach().numpy()
            for i, a in zip(pending, np.where(mask, z, -np.inf).argmax(1), strict=True):
                states[i] = engine.next(states[i], int(a))
        if ended.all():
            break
    assert ended.all()
    external, own = score[: 2 * len(pairs)], score[2 * len(pairs) :]

    def as_wdl(x):
        return (x[:, None] == [1, 0, -1]).mean(0)

    both = as_wdl(own)
    return as_wdl(external), (both + both[::-1]) / 2, external.astype(int).tolist()


def run(job):
    game, block, run_stage = job
    repair = run_stage in ("repair", "control")
    torch.set_num_threads(1)
    stage = "discovery" if block < 8 else "confirmation"
    arch = json.load(gzip.open(REFERENCE / stage / game / f"block_{block:02}.json.gz"))
    result = {"game": game, "block": block, "rows": [], "examples": []}
    if game == "tictactoe":
        b = finite_game()
        folder = SMALL / f"block_{block:02}"
        logits, src, opponents = actors(block + 21100, folder)
        source = src["fixed"]
        ev = Evaluation(source, opponents)
        cells = np.array([s.board for s in b.states]) * b.side[:, None]
        inputs = np.column_stack((cells == 1, cells == -1, b.side == -1)).astype(
            np.float32
        )
        targets = exact_targets(b, source)
        root_states = list(range(b.n))

        def encode(states):
            return inputs[states]

        data = np.load(folder / "baseline.npz")
    else:
        folder = LARGE / game / f"block_{block:02}"
        engine = native().Engine(False)
        install_source(engine, folder)
        rng = np.random.default_rng(seed(game, block, 314))
        for opp in (9, 10):
            engine.set(opp, True, 0, rng.normal(0, 0.1, SIZE))

        @lru_cache(maxsize=200000)
        def legal(s):
            return (engine.legal(s) & (1 << np.arange(7))) != 0

        @lru_cache(maxsize=200000)
        def advance(s, a):
            return tuple(engine.next(s, a))

    for k in (0, 1):
        if game == "tictactoe":
            counts = b.dense(data[f"fixed_{k}_counts"])
            part = b.split(block, k)
            test = np.flatnonzero((part == 2) & ~b.ends)
            graph = Transitions.build(
                root_states,
                counts,
                encode,
                lambda i: b.legal[i],
                lambda i, a: int(b.child[i, a]),
            )
            cells = np.column_stack(([s.board for s in b.states], b.side))
            teacher_x = np.column_stack(
                (cells[b.parent], cells[b.after], np.eye(9)[b.cell])
            )
            truth = logits[test]
            mass = np.full(len(test), 1 / len(test))
        else:
            with np.load(folder / f"data_{k}_0.npz") as d:
                root_states = list(map(tuple, d["states"].tolist()))
                counts, part = d["counts"], d["partition"]
                sel = d["equal"] > 0
                test, mass = d["test"][sel], d["equal"][sel].astype(float)
            mass /= mass.sum()
            graph = Transitions.build(root_states, counts, cc_inputs, legal, advance)
            held_states = [root_states[i] for i in test]
            truth = engine.raw_scores(held_states, 0)
            # Independent path batches for an independent-noise squared-error estimate.
            target_a, target_b = [
                engine.terminal_returns(
                    held_states, seed(game, block, j, k), 32, 0, [], []
                )
                for j in (850, 851)
            ]
        tr = np.flatnonzero((part == 0) & (counts.sum(1) > 0))
        va = np.flatnonzero((part == 1) & (counts.sum(1) > 0))
        assert np.all((counts[tr] > 0).sum(1) == 1)
        assert not set(test) & set(tr)
        legal_test = graph.legal[graph.root[test]].numpy()
        source_pick = np.where(legal_test, truth, -np.inf).argmax(1)
        mask_alt = legal_test.copy()
        mask_alt[np.arange(len(test)), source_pick] = False
        eligible = mask_alt.any(1)
        freq = graph.frequency.numpy()
        if game == "tictactoe":
            observed = b.uniform.copy()
            observed[tr] = freq[tr]
            path_values = terminal_target(b, observed)
        else:
            path_values = engine.terminal_returns(
                root_states,
                seed(game, block, 852, k),
                16,
                1,
                [root_states[i] for i in tr],
                counts[tr].argmax(1).tolist(),
            )
            teacher_x = engine.features(root_states, True, 2)
        graph.path = torch.tensor(path_values, dtype=torch.float32)
        if run_stage == "control":
            constant_values = (
                terminal_target(b, np.full_like(source, np.sqrt(0.5), dtype=float))
                if game == "tictactoe"
                else engine.terminal_returns(
                    root_states, seed(game, block, 852, k), 16, 3, [], []
                )
            )
            graph.constant = torch.tensor(constant_values, dtype=torch.float32)
        for f in (0, 1):
            baselines = [
                r
                for r in arch["rows"]
                if r["split"] == k and r["fit"] == f and r["method"] in BASES
            ]
            for r in baselines:
                wins, draws, losses = r["wdl"]
                current = dict(
                    split=k,
                    fit=f,
                    method=BASES[r["method"]],
                    agreement=r["agreement"],
                    win=wins,
                    draw=draws,
                    loss=losses,
                    points=wins - losses,
                )
                if "self_wdl" in r:
                    current.update(
                        self_win=r["self_wdl"][0], self_draw=r["self_wdl"][1]
                    )
                result["rows"].append(current)
            init = (
                small_seed(block, 855, k, f)
                if game == "tictactoe"
                else seed(game, block, 855, k, f)
            )
            if game == "tictactoe":
                fit_mask, val_mask, _ = masks(part, "Q")
                pred, _ = selected(
                    teacher_x,
                    freq[b.legal],
                    fit_mask,
                    val_mask,
                    small_seed(block, 52, k, f),
                )
                teach_values = terminal_target(b, b.dense(np.sqrt(pred.clip(0, 1))))
                deployed_values = teach_values[test]
            else:
                keep = graph.legal[graph.root].numpy()
                weights, _, _ = fit_table(
                    teacher_x,
                    freq,
                    keep & np.isin(np.arange(len(counts)), tr)[:, None],
                    keep & np.isin(np.arange(len(counts)), va)[:, None],
                    seed(game, block, 42, k, f),
                )
                engine.set(2, True, 2, weights)
                teach_values = engine.terminal_returns(
                    root_states, seed(game, block, 853, k, f), 16, 2, [], []
                )
                deployed_values = engine.terminal_returns(
                    held_states, seed(game, block, 316, k, f), 64, 2, [], []
                )
            graph.teacher = torch.tensor(teach_values, dtype=torch.float32)
            deployed_move = np.where(
                legal_test, np.round(deployed_values, 12), -np.inf
            ).argmax(1)
            baseline_q = next(r for r in baselines if BASES[r["method"]] == "vnm_Q")
            np.testing.assert_allclose(
                mass @ (deployed_move == source_pick),
                baseline_q["agreement"],
                atol=1e-12,
            )
            if repair:
                if game == "tictactoe":
                    v_train, v_val, _ = masks(part, "V")
                    v_masks = b.dense(v_train), b.dense(v_val)
                else:
                    _, v_masks = connect_masks(
                        engine,
                        root_states,
                        part,
                        graph.legal[graph.root].numpy(),
                        counts,
                    )
            methods = {"repair": EXTRA, "control": ("line_constant",)}.get(run_stage, METHODS)
            for method in methods:
                if repair:
                    fitted, log = train_afterstate(
                        graph, method, game, init, tr, va, *v_masks
                    )
                else:
                    fitted, log = train(graph, tr, va, init, method)
                x = graph.x[graph.root]
                start = perf_counter()
                scores = fitted(x).detach().numpy()
                elapsed = perf_counter() - start
                z = scores[test]
                pick = np.where(legal_test, z, -np.inf).argmax(1)
                replacement = np.where(mask_alt, z, -np.inf).argmax(1)
                others = np.where(mask_alt, truth, -np.inf).argmax(1)
                metrics = dict(
                    split=k,
                    fit=f,
                    method=method,
                    seed=init,
                    training_boards=len(tr),
                    validation_boards=len(va),
                    test_boards=len(test),
                    training_visits=int(counts[tr].sum()),
                    agreement=float(mass @ (pick == source_pick)),
                    fit_agreement=float(
                        np.mean(
                            np.where(
                                graph.legal[graph.root[tr]], scores[tr], -np.inf
                            ).argmax(1)
                            == counts[tr].argmax(1)
                        )
                    ),
                    replacement=float(
                        np.average(
                            (replacement == others)[eligible], weights=mass[eligible]
                        )
                    ),
                    replacement_boards=int(eligible.sum()),
                    microseconds_per_board=elapsed / len(x) * 1e6,
                    **log,
                )
                metrics["planner_agreement"] = float(mass @ (pick == deployed_move))
                terminal_method = method in (
                    "terminal",
                    "path",
                    "teacher",
                    "line_V",
                    "line_Q",
                    "line_teacher",
                    "line_constant",
                )
                if terminal_method:
                    metrics["planner_mse"] = float(
                        mass
                        @ (
                            ((z - deployed_values) ** 2 * legal_test).sum(1)
                            / legal_test.sum(1)
                        )
                    )
                if game == "tictactoe":
                    law = b.greedy(scores)
                    seats = ev.outcomes(law)[:, :-1]
                    wins, draws, losses = seats.mean(0).T @ ev.weights
                    own = b.endings(law, law)[0]
                    self_rates = (own + own[::-1]) / 2
                    target_kind = "terminal" if terminal_method else method
                    if target_kind in targets:
                        err = (z - targets[target_kind][test]) ** 2
                        metrics["return_mse"] = float(
                            mass @ ((err * legal_test).sum(1) / legal_test.sum(1))
                        )
                        optimal = np.where(
                            legal_test, targets[target_kind][test], -np.inf
                        )
                        metrics["return_regret"] = float(
                            mass
                            @ (optimal.max(1) - optimal[np.arange(len(test)), pick])
                        )
                else:
                    pairs = next(
                        r["pairs"]
                        for r in arch["cases"]
                        if r["split"] == k and r["fit"] == f
                    )
                    (wins, draws, losses), self_rates, played = play_panel(
                        engine, fitted, pairs
                    )
                    metrics["external_results"] = played
                    if terminal_method:
                        for name, err in (
                            ("return_mse", (z - target_a) * (z - target_b)),
                            ("mc_target_noise", ((target_a - target_b) / 2) ** 2),
                        ):
                            metrics[name] = float(
                                mass @ ((err * legal_test).sum(1) / legal_test.sum(1))
                            )
                metrics.update(
                    win=float(wins),
                    draw=float(draws),
                    loss=float(losses),
                    points=float(wins - losses),
                    self_win=float(self_rates[0]),
                    self_draw=float(self_rates[1]),
                )
                result["rows"].append(metrics)
                if block == 8 and k == f == 0:
                    weight_dir = OUT / "models" / game
                    weight_dir.mkdir(parents=True, exist_ok=True)
                    np.savez_compressed(
                        weight_dir / f"{method}.npz",
                        **{key: v.numpy() for key, v in fitted.state_dict().items()},
                    )
                    for label, ids in (("fitted", tr), ("withheld", test)):
                        for i in ids:
                            mask = graph.legal[graph.root[i]].numpy()
                            if (
                                counts[i].sum()
                                and counts[i].argmax()
                                != np.where(mask, scores[i], -np.inf).argmax()
                            ):
                                result["examples"].append(
                                    dict(
                                        method=method,
                                        split=label,
                                        board=list(b.states[i].board)
                                        if game == "tictactoe"
                                        else list(root_states[i]),
                                        visits=int(counts[i].sum()),
                                        counts=counts[i][mask].astype(int).tolist(),
                                        legal=np.flatnonzero(mask).tolist(),
                                        scores=scores[i][mask].astype(float).tolist(),
                                    )
                                )
                                break
    path = (OUT / run_stage if repair else OUT) / game / f"block_{block:02}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(result, allow_nan=False, separators=(",", ":")) + "\n")
    tmp.replace(path)
    return game, block


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("pilot", "confirm", "repair", "control"))
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    games = ("tictactoe", "connect4")
    planned = (
        {g: list(range(6)) for g in games}
        if args.stage == "pilot"
        else json.loads((OUT / "design.json").read_text())["confirmation_blocks"]
    )
    folder = OUT / args.stage if args.stage in ("repair", "control") else OUT
    jobs = [
        (g, b, args.stage)
        for g in games
        for b in planned[g]
        if args.force or not (folder / g / f"block_{b:02}.json").exists()
    ]
    with ProcessPoolExecutor(args.workers) as pool:
        for game, b in pool.map(run, jobs):
            print(game, b, flush=True)
