"""Enumerate the uniform opponent's moves for every direct tic-tac-toe descendant."""

import argparse
import time
import numpy as np
import torch

from ix_extension_calibrate import tic_tables
from ix_extension_data import FIT, OUT, prepare, tic_states
from ix_extension_train import array, linear_reader, representations
from phase_ix_fit import DEVICE, restore, tensor


@torch.no_grad()
def evaluate(g, terminal, flow, actions, roots, seats):
    """Reverse board-depth order. The focal player follows its fitted deterministic actions."""
    shape = (len(actions), *terminal.shape)
    values = torch.as_tensor(terminal, device=DEVICE).expand(shape).clone()
    actions = tensor(actions, torch.long)
    for ply in reversed(range(9)):
        p = np.flatnonzero((g.ply == ply) & ~g.end)
        who = ply % 2
        legal = tensor(g.legal[p])
        child = tensor(g.child[p], torch.long)
        action = actions[:, :, p]
        chosen = torch.gather(
            child[None, None].expand(*action.shape, 9), -1, action[:, :, :, None]
        ).squeeze(-1)
        new = values[:, :, :, who].gather(2, chosen)
        pay = tensor(flow[p, :, who].transpose(2, 0, 1))
        new[:, 16:19] += (
            pay.expand(len(actions), -1, -1, -1)
            .gather(-1, action[:, 16:19, :, None])
            .squeeze(-1)
        )
        values[:, :, p, who] = new
        opp = 1 - who
        averaged = (values[:, :, child, opp] * legal).sum(-1) / legal.sum(-1)
        pay = tensor(flow[p, :, opp].transpose(2, 0, 1))
        averaged[:, 16:19] += (pay * legal).sum(-1) / legal.sum(-1)
        values[:, :, p, opp] = averaged
    return array(values[:, :, roots, seats])


@torch.no_grad()
def enumerate_group(
    b: int, arm: str, retry_differences: bool = False, rebuild: bool = False
) -> None:
    game = "tictactoe"
    d = OUT / game / f"b{b:03d}" / arm
    dest = d / "enumerated.npz"
    original = None
    if dest.exists():
        with np.load(dest) as saved:
            if not rebuild and (
                not retry_differences or not int(saved["refitted_case_differences"])
            ):
                return
            original = dict(saved)
    engine, data = prepare(game, b)
    g, term, flow = tic_tables(engine)
    nets = {
        n: restore(d / (n + ".npz")) for n in ("single", "shared_matched", "shared_all")
    }
    x = tensor(data["x"])
    mask = tensor(data["mask"])
    q = tensor(data["exact" if arm == "exact" else "q"])
    reps = representations(x, mask, game, b, nets)
    states = tic_states()
    lookup = {tuple(s): i for i, s in enumerate(states)}
    roots = np.vstack(
        [data["cases"][:96], data["roots"][FIT:], engine.initial(), engine.initial()]
    ).astype(np.uint64)
    ids = np.array([lookup[tuple(s)] for s in roots])
    seats = roots[:, 2].astype(int)
    seats[-2:] = [0, 1]
    records = []
    choices = []
    diffs = 0
    with np.load(d / "results.npz") as raw:
        targets = np.arange(44)
        played = raw["direct"]
        assert list(reps) == list(raw["sources"])
        for j, (name, (features, base)) in enumerate(reps.items()):
            head, _ = linear_reader(
                features, q, mask, np.arange(128), np.arange(FIT, len(x))
            )
            layers = base + [head]
            replay = engine.play(
                layers, targets, data["cases"], data["seats"], data["keys"]
            )
            diffs += np.count_nonzero(np.any(replay != played[j], axis=2))
            choices.append(engine.direct_choices(layers, 44, states))
    for start in range(0, len(choices), 5):
        records.extend(
            evaluate(g, term, flow, np.stack(choices[start : start + 5]), ids, seats)
        )
    scores = np.asarray(records)
    estimates = dict(
        held96=scores[:, :, :96].mean(-1),
        held192=scores[:, :, 96:-2].mean(-1),
        initial=scores[:, :, -2:].mean(-1),
    )
    extra = {}
    if original is not None:
        previous_count = int(original["refitted_case_differences"])
        if diffs > previous_count:
            raise ValueError(
                f"Replay of {b}/{arm} differs on {diffs} games (previous {previous_count})"
            )
        if diffs == previous_count and all(
            np.array_equal(original[k], v) for k, v in estimates.items()
        ):
            return
        print(b, arm, "refit discrepancies", previous_count, "to", diffs, flush=True)
        extra["first_refit_differences"] = original.get(
            "first_refit_differences", original["refitted_case_differences"]
        )
        extra["previous_held96"] = original.get("previous_held96", original["held96"])
    staging = dest.with_suffix(".part.npz")
    np.savez_compressed(
        staging,
        **estimates,
        refitted_case_differences=diffs,
        replay_cases=played.shape[0] * played.shape[1] * played.shape[2],
        **extra,
    )
    staging.replace(dest)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("begin", type=int)
    p.add_argument("end", type=int)
    p.add_argument("--follow", action="store_true")
    p.add_argument(
        "--retry-differences",
        action="store_true",
        help="Recheck refits against the original archived game records",
    )
    p.add_argument(
        "--rebuild-tables",
        action="store_true",
        help="Independently refit, replay and enumerate every move table in the range",
    )
    args = p.parse_args()
    torch.set_num_threads(1)
    for b in range(args.begin, args.end + 1):
        for arm in ("sampled", "exact"):
            path = OUT / "tictactoe" / f"b{b:03d}" / arm / "results.npz"
            while args.follow and (
                not path.exists() or time.time() - path.stat().st_mtime < 3
            ):
                time.sleep(4)
            enumerate_group(b, arm, args.retry_differences, args.rebuild_tables)
