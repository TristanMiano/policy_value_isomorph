"""Width and legal-menu controls, plus exact removal of Connect Four policy feature families."""

from concurrent.futures import ProcessPoolExecutor
import gzip
import json
import numpy as np
import torch

from checkpoint_i_policies import DEST, shared_boards, audit
from phase_viii_alignment import unique_nonterminal
from phase_viii_analyze import numeric, load_params
from phase_viii_data import data
from phase_viii_fit import OUT, jobs, key, stack
from phase_viii_statistics import stat, holm
from policy_value_isomorph.hidden_units import linear, r2
from policy_value_isomorph.phase_v import seed


def run(job):
    g, b, k, _ = job
    torch.set_num_threads(1)
    d = data(g, b, k)
    train, held = [shared_boards(d, unique_nonterminal(d, x)) for x in d.probes]
    with gzip.open(DEST / g / f"{b}_{k}.json.gz", "rt") as f:
        original = json.load(f)["rows"]["original"]
    rank = np.argsort(-np.array(original["effect"]["influence"]))
    h, t = d.policy[-1][train["child"]], d.policy[-1][held["child"]]
    rng = np.random.default_rng(seed(g, b, 848, k))
    row = {}
    for w in (2, 8):
        for name, ids in (
            ("influential", rank[:w]),
            ("random", rng.choice(t.shape[1], w, replace=False)),
        ):
            reading = audit(h[:, ids], t[:, ids], train, held)
            row[f"{name}{w}/next_choice"] = reading["next_choice"]
            row[f"{name}{w}/outcome_r2"] = reading["outcome_r2"][0]
    legal = held["legal"]
    orig = held["choice"]
    prior = np.bincount(train["choice"], minlength=d.actions)
    row["menu_prior_accuracy"] = np.mean(np.where(legal, prior, -1).argmax(1) == orig)
    row["uniform_accuracy"] = np.mean(1 / legal.sum(1))
    row["forced_share"] = np.mean(legal.sum(1) == 1)
    # Random outcomes are exact in tic-tac-toe. In Connect Four also draw an
    # independent, larger outcome panel for the same previously reserved boards.
    truth = held["y"][:, :1]
    second = truth
    if g == "connect4":
        dist = d.e.ending_chances(
            [d.unique[i] for i in held["child"]], seed(g, b, 854, k), 96
        )
        second = dist[np.arange(len(dist)), 3 + 2 * held["x"][:, -1].astype(int), None]

    def outcome_check(hs, ts):
        target = train["y"][:, :1]
        pred = linear(hs, target, ts)
        return [
            float(r2(v, labels, target.mean(0))[0])
            for v, labels in (
                (pred, truth),
                (pred.clip(0, 1), truth),
                (pred.clip(0, 1), second),
            )
        ]

    for key_name, v in zip(("raw", "bounded", "separate_panel"), outcome_check(h, t)):
        row[f"original/{key_name}"] = v
    for name in ("policy8", "constantV8", "frequencyQ8"):
        outcomes = []
        for f in (0, 1):
            if name == "policy8":
                with np.load(DEST / g / f"{b}_{k}_{f}.npz") as weights:
                    p = [(weights[f"w8_{j}"], weights[f"b8_{j}"]) for j in range(3)]
                xs = [panel["x"] for panel in (train, held)]
            else:
                role = name[:-1]
                with np.load(
                    OUT / "fits" / g / f"{b}_{k}" / f"weights_{f}.npz"
                ) as weights:
                    p = load_params(weights, key(role, 8, 2, False), 2)
                fx = d.fx if role == "frequencyQ" else d.fx[:, :, : -d.actions]
                xf = fx.reshape(-1, fx.shape[-1])
                xs = [xf[panel["edge"]] for panel in (train, held)]
            outcomes.append(outcome_check(*[stack(x, p)[0][-1] for x in xs]))
        for key_name, v in zip(
            ("raw", "bounded", "separate_panel"), np.mean(outcomes, axis=0)
        ):
            row[f"{name}/{key_name}"] = v
    # Equate board-only observations for the two different value targets.
    x = d.fx[:, :, : -d.actions].reshape(-1, d.fx.shape[-1] - d.actions)
    for role in ("frequencyV", "pathV"):
        estimates = []
        for f in (0, 1):
            with np.load(OUT / "fits" / g / f"{b}_{k}" / f"weights_{f}.npz") as weights:
                p = load_params(weights, key(role, 8, 2, False), 2)
            hs, _ = stack(x[train["edge"]], p)
            ts, _ = stack(x[held["edge"]], p)
            estimates.append(audit(hs[-1], ts[-1], train, held))
        row[role + "/next_choice"] = np.mean([r["next_choice"] for r in estimates])
        row[role + "/outcome_r2"] = np.mean([r["outcome_r2"][0] for r in estimates])
    if g == "connect4":
        ids = d.e.features([d.unique[i] for i in held["child"]], True, 0)
        with np.load(OUT / "sources" / g / f"block_{b}" / "source.npz") as w:
            terms = np.where(ids >= 0, w["source"][ids.clip(min=0)], 0)
        np.testing.assert_array_equal(
            np.add.accumulate(terms, axis=2)[:, :, -1][legal],
            d.childlogits[held["child"]][legal],
        )
        for j in range(12):
            remaining = terms.copy()
            remaining[:, :, j] = 0
            reduced = np.add.accumulate(remaining, axis=2)[:, :, -1]
            row[f"remove_slot{j}"] = np.mean(
                np.where(legal, reduced, -np.inf).argmax(1) != orig
            )
    return g, b, k, row


if __name__ == "__main__":
    with ProcessPoolExecutor(4) as pool:
        results = list(pool.map(run, jobs("confirm")))
    store = {}
    comparisons = []
    for g in ("tictactoe", "connect4"):
        rows = [(b, k, z) for game, b, k, z in results if game == g]
        ids = sorted({b for b, k, z in rows})
        blocks = {
            key: [np.mean([z[key] for b, k, z in rows if b == n]) for n in ids]
            for key in rows[0][2]
        }
        record = dict(
            blocks=ids,
            values=blocks,
            summary={key: stat(v, g) for key, v in blocks.items()},
        )
        saved = json.loads((DEST / "confirm.json").read_text())["games"][g]["values"][
            "original"
        ]
        comparisons.append(
            dict(
                game=g,
                left="original move probe",
                right="legal priority alone",
                **stat(
                    np.array(saved["next_choice"]) - blocks["menu_prior_accuracy"], g
                ),
            )
        )
        comparisons.append(
            dict(
                game=g,
                left="VNM bounded independent panel",
                right="original bounded independent panel",
                **stat(
                    np.array(blocks["constantV8/separate_panel"])
                    - blocks["original/separate_panel"],
                    g,
                ),
            )
        )
        for w in (2, 8):
            for metric in ("next_choice", "outcome_r2"):
                a = f"influential{w}/{metric}"
                ref = f"random{w}/{metric}"
                comparisons.append(
                    dict(
                        game=g,
                        left=a,
                        right=ref,
                        **stat(np.array(blocks[a]) - blocks[ref], g),
                    )
                )
        if g == "connect4":
            record["teaching_families"] = {
                name: dict(
                    mean=float(np.mean(blocks["remove_slot9"][off::2])),
                    sd=float(np.std(blocks["remove_slot9"][off::2], ddof=1)),
                    n=len(ids) // 2,
                )
                for off, name in enumerate(("win_block_priority", "priority"))
            }
            # The two teachers are independently trained groups with eight originals
            # each. Double the balanced signed mean to estimate their difference.
            signed = np.array(blocks["remove_slot9"]) * np.tile(
                [2.0, -2.0], len(ids) // 2
            )
            v = stat(signed, g)
            comparisons.append(
                dict(
                    game=g,
                    left="win/block-trained slot removal",
                    right="column-priority-trained slot removal",
                    mean=v["mean"],
                    se=v["se"],
                    df=v["df"],
                    ci=v["ci"],
                    p=v["p"],
                    n_per_group=len(ids) // 2,
                )
            )
            other = np.mean(
                [
                    v
                    for key, v in blocks.items()
                    if key.startswith("remove_slot") and key != "remove_slot9"
                ],
                axis=0,
            )
            comparisons.append(
                dict(
                    game=g,
                    left="remove_slot9",
                    right="mean of other 11 slots",
                    **stat(blocks["remove_slot9"] - other, g),
                )
            )
        store[g] = record
    holm(comparisons)
    (DEST / "controls.json").write_text(
        json.dumps(
            dict(games=store, comparisons=comparisons),
            default=numeric,
            separators=(",", ":"),
            allow_nan=False,
        )
        + "\n"
    )
