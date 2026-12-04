"""Fit winning and two panels of random teachers, then play all 44 common student jobs."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from ix_extension_data import FIT, GAMES, ROOT, prepare
from ix_random_records import available
from ix_extension_train import (
    layer,
    linear_reader,
    network_layers,
    source_models,
    squared_error,
)
from phase_ix_fit import tensor
from phase_ix_game import rng

OUT = ROOT / "experiments/phase_ix_random"
PANELS = ("fixed", "redrawn")
NAMES = (
    ["Winning"]
    + [f"Ending {i:02d}" for i in range(1, 16)]
    + [f"Running {i:02d}" for i in range(1, 17)]
)


def map_keys(game, group, panel):
    generator = rng(81753, GAMES.index(game), 0 if panel == "fixed" else group)
    return generator.integers(2**63, size=31, dtype=np.uint64)


def game_means(games):
    outcomes = games[:, :, 1]
    return np.stack(
        [
            games[:, :, 0].mean(1, dtype=float),
            (outcomes == 1).mean(1),
            (outcomes == 0).mean(1),
            (outcomes == -1).mean(1),
            games[:, :, 2].mean(1),
        ],
        -1,
    )


def run(game, group):
    dest = OUT / "records" / game / f"b{group:03d}.npz"
    if available(dest):
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    engine, data = prepare(game, group)
    x, mask, student_labels = [tensor(data[key]) for key in ("x", "mask", "q")]
    train = np.arange(FIT)
    held = np.arange(FIT, len(x))
    examples = group == 100
    roots, seats, opponent = [
        data[key][:96].tolist() for key in ("cases", "seats", "keys")
    ]
    records = dict(
        seats=seats,
        roots=np.array(roots, np.uint64),
        opponent=np.array(opponent, np.uint64),
        collection_seed=data["seed"],
        teachers=NAMES,
        panels=PANELS,
    )
    if group >= 100:
        # Draw the later random purposes independently of both sets of teacher purposes.
        job_keys = rng(81754, GAMES.index(game), group).integers(
            2**63, size=31, dtype=np.uint64
        )
        job_labels = tensor(
            engine.random_labels(
                data["roots"], 2, 6, int(data["seed"]) + 91, job_keys.tolist()
            )
        )
        records["job_keys"] = job_keys
    for panel in PANELS:
        keys = map_keys(game, group, panel)
        labels = engine.random_labels(
            data["roots"], 2, 6, int(data["seed"]) + 91, keys.tolist()
        )
        np.testing.assert_array_equal(labels[0], data["q"][0])
        q = tensor(labels)
        prefix = OUT / "examples" / game / panel
        with TemporaryDirectory() as temp:
            folder = prefix if examples else Path(temp)
            folder.mkdir(exist_ok=True, parents=True)
            model = source_models(x, q, mask, game, group, folder, single_only=True)[
                "single"
            ]
            with torch.no_grad():
                prediction = model(x[None])
                loss = [squared_error(prediction, q, mask, ix) for ix in (train, held)]
                first = layer(model.w[0], model.b[0])
                hidden = (x @ model.w[0] + model.b[0]).relu()
                own = engine.play(
                    network_layers(model),
                    list(range(32)),
                    roots,
                    seats,
                    opponent,
                    keys.tolist(),
                )
                uniform = engine.play(
                    [], list(range(32)), roots, seats, opponent, keys.tolist()
                )
                scores, fits, readers = [], [], []
                random_scores, random_readers = [], []
                for i in range(32):
                    reader, error = linear_reader(
                        hidden[i], student_labels, mask, train[:128], held
                    )
                    games = engine.play(
                        [first[i : i + 1], reader],
                        list(range(44)),
                        roots,
                        seats,
                        opponent,
                    )
                    scores.append(game_means(games))
                    fits.append(error)
                    if examples:
                        readers.append(reader)
                    if group >= 100:
                        random_reader, _ = linear_reader(
                            hidden[i], job_labels, mask, train[:128], held
                        )
                        played = engine.play(
                            [first[i : i + 1], random_reader],
                            list(range(32)),
                            roots,
                            seats,
                            opponent,
                            job_keys.tolist(),
                        )
                        random_scores.append(game_means(played))
                        if examples:
                            random_readers.append(random_reader)
                if examples:
                    np.savez_compressed(
                        prefix / "students.npz",
                        first=first,
                        final=readers,
                        random_final=random_readers,
                    )
        if group >= 100:
            records[panel + "_random_jobs"] = random_scores
        for name, value in dict(
            keys=keys,
            own=own,
            uniform=uniform,
            scores=scores,
            source_loss=np.stack(loss, -1),
            student_loss=fits,
        ).items():
            records[panel + "_" + name] = value
    # Winning receives identical training data, starts, and evaluation cases in both panels.
    np.testing.assert_array_equal(
        records["fixed_scores"][0], records["redrawn_scores"][0]
    )
    tmp = dest.with_suffix(".part.npz")
    np.savez_compressed(tmp, **records)
    tmp.replace(dest)
    print(game, group, flush=True)


def allocate():
    from scipy.stats import t

    pilot = {}
    for game in GAMES:
        differences = []
        for group in range(1, 6):
            with np.load(OUT / "records" / game / f"b{group:03d}.npz") as d:
                means = d["redrawn_scores"][:, :, 0].mean(1)
            differences.append(
                [means[0] - means[1:16].mean(), means[0] - means[16:].mean()]
            )
        pilot[game] = differences
    spread = max(np.std(v, axis=0, ddof=1).max() for v in pilot.values()) * 1.25
    n = 48
    while t.ppf(0.975, n - 1) * spread / np.sqrt(n) > 0.0025:
        n += 8
    record = dict(
        first=100,
        n=n,
        last=99 + n,
        target_halfwidth=0.0025,
        expanded_pilot_sd=spread,
        pilot=pilot,
    )
    path = OUT / "allocation.json"
    if path.exists():
        old = json.loads(path.read_text())
        if old["n"] != n:
            raise ValueError("Changed pilot allocation")
    else:
        path.write_text(json.dumps(record, indent=2) + "\n")
    print("confirmation groups per game", n, flush=True)
    return n


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["pilot", "allocate", "confirm", "replicate"])
    parser.add_argument(
        "--worker",
        nargs=2,
        type=int,
        default=(0, 1),
        metavar=("INDEX", "COUNT"),
        help="fit disjoint group indices across processes",
    )
    args = parser.parse_args()
    index, count = args.worker
    if not 0 <= index < count:
        parser.error("worker INDEX must be between zero and COUNT minus one")
    torch.set_num_threads(1)
    if args.stage == "allocate":
        allocate()
    else:
        groups = (
            range(1, 6)
            if args.stage == "pilot"
            else range(
                100, 100 + json.loads((OUT / "allocation.json").read_text())["n"]
            )
        )
        if args.stage == "replicate":
            plan = json.loads((OUT / "replication.json").read_text())
            groups = range(plan["first"], plan["last"] + 1)
        for group in groups[index::count]:
            for game in GAMES:
                run(game, group)
