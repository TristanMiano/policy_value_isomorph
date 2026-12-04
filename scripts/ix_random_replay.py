"""Replay all retained teacher/student examples and check their archived outcomes."""

import numpy as np
from ix_extension_data import build
from ix_extension_train import network_layers
from ix_random_control import OUT, GAMES, PANELS, game_means
from phase_ix_fit import restore


def replay(game):
    engine = build(game, 100)
    with np.load(OUT / "records" / game / "b100.npz") as record:
        cases, seats, opponents = [
            record[k].tolist() for k in ("roots", "seats", "opponent")
        ]
        for panel in PANELS:
            directory = OUT / "examples" / game / panel
            keys = record[panel + "_keys"].tolist()
            source = network_layers(restore(directory / "single.npz"))
            observed = engine.play(
                source, list(range(32)), cases, seats, opponents, keys
            )
            np.testing.assert_array_equal(observed, record[panel + "_own"])
            with np.load(directory / "students.npz") as z:
                first = z["first"]
                np.testing.assert_array_equal(first, source[0])
                for name, lookup, job_keys in [
                    ("final", "scores", []),
                    ("random_final", "random_jobs", record["job_keys"].tolist()),
                ]:
                    readers = z[name]
                    saved = record[panel + "_" + lookup]
                    for i, reader in enumerate(readers):
                        plays = engine.play(
                            [first[i : i + 1], reader],
                            list(range(len(reader))),
                            cases,
                            seats,
                            opponents,
                            job_keys,
                        )
                        np.testing.assert_array_equal(game_means(plays), saved[i])
    print(game, "both panels reproduced", flush=True)


if __name__ == "__main__":
    for game in GAMES:
        replay(game)
