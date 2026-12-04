"""Resume Phase IX confirmation using the fixed block allocation, with timings per independent fit."""

import argparse, json, time
import torch
from phase_ix_fit import OUT, train_slot, folder
from phase_ix_matrix import one
from phase_ix_recursive import run
from phase_ix_robustness import all_conditions

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--lanes", type=int, default=1)
    p.add_argument("--lane", type=int, default=0)
    args = p.parse_args()
    plan = json.loads((OUT / "confirmation.json").read_text())
    torch.set_num_threads(1)
    for b in plan["blocks"][args.lane :: args.lanes]:
        for k in (0, 1):
            for f in (0, 1):
                dst = folder(b, k, f)
                file = dst / "timing.json"
                if file.exists():
                    continue
                clock = time.monotonic()
                times = {}
                train_slot(b, k, f)
                times["source"] = time.monotonic() - clock
                clock = time.monotonic()
                one(b, k, f, "confirm")
                times["matrix"] = time.monotonic() - clock
                clock = time.monotonic()
                run(b, k, f, "confirm")
                times["recursive"] = time.monotonic() - clock
                clock = time.monotonic()
                all_conditions(b, k, f, "confirm")
                times["robustness"] = time.monotonic() - clock
                file.write_text(json.dumps(times))
                print("complete slot", b, k, f, times, flush=True)
