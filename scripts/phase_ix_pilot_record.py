"""Re-time complete development matrices and summarize observed variation without using confirmation."""

import json, time
import numpy as np
import torch
from phase_ix_fit import DEVICE, folder
from phase_ix_game import OUT, GROUPS
from phase_ix_readout import train_readers
from phase_ix_matrix import inputs, model_rows
from phase_ix_statistics import family, summary


def main():
    from phase_ix_publish import tab

    torch.set_num_threads(1)
    metrics = []
    curves = []
    component = []
    for b in range(1, 6):
        d = folder(b, 0, 0)
        g, part, tr, te, n, groups, ev = inputs(b, 0, 0)
        if DEVICE == "cuda":
            torch.cuda.reset_peak_memory_stats()
        begin = time.monotonic()
        for name, acts in model_rows(b, 0, 0):
            with np.load(d / "matrix_pilot" / (name + ".npz")) as z:
                for l, x in enumerate(acts):
                    res, _ = train_readers(x, ev, tr, te, np.arange(16), b, 0, 0)
                    for key, a in res.items():
                        np.testing.assert_allclose(a, z[key][l], rtol=0, atol=3e-6)
        sec = time.monotonic() - begin
        try:
            import resource

            ram = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
        except ImportError:
            ram = None
        metrics.append(
            dict(
                block=b,
                seconds=sec,
                cpu_peak_MiB=ram,
                gpu_peak_MiB=torch.cuda.max_memory_allocated() / 1024**2
                if DEVICE == "cuda"
                else None,
                stored_MiB=sum(
                    p.stat().st_size
                    for k in (0, 1)
                    for f in (0, 1)
                    for p in folder(b, k, f).rglob("*")
                    if p.is_file()
                )
                / 1024**2,
            )
        )
        pairs = []
        extra = []
        for k in (0, 1):
            for f in (0, 1):
                path = folder(b, k, f)

                def table(name, head):
                    with np.load(path / "matrix_pilot" / (name + ".npz")) as z:
                        return z[head][..., 1, 0]

                w = table("win", "nonlinear")
                raw = table("cells", "nonlinear")
                v = family(50 * (w - raw), range(1, 16), GROUPS).mean(-1)
                pairs.append(v)
                with np.load(path / "recursive_pilot.npz") as z:
                    ids = z["sources"].tolist()
                    v = 50 * (
                        z["direct"][ids.index("win"), 16:, 1, 0]
                        - z["direct"][ids.index("cells"), 16:, 1, 0]
                    )
                    extra.append(v.reshape(4, 2))
        vals = np.array(pairs).reshape(2, 2, 4, 4, 2)
        curves.append(vals.mean((0, 1, 4)))
        component.append(
            dict(
                reader=vals[:, :, 0, 1, :].std(-1, ddof=1).mean(),
                source=vals[:, :, 0, 1, :].mean(-1).std(1, ddof=1).mean(),
                partition=vals[:, :, 0, 1, :].mean((1, 2)).std(ddof=1),
                target_within_family=np.mean(extra, axis=0).std(1, ddof=1).mean(),
            )
        )
        print("pilot replay", b, flush=True)
    result = dict(timing=metrics, variation=component, curve=np.array(curves).tolist())
    (OUT / "pilot_record.json").write_text(json.dumps(result, indent=1, default=float))
    txt = [
        "# Development measurements",
        "The pilot used the complete 16-reward transfer table in five independent groups. A transfer advantage is the later player’s expected target prize minus the prize from raw board inputs, multiplied by 50 to express percentage points of the two-unit reward range. Both seats count equally against a uniform legal-move opponent. Rows below compare a source trained on winning with raw board cells, using the same small nonlinear target learner in both cases. The learning curve excludes winning as a target and weights each represented family equally. Each entry gives the mean ± sample standard deviation across the five groups, which are separate from confirmation.",
        tab(
            ["Layer", "32 boards", "128 boards", "512 boards", "All fitting boards"],
            [
                (l + 1, *[summary(np.array(curves)[:, l, k]) for k in range(4)])
                for l in range(4)
            ],
        ),
        "At the first layer with 128 fitting boards, the following spreads summarize the variation between paired training starts or partitions inside each development group. Repetitions sharing the same boards or rewards are averaged at their own level. The fresh-target spread uses two additional reward draws in each of four development families and a weighted-sum reader. These are descriptive spreads, not additive variance components.",
        tab(
            [
                "Source of variation",
                "Within-group spread, mean ± SD across five groups",
            ],
            [(key, summary([x[key] for x in component])) for key in component[0]],
        ),
        "A timed replay rebuilt the entire matrix once in each development group, on partition 0 and source start 0, and reproduced the saved values and errors. Timing excludes source pretraining. Graphics memory is peak allocated tensor memory. Host memory is the process’s cumulative peak resident set on Linux. Storage includes the four archived pilot combinations, their source weights, fitted data and pilot supplements. Other work on the same graphics processor can affect wall time.",
        tab(
            [
                "Group",
                "Matrix seconds",
                "Graphics MiB",
                "Host peak MiB",
                "Four-run storage MiB",
            ],
            [
                (
                    v["block"],
                    *[
                        f"{v[k]:.1f}" if v[k] is not None else "unavailable"
                        for k in (
                            "seconds",
                            "gpu_peak_MiB",
                            "cpu_peak_MiB",
                            "stored_MiB",
                        )
                    ],
                )
                for v in metrics
            ],
        ),
        "The prospective allocation and projected precision, including the recursive and interaction comparisons, are in the [confirmation plan](CONFIRMATION.md). [Machine-readable pilot measurements](pilot_record.json)",
    ]
    (OUT / "PILOT.md").write_text("\n\n".join(txt) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
