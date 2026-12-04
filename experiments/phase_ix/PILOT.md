# Development measurements

The pilot used the complete 16-reward transfer table in five independent groups. A transfer advantage is the later player’s expected target prize minus the prize from raw board inputs, multiplied by 50 to express percentage points of the two-unit reward range. Both seats count equally against a uniform legal-move opponent. Rows below compare a source trained on winning with raw board cells, using the same small nonlinear target learner in both cases. The learning curve excludes winning as a target and weights each represented family equally. Each entry gives the mean ± sample standard deviation across the five groups, which are separate from confirmation.

| Layer | 32 boards | 128 boards | 512 boards | All fitting boards |
|---|---|---|---|---|
| 1 | 0.351 ± 0.151 | 1.443 ± 0.148 | 2.119 ± 0.063 | 2.010 ± 0.090 |
| 2 | 0.549 ± 0.099 | 1.532 ± 0.095 | 1.988 ± 0.130 | 1.810 ± 0.094 |
| 3 | 0.744 ± 0.174 | 1.430 ± 0.123 | 1.615 ± 0.167 | 1.321 ± 0.109 |
| 4 | 0.756 ± 0.187 | 1.233 ± 0.119 | 1.209 ± 0.177 | 0.788 ± 0.113 |

At the first layer with 128 fitting boards, the following spreads summarize the variation between paired training starts or partitions inside each development group. Repetitions sharing the same boards or rewards are averaged at their own level. The fresh-target spread uses two additional reward draws in each of four development families and a weighted-sum reader. These are descriptive spreads, not additive variance components.

| Source of variation | Within-group spread, mean ± SD across five groups |
|---|---|
| reader | 0.173 ± 0.046 |
| source | 0.126 ± 0.066 |
| partition | 0.155 ± 0.110 |
| target_within_family | 0.635 ± 0.341 |

A timed replay rebuilt the entire matrix once in each development group, on partition 0 and source start 0, and reproduced the saved values and errors. Timing excludes source pretraining. Graphics memory is peak allocated tensor memory. Host memory is the process’s cumulative peak resident set on Linux. Storage includes the four archived pilot combinations, their source weights, fitted data and pilot supplements. Other work on the same graphics processor can affect wall time.

| Group | Matrix seconds | Graphics MiB | Host peak MiB | Four-run storage MiB |
|---|---|---|---|---|
| 1 | 19.0 | 172.5 | 1557.0 | 28.3 |
| 2 | 15.5 | 172.5 | 1568.2 | 18.8 |
| 3 | 10.2 | 172.5 | 1568.2 | 18.7 |
| 4 | 14.6 | 172.5 | 1568.2 | 18.8 |
| 5 | 10.8 | 172.5 | 1568.4 | 18.7 |

The prospective allocation and projected precision, including the recursive and interaction comparisons, are in the [confirmation plan](CONFIRMATION.md). [Machine-readable pilot measurements](pilot_record.json)
