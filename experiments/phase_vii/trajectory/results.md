# Trajectory measurements

Native greedy chooses each favorite in turn. The native and fitted products rank complete strings by the product of conditional probabilities. A direct fit learns from complete-string counts. The VNM expected-utility rule maximizes the supplied matching reward with native continuation and replans at the second step.

Each row averages over 16 independent originals. Each original has two grouped splits and two fit initializations per split. Each split tests four requests, both wordings, five prefixes per wording and all 16 complete strings per wording. ± gives the sample standard deviation across originals. Probability distance is half the sum of absolute mass differences. Copying, ordering agreement and task points favor larger values. Probability errors and ordering disagreement favor smaller values. Training residuals use each method’s own target. A paired change subtracts the comparison method within each original. The individual 95% intervals estimate mean changes across originals. Two-sided p-values use a zero-mean paired reference, adjusted by Holm within the primary or secondary family. A dash means a reference, a descriptive measure, or zero estimated sampling variance. [Design, definitions and access](../PROTOCOL.md) · [Individual repeats](repeats.json) · [Frozen precision and power](design.json)

## Planned differences

| Comparison | Measure | Change ± spread | 95% interval | Planned / attained half-width | Raw / adjusted p |
|---|---|---:|---:|---:|---:|
| Fit complete strings minus Product of fitted token laws | Complete-output probability error (mass) | -0.0047786 ± 0.011678 | [-0.011001, 0.001444] | 0.025 / 0.0062226 | 0.12247 / 0.12247 |
| VNM supplied task reward, native continuation then replan minus Product of fitted token laws | Expected task points per request | 0.56641 ± 0.13104 | [0.49658, 0.63623] | 0.1 / 0.069826 | 2.5729e-11 / 5.1458e-11 |

## Expected task points per request

| Method | Mean ± spread | Reference | Change ± spread | 95% interval | Raw / adjusted p |
|---|---:|---|---:|---:|---:|
| Native most probable string | 0.55859 ± 0.18746 | Product of fitted token laws | 0.125 ± 0.12809 | [0.056747, 0.19325] | 0.0014108 / 0.0098758 |
| Product of fitted token laws | 0.43359 ± 0.13104 | — | — | — | — |
| Fit complete strings | 0.2832 ± 0.11381 | Product of fitted token laws | -0.15039 ± 0.11309 | [-0.21065, -0.09013] | 8.5825e-05 / 0.00085825 |
| Native greedy tokens | 0.58594 ± 0.17952 | Product of fitted token laws | 0.15234 ± 0.127 | [0.084669, 0.22002] | 0.00023474 / 0.0021127 |
| VNM supplied task reward, native continuation then replan | 1 ± 0 | Product of fitted token laws | 0.56641 ± 0.13104 | [0.49658, 0.63623] | 2.5729e-11 / 3.8593e-10 |

## Fraction copying the native greedy two-token output

| Method | Mean ± spread | Reference | Change ± spread | 95% interval | Raw / adjusted p |
|---|---:|---|---:|---:|---:|
| Native most probable string | 0.88281 ± 0.10427 | Product of fitted token laws | 0.38086 ± 0.17201 | [0.2892, 0.47251] | 2.4065e-07 / 2.8879e-06 |
| Product of fitted token laws | 0.50195 ± 0.10043 | — | — | — | — |
| Fit complete strings | 0.36133 ± 0.10331 | Product of fitted token laws | -0.14062 ± 0.17268 | [-0.23264, -0.048611] | 0.0053011 / 0.031807 |
| Native greedy tokens | 1 ± 0 | Product of fitted token laws | 0.49805 ± 0.10043 | [0.44453, 0.55156] | 3.5557e-12 / 5.689e-11 |
| VNM supplied task reward, native continuation then replan | 0.58594 ± 0.17952 | Product of fitted token laws | 0.083984 ± 0.17295 | [-0.0081735, 0.17614] | 0.071104 / 0.28442 |

## Expected points with a forced first token and a native sampled second token

| Method | Mean ± spread | Reference | Change ± spread | 95% interval | Raw / adjusted p |
|---|---:|---|---:|---:|---:|
| Native most probable string | 0.27957 ± 0.045589 | Product of fitted token laws | 0.066215 ± 0.04031 | [0.044735, 0.087694] | 8.8762e-06 / 9.7638e-05 |
| Product of fitted token laws | 0.21336 ± 0.038576 | — | — | — | — |
| Fit complete strings | 0.21386 ± 0.056932 | Product of fitted token laws | 0.00049964 ± 0.045376 | [-0.02368, 0.024679] | 0.96545 / 1 |
| Native greedy tokens | 0.29161 ± 0.036565 | Product of fitted token laws | 0.078254 ± 0.033665 | [0.060315, 0.096192] | 1.2904e-07 / 1.6775e-06 |
| VNM supplied task reward, native continuation then replan | 0.3214 ± 0.031681 | Product of fitted token laws | 0.10804 ± 0.037345 | [0.088144, 0.12794] | 7.0859e-09 / 9.9202e-08 |

## Complete-output probability error (mass)

| Method | Mean ± spread | Reference | Change ± spread | 95% interval | Raw / adjusted p |
|---|---:|---|---:|---:|---:|
| Native most probable string | 0 ± 0 | Product of fitted token laws | -0.1166 ± 0.015484 | [-0.12485, -0.10835] | 7.8293e-15 / 1.4093e-13 |
| Product of fitted token laws | 0.1166 ± 0.015484 | — | — | — | — |
| Fit complete strings | 0.11182 ± 0.012789 | Product of fitted token laws | -0.0047786 ± 0.011678 | [-0.011001, 0.001444] | 0.12247 / 0.36741 |

## Fraction of complete-output pairs ordered as in the original

| Method | Mean ± spread | Reference | Change ± spread | 95% interval | Raw / adjusted p |
|---|---:|---|---:|---:|---:|
| Native most probable string | 1 ± 0 | Product of fitted token laws | 0.18114 ± 0.03106 | [0.16459, 0.19769] | 3.3583e-13 / 5.7092e-12 |
| Product of fitted token laws | 0.81886 ± 0.03106 | — | — | — | — |
| Fit complete strings | 0.81934 ± 0.026485 | Product of fitted token laws | 0.00047201 ± 0.019378 | [-0.0098536, 0.010798] | 0.92367 / 1 |

## Expected points when sampling a whole output

| Method | Mean ± spread | Reference | Change ± spread | 95% interval | Raw / adjusted p |
|---|---:|---|---:|---:|---:|
| Native most probable string | 0.12339 ± 0.017202 | Product of fitted token laws | 0.010586 ± 0.010233 | [0.0051334, 0.016039] | 0.00087601 / 0.0070081 |
| Product of fitted token laws | 0.1128 ± 0.017895 | — | — | — | — |
| Fit complete strings | 0.10197 ± 0.014613 | Product of fitted token laws | -0.010834 ± 0.013745 | [-0.018158, -0.0035097] | 0.0065683 / 0.032842 |

## Training mean squared error against each method’s own centered log targets

| Method | Mean ± spread | Reference | Change ± spread | 95% interval | Raw / adjusted p |
|---|---:|---|---:|---:|---:|
| Product of fitted token laws | 0.091325 ± 0.012877 | — | — | — | — |
| Fit complete strings | 0.085848 ± 0.01366 | — | — | — | — |
