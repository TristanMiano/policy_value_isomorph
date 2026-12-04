# Budget measurements

Six sampled tokens and six pair winners use the same observation budget per prefix.

Each row averages over 16 independent originals. Each original has two grouped splits and two fit initializations per split. Each split tests four requests, both wordings, five prefixes per wording and all 16 complete strings per wording. ± gives the sample standard deviation across originals. Probability distance is half the sum of absolute mass differences. Copying, ordering agreement and task points favor larger values. Probability errors and ordering disagreement favor smaller values. Training residuals use each method’s own target. A paired change subtracts the comparison method within each original. The individual 95% intervals estimate mean changes across originals. Two-sided p-values use a zero-mean paired reference, adjusted by Holm within the primary or secondary family. A dash means a reference, a descriptive measure, or zero estimated sampling variance. [Design, definitions and access](../PROTOCOL.md) · [Individual repeats](repeats.json) · [Frozen precision and power](design.json)

## Planned differences

| Comparison | Measure | Change ± spread | 95% interval | Planned / attained half-width | Raw / adjusted p |
|---|---|---:|---:|---:|---:|
| Six draws minus Six pair winners | Fraction copying the next choice after removal | -0.28633 ± 0.070792 | [-0.32405, -0.24861] | 0.06 / 0.037723 | 6.6438e-11 / 1.3288e-10 |
| Six draws minus Six pair winners | Next-token probability error (mass) | 0.043745 ± 0.015236 | [0.035627, 0.051864] | 0.03 / 0.0081185 | 7.8546e-09 / 7.8546e-09 |

## Next-token probability error (mass)

| Method | Mean ± spread | Reference | Change ± spread | 95% interval | Raw / adjusted p |
|---|---:|---|---:|---:|---:|
| Six draws | 0.12338 ± 0.016981 | Six pair winners | 0.043745 ± 0.015236 | [0.035627, 0.051864] | 7.8546e-09 / 2.3564e-08 |
| Six pair winners | 0.079634 ± 0.010989 | — | — | — | — |

## Fraction copying the favorite

| Method | Mean ± spread | Reference | Change ± spread | 95% interval | Raw / adjusted p |
|---|---:|---|---:|---:|---:|
| Six draws | 0.5668 ± 0.11242 | Six pair winners | -0.25859 ± 0.10488 | [-0.31448, -0.20271] | 5.9921e-08 / 1.1984e-07 |
| Six pair winners | 0.82539 ± 0.049501 | — | — | — | — |

## Fraction copying the next choice after removal

| Method | Mean ± spread | Reference | Change ± spread | 95% interval | Raw / adjusted p |
|---|---:|---|---:|---:|---:|
| Six draws | 0.57461 ± 0.052761 | Six pair winners | -0.28633 ± 0.070792 | [-0.32405, -0.24861] | 6.6438e-11 / 3.9863e-10 |
| Six pair winners | 0.86094 ± 0.058341 | — | — | — | — |

## Fraction of token pairs ordered as in the original

| Method | Mean ± spread | Reference | Change ± spread | 95% interval | Raw / adjusted p |
|---|---:|---|---:|---:|---:|
| Six draws | 0.74017 ± 0.053149 | Six pair winners | -0.18958 ± 0.055546 | [-0.21918, -0.15998] | 7.276e-10 / 3.638e-09 |
| Six pair winners | 0.92975 ± 0.020458 | — | — | — | — |

## Absolute error in the native probability change under rewording (half-sum)

| Method | Mean ± spread | Reference | Change ± spread | 95% interval | Raw / adjusted p |
|---|---:|---|---:|---:|---:|
| Six draws | 0.082883 ± 0.011004 | Six pair winners | 0.023959 ± 0.015058 | [0.015935, 0.031984] | 1.2712e-05 / 1.2712e-05 |
| Six pair winners | 0.058923 ± 0.01343 | — | — | — | — |

## Complete-output probability error (mass)

| Method | Mean ± spread | Reference | Change ± spread | 95% interval | Raw / adjusted p |
|---|---:|---|---:|---:|---:|
| Six draws | 0.18538 ± 0.023078 | Six pair winners | 0.068214 ± 0.020623 | [0.057225, 0.079204] | 1.1261e-09 / 4.5045e-09 |
| Six pair winners | 0.11717 ± 0.018836 | — | — | — | — |

## Training mean squared error against each method’s own centered log targets

| Method | Mean ± spread | Reference | Change ± spread | 95% interval | Raw / adjusted p |
|---|---:|---|---:|---:|---:|
| Six draws | 0.28145 ± 0.021259 | — | — | — | — |
| Six pair winners | 0.03577 ± 0.0089903 | — | — | — | — |
