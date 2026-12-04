# Sampling results

The original draws a motor torque from a normal distribution centered on its learned command, restricted to the motor limits. Reconstruct its center and width from sampled commands. Give each small interval of torque a score equal to minus half its squared standardized distance from that center. Sample its midpoint with probability proportional to interval width times the exponential of score divided by temperature. The reference uses 64 uneven intervals and temperature 1. Variants give cells equal weight, use eight cells, use even spacing, set temperature to 0.5 or 2, or change units 100-fold. A separate deterministic original issues its center exactly. Its two random versions draw around that same center with a supplied noise width of 0.25 or 0.75.

Each row uses 16 independent original controllers or forecasters, two independent data collections per original, and two fits per collection. Per split, use 128 independent test states with 64 probability levels and 40 new physical episodes with matched random draws. The four fits share 48 additional states for measuring distribution changes. Each original receives equal weight. A spread after ± is the sample standard deviation across originals. A paired difference subtracts the reference on the same cases before averaging. Intervals estimate the mean difference at 95% confidence. The two-sided p-value compares the paired mean with zero. Adjusted p-values use Holm's correction across the two primary comparisons, and separately across the secondary contrasts. A dash indicates a reference row, an exact identity or an undefined sampling test. [Methods and definitions](../PROTOCOL.md) · [Frozen precision and power](design.json) · [Independent repeated measurements](repeats.json)

## Planned comparisons

| Comparison | Measure | Difference ± spread | 95% interval | Target / attained half-width | Raw / adjusted p |
|---|---|---:|---:|---:|---:|
| Physical-width weights minus Equal cell weights | Average absolute torque error at 64 matched probability levels | -0.02367 ± 0.005683 | [-0.0267, -0.02064] | 0.025 / 0.003029 | 4.381e-11 / 4.381e-11 |
| Temperature 2 minus Physical-width weights | Total physical reward over 40 steps (higher is better) | -8.86 ± 1.689 | [-9.76, -7.96] | 2 / 0.9 | 1.573e-12 / 3.146e-12 |

## Mean absolute displacement from the separate deterministic command

| Method | Mean ± spread | Reference | Paired change ± spread | 95% interval | Raw / adjusted p |
|---|---:|---|---:|---:|---:|
| Separate deterministic original | 0 ± 0 | — | — | — | — |
| Add width 0.25 | 0.1775 ± 0.001337 | Separate deterministic original | 0.1775 ± 0.001337 | [0.1768, 0.1783] | 1.773e-33 / 5.318e-32 |
| Add width 0.75 | 0.5306 ± 0.001857 | Separate deterministic original | 0.5306 ± 0.001857 | [0.5297, 0.5316] | 1.813e-38 / 5.62e-37 |

## 40-step reward when a separate deterministic original supplies the center

| Method | Mean ± spread | Reference | Paired change ± spread | 95% interval | Raw / adjusted p |
|---|---:|---|---:|---:|---:|
| Separate deterministic original | -50.17 ± 9.415 | — | — | — | — |
| Add width 0.25 | -59.09 ± 10.45 | Separate deterministic original | -8.917 ± 2.45 | [-10.22, -7.611] | 2.959e-10 / 3.255e-09 |
| Add width 0.75 | -87.8 ± 13.85 | Separate deterministic original | -37.63 ± 9.474 | [-42.68, -32.58] | 8.6e-11 / 1.118e-09 |

## Average absolute torque error at 64 matched probability levels

| Method | Mean ± spread | Reference | Paired change ± spread | 95% interval | Raw / adjusted p |
|---|---:|---|---:|---:|---:|
| Original random controller | 0 ± 0 | Physical-width weights | -0.04867 ± 0.003947 | [-0.05077, -0.04656] | 5.171e-18 / 1.293e-16 |
| Physical-width weights | 0.04867 ± 0.003947 | — | — | — | — |
| Equal cell weights | 0.07233 ± 0.006904 | Physical-width weights | 0.02367 ± 0.005683 | [0.02064, 0.0267] | 4.381e-11 / 6.572e-10 |
| Eight physical cells | 0.18 ± 0.00286 | Physical-width weights | 0.1313 ± 0.003755 | [0.1293, 0.1333] | 8.655e-25 / 2.51e-23 |
| 64 evenly spaced cells | 0.04435 ± 0.004077 | Physical-width weights | -0.00432 ± 0.0003264 | [-0.004494, -0.004146] | 1.797e-18 / 4.671e-17 |
| Temperature 0.5 | 0.0886 ± 0.004484 | Physical-width weights | 0.03993 ± 0.005692 | [0.0369, 0.04297] | 2.227e-14 / 4.9e-13 |
| Temperature 2 | 0.1269 ± 0.006301 | Physical-width weights | 0.07825 ± 0.004712 | [0.07574, 0.08076] | 6.046e-20 / 1.693e-18 |
| 100-fold change of units | 0.04867 ± 0.003947 | Physical-width weights | 0 ± 0 | [0, 0] | — / — |

## Half the sum of absolute cell-probability errors on the method's own partition

| Method | Mean ± spread | Reference | Paired change ± spread | 95% interval | Raw / adjusted p |
|---|---:|---|---:|---:|---:|
| Original random controller | 0 ± 0 | Physical-width weights | -0.05593 ± 0.006639 | [-0.05947, -0.05239] | 1.489e-15 / 3.424e-14 |
| Physical-width weights | 0.05593 ± 0.006639 | — | — | — | — |
| Equal cell weights | 0.09413 ± 0.008954 | Physical-width weights | 0.0382 ± 0.00643 | [0.03478, 0.04163] | 2.556e-13 / 5.367e-12 |
| Eight physical cells | 0.04424 ± 0.004068 | Physical-width weights | -0.01169 ± 0.007696 | [-0.0158, -0.007594] | 2.111e-05 / 0.0002111 |
| 64 evenly spaced cells | 0.0561 ± 0.006712 | Physical-width weights | 0.0001707 ± 0.0001473 | [9.225e-05, 0.0002492] | 0.0003223 / 0.0029 |
| Temperature 0.5 | 0.1579 ± 0.007609 | Physical-width weights | 0.102 ± 0.01061 | [0.09631, 0.1076] | 2.111e-16 / 5.066e-15 |
| Temperature 2 | 0.1647 ± 0.009927 | Physical-width weights | 0.1087 ± 0.007762 | [0.1046, 0.1129] | 7.707e-19 / 2.081e-17 |
| 100-fold change of units | 0.05593 ± 0.006639 | Physical-width weights | 8.674e-19 ± 7.962e-18 | [-3.375e-18, 5.11e-18] | — / — |

## Total physical reward over 40 steps (higher is better)

| Method | Mean ± spread | Reference | Paired change ± spread | 95% interval | Raw / adjusted p |
|---|---:|---|---:|---:|---:|
| Original random controller | -62.45 ± 11.32 | Physical-width weights | 5.151 ± 4.951 | [2.512, 7.789] | 0.0008363 / 0.00669 |
| Physical-width weights | -67.6 ± 12.7 | — | — | — | — |
| Equal cell weights | -69.04 ± 12.76 | Physical-width weights | -1.442 ± 0.3676 | [-1.638, -1.247] | 1.022e-10 / 1.226e-09 |
| Eight physical cells | -74.13 ± 12.49 | Physical-width weights | -6.536 ± 1.607 | [-7.392, -5.68] | 6.118e-11 / 8.565e-10 |
| 64 evenly spaced cells | -67.56 ± 12.73 | Physical-width weights | 0.03137 ± 0.1044 | [-0.02429, 0.08702] | 0.2483 / 1 |
| Temperature 0.5 | -61.65 ± 12.05 | Physical-width weights | 5.946 ± 1.248 | [5.281, 6.611] | 6.362e-12 / 1.145e-10 |
| Temperature 2 | -76.46 ± 13.02 | Physical-width weights | -8.86 ± 1.689 | [-9.76, -7.96] | 1.573e-12 / 3.146e-11 |
| 100-fold change of units | -67.6 ± 12.7 | Physical-width weights | 0 ± 0 | [0, 0] | — / — |

## Average distance on the same cases between pairs of independent fits or data splits

| Method | Mean ± spread | Reference | Paired change ± spread | 95% interval | Raw / adjusted p |
|---|---:|---|---:|---:|---:|
| Physical-width weights | 0.0462 ± 0.005176 | — | — | — | — |
| Equal cell weights | 0.04748 ± 0.005115 | Physical-width weights | 0.001284 ± 0.001509 | [0.0004797, 0.002088] | 0.003935 / 0.02754 |
| Eight physical cells | 0.03346 ± 0.004043 | Physical-width weights | -0.01274 ± 0.002794 | [-0.01423, -0.01125] | 1.191e-11 / 1.906e-10 |
| 64 evenly spaced cells | 0.04618 ± 0.005106 | Physical-width weights | -2.492e-05 ± 0.0002081 | [-0.0001358, 8.597e-05] | 0.6389 / 1 |
| Temperature 0.5 | 0.04948 ± 0.005678 | Physical-width weights | 0.003282 ± 0.0006466 | [0.002938, 0.003627] | 2.536e-12 / 4.818e-11 |
| Temperature 2 | 0.04272 ± 0.004701 | Physical-width weights | -0.003483 ± 0.0007555 | [-0.003886, -0.00308] | 1.02e-11 / 1.733e-10 |
| 100-fold change of units | 0.0462 ± 0.005176 | Physical-width weights | 0 ± 0 | [0, 0] | — / — |
