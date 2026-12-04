# Sampling measurements

Pair or sampled-token fits divide their scores by the named temperature before normalization. Smaller values put more mass on the favorite. Reconstruct the full two-token law by multiplying the resulting conditionals.

Each row averages over 16 independent originals. Each original has two grouped splits and two fit initializations per split. Each split tests four requests, both wordings, five prefixes per wording and all 16 complete strings per wording. ± gives the sample standard deviation across originals. Probability distance is half the sum of absolute mass differences. Copying, ordering agreement and task points favor larger values. Probability errors and ordering disagreement favor smaller values. Training residuals use each method’s own target. A paired change subtracts the comparison method within each original. The individual 95% intervals estimate mean changes across originals. Two-sided p-values use a zero-mean paired reference, adjusted by Holm within the primary or secondary family. A dash means a reference, a descriptive measure, or zero estimated sampling variance. [Design, definitions and access](../PROTOCOL.md) · [Individual repeats](repeats.json) · [Frozen precision and power](design.json)

## Planned differences

| Comparison | Measure | Change ± spread | 95% interval | Planned / attained half-width | Raw / adjusted p |
|---|---|---:|---:|---:|---:|
| Six pair winners, temperature 0.5 minus Six pair winners, temperature 1 | Expected task points per request | 0.060972 ± 0.028595 | [0.045734, 0.076209] | 0.025 / 0.015237 | 3.88e-07 / 7.76e-07 |
| Six pair winners, temperature 1 minus 32 draws, temperature 1 | Complete-output probability error (mass) | 0.0099937 ± 0.016192 | [0.0013658, 0.018622] | 0.025 / 0.0086279 | 0.026057 / 0.026057 |

## Training mean squared error against each method’s own centered log targets

| Method | Mean ± spread | Reference | Change ± spread | 95% interval | Raw / adjusted p |
|---|---:|---|---:|---:|---:|
| Six pair winners, temperature 0.5 | 0.032564 ± 0.011 | — | — | — | — |
| Six pair winners, temperature 1 | 0.032564 ± 0.011 | — | — | — | — |
| Six pair winners, temperature 2 | 0.032564 ± 0.011 | — | — | — | — |
| 32 draws, temperature 0.5 | 0.08995 ± 0.011734 | — | — | — | — |
| 32 draws, temperature 1 | 0.08995 ± 0.011734 | — | — | — | — |
| 32 draws, temperature 2 | 0.08995 ± 0.011734 | — | — | — | — |

## Complete-output probability error (mass)

| Method | Mean ± spread | Reference | Change ± spread | 95% interval | Raw / adjusted p |
|---|---:|---|---:|---:|---:|
| Six pair winners, temperature 0.5 | 0.26991 ± 0.030397 | Six pair winners, temperature 1 | 0.14746 ± 0.034484 | [0.12908, 0.16583] | 3.001e-11 / 7.5025e-10 |
| Six pair winners, temperature 1 | 0.12245 ± 0.013029 | — | — | — | — |
| Six pair winners, temperature 2 | 0.12118 ± 0.038777 | Six pair winners, temperature 1 | -0.0012735 ± 0.034761 | [-0.019796, 0.017249] | 0.88544 / 1 |
| 32 draws, temperature 0.5 | 0.24233 ± 0.029573 | Six pair winners, temperature 1 | 0.11988 ± 0.030157 | [0.10381, 0.13595] | 8.5016e-11 / 2.0404e-09 |
| 32 draws, temperature 1 | 0.11246 ± 0.016969 | Six pair winners, temperature 1 | -0.0099937 ± 0.016192 | [-0.018622, -0.0013658] | 0.026057 / 0.3648 |
| 32 draws, temperature 2 | 0.13044 ± 0.025549 | Six pair winners, temperature 1 | 0.0079891 ± 0.022452 | [-0.0039745, 0.019953] | 0.1751 / 1 |

## Expected task points per request

| Method | Mean ± spread | Reference | Change ± spread | 95% interval | Raw / adjusted p |
|---|---:|---|---:|---:|---:|
| Six pair winners, temperature 0.5 | 0.17996 ± 0.047371 | Six pair winners, temperature 1 | 0.060972 ± 0.028595 | [0.045734, 0.076209] | 3.88e-07 / 7.76e-06 |
| Six pair winners, temperature 1 | 0.11899 ± 0.019111 | — | — | — | — |
| Six pair winners, temperature 2 | 0.088926 ± 0.0079441 | Six pair winners, temperature 1 | -0.030067 ± 0.011239 | [-0.036056, -0.024078] | 2.0361e-08 / 4.683e-07 |
| 32 draws, temperature 0.5 | 0.1639 ± 0.058804 | Six pair winners, temperature 1 | 0.044902 ± 0.047449 | [0.019619, 0.070186] | 0.0017962 / 0.032331 |
| 32 draws, temperature 1 | 0.11076 ± 0.023082 | Six pair winners, temperature 1 | -0.0082351 ± 0.01727 | [-0.017438, 0.00096752] | 0.075808 / 0.9097 |
| 32 draws, temperature 2 | 0.084989 ± 0.0092973 | Six pair winners, temperature 1 | -0.034003 ± 0.014525 | [-0.041743, -0.026264] | 1.1777e-07 / 2.4731e-06 |

## Expected points after removing the original favorite first token

| Method | Mean ± spread | Reference | Change ± spread | 95% interval | Raw / adjusted p |
|---|---:|---|---:|---:|---:|
| Six pair winners, temperature 0.5 | 0.035305 ± 0.043247 | Six pair winners, temperature 1 | 0.0093043 ± 0.015822 | [0.00087312, 0.017735] | 0.032739 / 0.42561 |
| Six pair winners, temperature 1 | 0.026 ± 0.028123 | — | — | — | — |
| Six pair winners, temperature 2 | 0.020734 ± 0.020713 | Six pair winners, temperature 1 | -0.0052661 ± 0.0077372 | [-0.009389, -0.0011433] | 0.015732 / 0.23597 |
| 32 draws, temperature 0.5 | 0.029062 ± 0.035801 | Six pair winners, temperature 1 | 0.0030618 ± 0.009844 | [-0.0021837, 0.0083073] | 0.23255 / 1 |
| 32 draws, temperature 1 | 0.022616 ± 0.024244 | Six pair winners, temperature 1 | -0.0033846 ± 0.0048039 | [-0.0059445, -0.00082481] | 0.012973 / 0.21269 |
| 32 draws, temperature 2 | 0.019116 ± 0.01887 | Six pair winners, temperature 1 | -0.0068843 ± 0.0097092 | [-0.012058, -0.0017106] | 0.012511 / 0.21269 |

## Root probability error after removing the original favorite

| Method | Mean ± spread | Reference | Change ± spread | 95% interval | Raw / adjusted p |
|---|---:|---|---:|---:|---:|
| Six pair winners, temperature 0.5 | 0.17367 ± 0.041083 | Six pair winners, temperature 1 | 0.088158 ± 0.037336 | [0.068263, 0.10805] | 1.0539e-07 / 2.3185e-06 |
| Six pair winners, temperature 1 | 0.085516 ± 0.012733 | — | — | — | — |
| Six pair winners, temperature 2 | 0.074805 ± 0.036764 | Six pair winners, temperature 1 | -0.01071 ± 0.034378 | [-0.029029, 0.0076087] | 0.23182 / 1 |
| 32 draws, temperature 0.5 | 0.16006 ± 0.03745 | Six pair winners, temperature 1 | 0.074542 ± 0.037892 | [0.05435, 0.094733] | 1.055e-06 / 2.0045e-05 |
| 32 draws, temperature 1 | 0.082707 ± 0.015255 | Six pair winners, temperature 1 | -0.0028091 ± 0.017157 | [-0.011952, 0.0063334] | 0.52245 / 1 |
| 32 draws, temperature 2 | 0.082537 ± 0.025767 | Six pair winners, temperature 1 | -0.0029782 ± 0.025001 | [-0.0163, 0.010344] | 0.64059 / 1 |

## Task points on second wording minus first wording

| Method | Mean ± spread | Reference | Change ± spread | 95% interval | Raw / adjusted p |
|---|---:|---|---:|---:|---:|
| Six pair winners, temperature 0.5 | -0.00041731 ± 0.040712 | Six pair winners, temperature 1 | 0.00012107 ± 0.026929 | [-0.014229, 0.014471] | 0.98589 / 1 |
| Six pair winners, temperature 1 | -0.00053838 ± 0.013979 | — | — | — | — |
| Six pair winners, temperature 2 | -0.00022446 ± 0.0050754 | Six pair winners, temperature 1 | 0.00031393 ± 0.0089411 | [-0.0044505, 0.0050783] | 0.89018 / 1 |
| 32 draws, temperature 0.5 | -0.0003369 ± 0.028594 | Six pair winners, temperature 1 | 0.00020148 ± 0.019726 | [-0.01031, 0.010713] | 0.96795 / 1 |
| 32 draws, temperature 1 | -0.0011224 ± 0.010006 | Six pair winners, temperature 1 | -0.00058402 ± 0.0086598 | [-0.0051985, 0.0040305] | 0.79102 / 1 |
| 32 draws, temperature 2 | -0.00051015 ± 0.0038349 | Six pair winners, temperature 1 | 2.8235e-05 ± 0.011443 | [-0.0060694, 0.0061259] | 0.99226 / 1 |
