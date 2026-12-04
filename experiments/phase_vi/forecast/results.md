# Forecast results

The original predicts from the latest observation and optionally samples around its prediction with normal noise fitted from training residuals. Its restricted choice is the nearest offered forecast. The query reference asks this original at decision time. Central and sampled copies learn from its point forecasts and repeated draws respectively. The two-coefficient copy fits a straight line to the original's point forecasts. Fitting observed futures uses the last two observations to minimize prediction error on the actual next observation. The known-process reference uses the two coefficients that generated the synthetic series.

Each row uses 16 independent original controllers or forecasters, two independent data collections per original, and two fits per collection. Per split, use 20 whole untouched series of 24 predictions with five fresh alternatives per prediction. The four fits share eight additional series for measuring changes between fits. Each original receives equal weight. A spread after ± is the sample standard deviation across originals. A paired difference subtracts the reference on the same cases before averaging. Intervals estimate the mean difference at 95% confidence. The two-sided p-value compares the paired mean with zero. Adjusted p-values use Holm's correction across the two primary comparisons, and separately across the secondary contrasts. A dash indicates a reference row, an exact identity or an undefined sampling test. [Methods and definitions](../PROTOCOL.md) · [Frozen precision and power](design.json) · [Independent repeated measurements](repeats.json)

## Planned comparisons

| Comparison | Measure | Difference ± spread | 95% interval | Target / attained half-width | Raw / adjusted p |
|---|---|---:|---:|---:|---:|
| Fit observed futures minus Copy sampled forecasts | Average squared error of the central forecast on actual observations | -0.125 ± 0.01674 | [-0.134, -0.1161] | 0.015 / 0.008919 | 8.813e-15 / 8.813e-15 |
| Fit observed futures minus Copy sampled forecasts | Average absolute distance from the original's restricted choice (smaller copies better) | 0.2574 ± 0.01915 | [0.2472, 0.2676] | 0.035 / 0.0102 | 1.42e-18 / 2.839e-18 |

## Average absolute distance from the original command or forecast (smaller copies better)

| Method | Mean ± spread | Reference | Paired change ± spread | 95% interval | Raw / adjusted p |
|---|---:|---|---:|---:|---:|
| Query original | 0 ± 0 | Copy sampled forecasts | -0.02793 ± 0.007267 | [-0.03181, -0.02406] | 1.367e-10 / 1.914e-09 |
| Copy central forecasts | 0.01025 ± 0.007211 | Copy sampled forecasts | -0.01768 ± 0.003723 | [-0.01967, -0.0157] | 6.634e-12 / 1.197e-10 |
| Copy sampled forecasts | 0.02793 ± 0.007267 | — | — | — | — |
| Fit observed futures | 0.296 ± 0.01485 | Copy sampled forecasts | 0.2681 ± 0.01425 | [0.2605, 0.2756] | 9.393e-21 / 2.724e-19 |
| Two-coefficient copy | 0.02208 ± 0.01035 | Copy sampled forecasts | -0.005857 ± 0.007631 | [-0.009923, -0.001791] | 0.007778 / 0.07778 |
| Known process mean | 0.2914 ± 0.008576 | Copy sampled forecasts | 0.2635 ± 0.008603 | [0.2589, 0.2681] | 6.33e-24 / 1.899e-22 |

## Average squared error of the central forecast on actual observations

| Method | Mean ± spread | Reference | Paired change ± spread | 95% interval | Raw / adjusted p |
|---|---:|---|---:|---:|---:|
| Query original | 0.4366 ± 0.02741 | Copy sampled forecasts | 0.001015 ± 0.004916 | [-0.001605, 0.003634] | 0.422 / 1 |
| Copy central forecasts | 0.4365 ± 0.02737 | Copy sampled forecasts | 0.000921 ± 0.004469 | [-0.001461, 0.003303] | 0.4227 / 1 |
| Copy sampled forecasts | 0.4355 ± 0.02768 | — | — | — | — |
| Fit observed futures | 0.3105 ± 0.01872 | Copy sampled forecasts | -0.125 ± 0.01674 | [-0.134, -0.1161] | 8.813e-15 / 2.027e-13 |
| Two-coefficient copy | 0.4356 ± 0.02724 | Copy sampled forecasts | 2.802e-05 ± 0.005088 | [-0.002683, 0.002739] | 0.9827 / 1 |
| Known process mean | 0.3045 ± 0.01682 | Copy sampled forecasts | -0.131 ± 0.01674 | [-0.1399, -0.1221] | 4.455e-15 / 1.074e-13 |

## Average absolute distance from the original's restricted choice (smaller copies better)

| Method | Mean ± spread | Reference | Paired change ± spread | 95% interval | Raw / adjusted p |
|---|---:|---|---:|---:|---:|
| Query original | 0 ± 0 | Copy sampled forecasts | -0.02603 ± 0.007056 | [-0.02979, -0.02227] | 2.453e-10 / 3.188e-09 |
| Copy central forecasts | 0.009932 ± 0.007329 | Copy sampled forecasts | -0.01609 ± 0.005844 | [-0.01921, -0.01298] | 1.381e-08 / 1.657e-07 |
| Copy sampled forecasts | 0.02603 ± 0.007056 | — | — | — | — |
| Fit observed futures | 0.2835 ± 0.01924 | Copy sampled forecasts | 0.2574 ± 0.01915 | [0.2472, 0.2676] | 1.42e-18 / 3.691e-17 |
| Two-coefficient copy | 0.02065 ± 0.009617 | Copy sampled forecasts | -0.005378 ± 0.008874 | [-0.01011, -0.0006496] | 0.02844 / 0.256 |
| Known process mean | 0.2797 ± 0.01639 | Copy sampled forecasts | 0.2537 ± 0.01663 | [0.2448, 0.2626] | 2.156e-19 / 5.822e-18 |

## Average squared error of the restricted forecast on actual observations

| Method | Mean ± spread | Reference | Paired change ± spread | 95% interval | Raw / adjusted p |
|---|---:|---|---:|---:|---:|
| Query original | 0.6258 ± 0.03646 | Copy sampled forecasts | -0.001828 ± 0.008311 | [-0.006257, 0.0026] | 0.3927 / 1 |
| Copy central forecasts | 0.6246 ± 0.03648 | Copy sampled forecasts | -0.002962 ± 0.007349 | [-0.006878, 0.0009533] | 0.1277 / 1 |
| Copy sampled forecasts | 0.6276 ± 0.03344 | — | — | — | — |
| Fit observed futures | 0.5067 ± 0.02585 | Copy sampled forecasts | -0.1209 ± 0.02316 | [-0.1333, -0.1086] | 1.684e-12 / 3.536e-11 |
| Two-coefficient copy | 0.6248 ± 0.036 | Copy sampled forecasts | -0.002822 ± 0.00888 | [-0.007554, 0.001909] | 0.223 / 1 |
| Known process mean | 0.5014 ± 0.02446 | Copy sampled forecasts | -0.1262 ± 0.02518 | [-0.1397, -0.1128] | 3.038e-12 / 6.075e-11 |

## Half the sum of absolute probability errors over the five offered forecasts

| Method | Mean ± spread | Reference | Paired change ± spread | 95% interval | Raw / adjusted p |
|---|---:|---|---:|---:|---:|
| Query original | 0 ± 0 | Copy sampled forecasts | -0.01576 ± 0.003728 | [-0.01774, -0.01377] | 3.555e-11 / 5.333e-10 |
| Copy sampled forecasts | 0.01576 ± 0.003728 | — | — | — | — |
| Fit observed futures | 0.1878 ± 0.01016 | Copy sampled forecasts | 0.1721 ± 0.009786 | [0.1669, 0.1773] | 2.572e-20 / 7.201e-19 |

## Expected squared error of a random forecast on actual observations

| Method | Mean ± spread | Reference | Paired change ± spread | 95% interval | Raw / adjusted p |
|---|---:|---|---:|---:|---:|
| Query original | 0.8723 ± 0.04241 | Copy sampled forecasts | 0.002505 ± 0.008099 | [-0.00181, 0.006821] | 0.235 / 1 |
| Copy sampled forecasts | 0.8698 ± 0.03988 | — | — | — | — |
| Fit observed futures | 0.6 ± 0.0209 | Copy sampled forecasts | -0.2698 ± 0.03698 | [-0.2895, -0.2501] | 1.248e-14 / 2.746e-13 |

## Mean negative natural logarithm of the density assigned to the actual observation

| Method | Mean ± spread | Reference | Paired change ± spread | 95% interval | Raw / adjusted p |
|---|---:|---|---:|---:|---:|
| Query original | 1.005 ± 0.0323 | Copy sampled forecasts | 0.0007671 ± 0.005731 | [-0.002287, 0.003821] | 0.6002 / 1 |
| Copy sampled forecasts | 1.004 ± 0.03291 | — | — | — | — |
| Fit observed futures | 0.8362 ± 0.03248 | Copy sampled forecasts | -0.1682 ± 0.02145 | [-0.1797, -0.1568] | 4.295e-15 / 1.074e-13 |

## Average distance on the same cases between pairs of independent fits or data splits

| Method | Mean ± spread | Reference | Paired change ± spread | 95% interval | Raw / adjusted p |
|---|---:|---|---:|---:|---:|
| Query original | 0 ± 0 | Copy sampled forecasts | -0.03268 ± 0.006856 | [-0.03633, -0.02903] | 6.303e-12 / 1.197e-10 |
| Copy central forecasts | 0.009936 ± 0.006013 | Copy sampled forecasts | -0.02274 ± 0.005168 | [-0.0255, -0.01999] | 1.988e-11 / 3.18e-10 |
| Copy sampled forecasts | 0.03268 ± 0.006856 | — | — | — | — |
| Fit observed futures | 0.06629 ± 0.01438 | Copy sampled forecasts | 0.03361 ± 0.01458 | [0.02584, 0.04138] | 1.436e-07 / 1.58e-06 |
| Two-coefficient copy | 0.002157 ± 0.001784 | Copy sampled forecasts | -0.03052 ± 0.006801 | [-0.03415, -0.0269] | 1.502e-11 / 2.554e-10 |
