# Directly learned return measurements

A frozen original is the network whose highest-scoring legal move we observe. V scores the board after a candidate move. Q can additionally distinguish which move led there. Direct selection takes the highest predicted move frequency. Von Neumann–Morgenstern (VNM) selection maximizes a declared expected utility. Visit-only VNM scores the final move by its signed discounted frequency under uniform continuation by both seats, taking the square root before discounting. The supplied-outcome reference adds game payoffs and uses tactical continuations.

Matched frequency fits immediate move fractions. Choice copying fits the probability of a demonstrated move. Inverse soft value fits a long-run score while penalizing its implied reward. Demonstration-return learners reward demonstrated examples and give zero to uniformly explored examples, with a uniform opponent. The optimal version maximizes the subsequent score and the entropy-regularized version rewards remaining close to uniform. Terminal-return learns the visit-only VNM utility by looking one turn ahead during training. Completed-path learns its average over complete training paths. A planner student learns the historical Q planner's scores. Line-pattern networks count all straight-line board patterns and also learn when play stops. The constant control gives every final move the same unsigned score. All fitted learners choose their highest legal score.

Agreement is the fraction of withheld moves matching the frozen original. External wins, draws and losses count both seats and four equally weighted opponent groups. Self draws count play against an exact copy. Replacement agreement compares the second choice after removing the original favorite. Planner agreement counts the same move as the archived visit-only Q planner. Means and sample standard deviations (±) summarize four fits per independent original. Each game has its own table. Percentages use 100 times the fraction. Protocol and report define each player's rule. [Methods, populations and loss definitions](DESIGN.md) · [Interpretation](README.md)

## tictactoe, 16 independent originals

| Player | Agreement % | Win % | Draw % | Loss % | Self draws % | Replacement % | Planner agreement % |
|---|---:|---:|---:|---:|---:|---:|---:|
| Frozen original | 100.00 ± 0.00 | 43.02 ± 3.10 | 56.98 ± 3.10 | 0.00 ± 0.00 | 100.00 ± 0.00 | — | — |
| Direct visit V | 54.38 ± 3.03 | 29.34 ± 3.97 | 14.14 ± 9.92 | 56.52 ± 8.85 | 10.94 ± 15.73 | — | — |
| Direct visit Q | 57.48 ± 3.33 | 29.44 ± 4.36 | 9.71 ± 7.71 | 60.84 ± 6.13 | 12.50 ± 15.81 | — | — |
| Visit-only VNM V | 66.40 ± 2.80 | 46.97 ± 1.22 | 25.74 ± 0.57 | 27.28 ± 1.26 | 0.00 ± 0.00 | — | — |
| Visit-only VNM Q | 65.99 ± 2.38 | 46.86 ± 1.20 | 25.89 ± 0.76 | 27.25 ± 1.28 | 3.12 ± 8.54 | — | — |
| Supplied-outcome VNM V | 77.46 ± 2.29 | 50.31 ± 4.17 | 29.34 ± 10.64 | 20.35 ± 10.30 | 29.69 ± 29.18 | — | — |
| Matched immediate frequency | 69.64 ± 2.31 | 38.59 ± 3.04 | 14.88 ± 10.41 | 46.53 ± 9.71 | 7.81 ± 15.05 | 74.57 ± 2.67 | 59.06 ± 1.93 |
| Matched choice copying | 75.41 ± 1.79 | 40.71 ± 2.43 | 19.37 ± 8.65 | 39.92 ± 8.17 | 9.38 ± 25.62 | 78.19 ± 2.14 | 62.34 ± 1.84 |
| Inverse soft value | 78.76 ± 1.88 | 41.80 ± 2.79 | 29.80 ± 8.47 | 28.40 ± 8.29 | 17.19 ± 26.95 | 80.42 ± 1.91 | 64.73 ± 1.65 |
| Entropy-regularized demonstration return | 58.67 ± 2.77 | 25.23 ± 4.89 | 23.23 ± 11.12 | 51.54 ± 10.73 | 43.75 ± 33.54 | 73.08 ± 3.26 | 44.74 ± 2.81 |
| VNM optimal demonstration return | 57.96 ± 2.90 | 24.27 ± 4.73 | 22.77 ± 9.90 | 52.96 ± 9.71 | 59.38 ± 30.10 | 72.34 ± 3.54 | 44.25 ± 2.83 |
| VNM terminal-return network | 62.74 ± 2.95 | 42.84 ± 1.73 | 6.51 ± 4.10 | 50.65 ± 5.05 | 0.00 ± 0.00 | 57.98 ± 2.67 | 65.82 ± 2.29 |
| VNM completed-path network | 59.33 ± 2.45 | 41.83 ± 2.59 | 14.69 ± 5.09 | 43.48 ± 5.81 | 0.00 ± 0.00 | 58.37 ± 1.88 | 66.23 ± 1.56 |
| VNM planner student | 61.73 ± 2.52 | 43.50 ± 2.02 | 18.02 ± 6.02 | 38.48 ± 5.33 | 3.12 ± 8.54 | 58.04 ± 2.19 | 69.90 ± 1.26 |
| Exploratory line-pattern VNM path V | 64.20 ± 2.51 | 42.61 ± 2.30 | 28.57 ± 2.82 | 28.81 ± 1.84 | 7.81 ± 15.05 | 56.71 ± 1.92 | 72.42 ± 2.03 |
| Exploratory line-pattern VNM path Q | 64.77 ± 2.49 | 43.48 ± 2.56 | 28.43 ± 2.09 | 28.09 ± 1.04 | 4.69 ± 10.08 | 55.50 ± 2.24 | 74.93 ± 1.50 |
| Exploratory line-pattern frequency Q | 83.67 ± 1.16 | 41.62 ± 2.48 | 35.98 ± 7.01 | 22.40 ± 6.98 | 20.31 ± 20.85 | 71.82 ± 2.01 | 63.89 ± 1.91 |
| Exploratory line-pattern VNM planner student V | 66.44 ± 2.40 | 45.22 ± 1.67 | 28.51 ± 2.01 | 26.27 ± 2.60 | 23.44 ± 21.35 | 58.95 ± 2.07 | 77.49 ± 1.79 |
| Exploratory constant terminal-score VNM V | 65.27 ± 2.20 | 46.80 ± 1.14 | 28.47 ± 3.13 | 24.73 ± 3.11 | 32.81 ± 28.46 | 60.15 ± 2.39 | 74.35 ± 1.62 |

### Fitting and held-out value errors

Training loss is in each method’s own units. Value error averages squared errors across legal moves and then boards. All terminal-utility rows, including the constant control and the planner students, are compared to the same terminal-frequency return computed using the original's actual final choices. The optimal demonstration-return rows use their respective hard or entropy-regularized targets. Planner error instead uses the historical Q planner's scores on the same boards. The Connect Four terminal-value error uses two independent path samples to remove evaluation-noise bias. Scoring time is microseconds per board in batched network evaluation, including the line-pattern encoding where used and excluding preparation of the initial board tensor.

| Method | Training loss | Validation loss | Training agreement % | Value error | Planner error | Batched µs/board |
|---|---:|---:|---:|---:|---:|---:|
| Matched immediate frequency | 0.1159 ± 0.00568 | 0.1316 ± 0.0083 | 74.99 ± 1.57 | — | — | 0.249 ± 0.0801 |
| Matched choice copying | 0.4827 ± 0.0239 | 0.6068 ± 0.0441 | 81.82 ± 0.983 | — | — | 0.1844 ± 0.0231 |
| Inverse soft value | 0.4095 ± 0.0264 | 0.5748 ± 0.0441 | 87.12 ± 1.2 | — | — | 0.1551 ± 0.0171 |
| Entropy-regularized demonstration return | 0.2185 ± 0.0049 | 0.227 ± 0.00553 | 61.55 ± 2.61 | 0.1363 ± 0.00947 | — | 0.148 ± 0.0139 |
| VNM optimal demonstration return | 0.2229 ± 0.00468 | 0.2313 ± 0.00589 | 60.44 ± 2.73 | 0.1303 ± 0.00817 | — | 0.1438 ± 0.0131 |
| VNM terminal-return network | 0.1015 ± 0.00828 | 0.1226 ± 0.0101 | 63.25 ± 2.33 | 0.2205 ± 0.0139 | 0.11 ± 0.00718 | 0.1649 ± 0.0129 |
| VNM completed-path network | 0.1332 ± 0.00429 | 0.1218 ± 0.00743 | 60.62 ± 2.37 | 0.1678 ± 0.012 | 0.09644 ± 0.00917 | 0.163 ± 0.0201 |
| VNM planner student | 0.06 ± 0.00281 | 0.0733 ± 0.00464 | 61.99 ± 2.2 | 0.1757 ± 0.00962 | 0.07568 ± 0.00504 | 0.1627 ± 0.0173 |
| Exploratory line-pattern VNM path V | 0.0298 ± 0.00494 | 0.06956 ± 0.0135 | 63.88 ± 1.53 | 0.07287 ± 0.0106 | 0.04667 ± 0.0062 | 3.035 ± 0.232 |
| Exploratory line-pattern VNM path Q | 0.02641 ± 0.00287 | 0.04632 ± 0.00411 | 65.38 ± 1.44 | 0.03549 ± 0.00302 | 0.04182 ± 0.00397 | 3.32 ± 0.379 |
| Exploratory line-pattern frequency Q | 0.06005 ± 0.00287 | 0.09651 ± 0.00549 | 92.82 ± 0.58 | — | — | 3.191 ± 0.168 |
| Exploratory line-pattern VNM planner student V | 0.004656 ± 0.000976 | 0.02391 ± 0.00802 | 65.38 ± 1.74 | 0.09599 ± 0.0109 | 0.02198 ± 0.00444 | 3.103 ± 0.231 |
| Exploratory constant terminal-score VNM V | 0.0005494 ± 0.000174 | 0.01722 ± 0.00774 | 64 ± 1.51 | 0.09365 ± 0.011 | 0.02476 ± 0.00436 | 3.146 ± 0.319 |

### Planned paired changes in percentage points

A paired change subtracts the reference within original. The 95% interval describes uncertainty in the mean across originals. The two-sided p-value is the probability under a zero-mean reference of a difference at least as extreme. Holm adjusts all planned comparisons across both games. The machine-readable summary also gives the secondary family of paired comparisons, including comparisons among new methods and with the historical direct networks.

| Method minus reference | Measure | Change ± spread | 95% interval | Raw / adjusted p |
|---|---|---:|---:|---:|
| Inverse soft value minus Matched immediate frequency | win | +3.21 ± 2.52 | [+1.86, +4.55] | 0.000131 / 0.00171 |
| Inverse soft value minus Matched immediate frequency | agreement | +9.12 ± 1.64 | [+8.25, +9.99] | 6.46e-13 / 2.26e-11 |
| Inverse soft value minus Visit-only VNM Q | win | -5.06 ± 3.20 | [-6.77, -3.36] | 1.37e-05 / 0.000205 |
| Inverse soft value minus Visit-only VNM Q | agreement | +12.77 ± 2.57 | [+11.40, +14.14] | 3.39e-12 / 1.15e-10 |
| VNM optimal demonstration return minus Matched immediate frequency | win | -14.32 ± 3.51 | [-16.19, -12.45] | 5.85e-11 / 1.7e-09 |
| VNM optimal demonstration return minus Matched immediate frequency | agreement | -11.69 ± 1.99 | [-12.74, -10.63] | 2.94e-13 / 1.09e-11 |
| VNM optimal demonstration return minus Visit-only VNM Q | win | -22.59 ± 4.82 | [-25.16, -20.02] | 7.94e-12 / 2.54e-10 |
| VNM optimal demonstration return minus Visit-only VNM Q | agreement | -8.04 ± 4.03 | [-10.18, -5.89] | 8.91e-07 / 1.69e-05 |
| Entropy-regularized demonstration return minus Matched immediate frequency | win | -13.36 ± 3.34 | [-15.14, -11.58] | 7.8e-11 / 2.18e-09 |
| Entropy-regularized demonstration return minus Matched immediate frequency | agreement | -10.97 ± 1.96 | [-12.01, -9.93] | 5.95e-13 / 2.14e-11 |
| Entropy-regularized demonstration return minus Visit-only VNM Q | win | -21.63 ± 4.91 | [-24.24, -19.01] | 1.96e-11 / 6.07e-10 |
| Entropy-regularized demonstration return minus Visit-only VNM Q | agreement | -7.32 ± 3.91 | [-9.40, -5.24] | 1.92e-06 / 3.45e-05 |
| VNM terminal-return network minus Matched immediate frequency | win | +4.25 ± 3.66 | [+2.30, +6.20] | 0.000318 / 0.00382 |
| VNM terminal-return network minus Matched immediate frequency | agreement | -6.90 ± 2.38 | [-8.17, -5.63] | 7.1e-09 / 1.49e-07 |
| VNM terminal-return network minus Visit-only VNM Q | win | -4.02 ± 2.29 | [-5.24, -2.80] | 4.17e-06 / 7.08e-05 |
| VNM terminal-return network minus Visit-only VNM Q | agreement | -3.25 ± 2.81 | [-4.75, -1.75] | 0.000331 / 0.00382 |
| VNM completed-path network minus Matched immediate frequency | win | +3.24 ± 3.63 | [+1.31, +5.17] | 0.00278 / 0.025 |
| VNM completed-path network minus Matched immediate frequency | agreement | -10.31 ± 2.13 | [-11.44, -9.17] | 5.01e-12 / 1.65e-10 |
| VNM completed-path network minus Visit-only VNM Q | win | -5.03 ± 2.87 | [-6.56, -3.50] | 4.22e-06 / 7.08e-05 |
| VNM completed-path network minus Visit-only VNM Q | agreement | -6.66 ± 2.04 | [-7.74, -5.57] | 1.32e-09 / 3.18e-08 |

## connect4, 16 independent originals

| Player | Agreement % | Win % | Draw % | Loss % | Self draws % | Replacement % | Planner agreement % |
|---|---:|---:|---:|---:|---:|---:|---:|
| Frozen original | 100.00 ± 0.00 | 59.30 ± 11.40 | 0.76 ± 2.17 | 39.94 ± 12.73 | 1.03 ± 1.50 | — | — |
| Direct visit V | 71.97 ± 4.49 | 37.62 ± 12.19 | 0.27 ± 0.62 | 62.11 ± 12.39 | 1.56 ± 1.83 | — | — |
| Direct visit Q | 87.97 ± 10.79 | 51.42 ± 4.72 | 0.00 ± 0.00 | 48.58 ± 4.72 | 0.54 ± 0.68 | — | — |
| Visit-only VNM V | 37.65 ± 6.54 | 84.38 ± 8.85 | 0.34 ± 0.53 | 15.28 ± 9.11 | 2.49 ± 3.84 | — | — |
| Visit-only VNM Q | 36.10 ± 5.16 | 82.62 ± 9.09 | 0.27 ± 0.51 | 17.11 ± 9.15 | 2.54 ± 3.01 | — | — |
| Supplied-outcome VNM V | 30.83 ± 6.73 | 91.36 ± 3.03 | 0.66 ± 0.74 | 7.98 ± 3.01 | 0.59 ± 0.67 | — | — |
| Matched immediate frequency | 89.08 ± 11.06 | 51.32 ± 4.04 | 0.00 ± 0.00 | 48.68 ± 4.04 | 0.63 ± 1.04 | 34.22 ± 6.91 | 28.51 ± 9.42 |
| Matched choice copying | 89.14 ± 10.97 | 51.51 ± 4.06 | 0.02 ± 0.10 | 48.46 ± 4.09 | 0.54 ± 0.89 | 64.30 ± 18.49 | 28.67 ± 9.35 |
| Inverse soft value | 89.00 ± 11.14 | 51.29 ± 4.75 | 0.02 ± 0.10 | 48.68 ± 4.80 | 0.54 ± 0.79 | 51.55 ± 9.19 | 28.73 ± 9.33 |
| Entropy-regularized demonstration return | 89.25 ± 10.95 | 51.32 ± 4.42 | 0.22 ± 0.88 | 48.46 ± 4.52 | 2.10 ± 3.73 | 32.81 ± 3.90 | 28.56 ± 9.43 |
| VNM optimal demonstration return | 89.19 ± 11.00 | 50.56 ± 4.27 | 0.00 ± 0.00 | 49.44 ± 4.27 | 1.71 ± 2.60 | 30.06 ± 5.05 | 28.52 ± 9.46 |
| VNM terminal-return network | 34.46 ± 16.07 | 43.97 ± 5.58 | 0.07 ± 0.21 | 55.96 ± 5.66 | 0.00 ± 0.00 | 26.48 ± 8.31 | 22.11 ± 5.18 |
| VNM completed-path network | 29.78 ± 18.81 | 43.55 ± 4.42 | 0.02 ± 0.10 | 56.42 ± 4.42 | 0.00 ± 0.00 | 22.34 ± 7.54 | 22.76 ± 5.56 |
| VNM planner student | 32.16 ± 16.13 | 48.93 ± 4.79 | 0.00 ± 0.00 | 51.07 ± 4.79 | 0.00 ± 0.00 | 26.53 ± 8.94 | 25.04 ± 4.07 |
| Exploratory line-pattern VNM path V | 32.29 ± 14.01 | 88.50 ± 3.50 | 0.02 ± 0.10 | 11.47 ± 3.51 | 1.95 ± 4.32 | 26.35 ± 11.89 | 44.79 ± 6.84 |
| Exploratory line-pattern VNM path Q | 37.71 ± 12.14 | 80.37 ± 3.94 | 0.12 ± 0.19 | 19.51 ± 3.95 | 0.20 ± 0.35 | 27.59 ± 10.35 | 44.26 ± 4.81 |
| Exploratory line-pattern frequency Q | 94.80 ± 4.99 | 53.88 ± 6.63 | 0.29 ± 0.69 | 45.83 ± 7.16 | 0.49 ± 0.85 | 32.98 ± 9.23 | 33.48 ± 5.73 |
| Exploratory line-pattern VNM planner student V | 37.77 ± 11.76 | 88.28 ± 4.13 | 0.24 ± 0.40 | 11.47 ± 4.05 | 3.12 ± 7.01 | 28.07 ± 9.49 | 51.30 ± 5.37 |
| Exploratory constant terminal-score VNM V | 31.55 ± 15.76 | 92.04 ± 2.37 | 0.17 ± 0.28 | 7.79 ± 2.35 | 2.69 ± 4.50 | 28.28 ± 13.42 | 49.20 ± 5.37 |

### Fitting and held-out value errors

Training loss is in each method’s own units. Value error averages squared errors across legal moves and then boards. All terminal-utility rows, including the constant control and the planner students, are compared to the same terminal-frequency return computed using the original's actual final choices. The optimal demonstration-return rows use their respective hard or entropy-regularized targets. Planner error instead uses the historical Q planner's scores on the same boards. The Connect Four terminal-value error uses two independent path samples to remove evaluation-noise bias. Scoring time is microseconds per board in batched network evaluation, including the line-pattern encoding where used and excluding preparation of the initial board tensor.

| Method | Training loss | Validation loss | Training agreement % | Value error | Planner error | Batched µs/board |
|---|---:|---:|---:|---:|---:|---:|
| Matched immediate frequency | 0.07027 ± 0.019 | 0.0827 ± 0.0221 | 77.64 ± 7.75 | — | — | 0.2341 ± 0.0196 |
| Matched choice copying | 0.5198 ± 0.175 | 0.6862 ± 0.245 | 80.84 ± 6.2 | — | — | 0.225 ± 0.0179 |
| Inverse soft value | 0.5097 ± 0.212 | 0.7305 ± 0.247 | 83.43 ± 7.49 | — | — | 0.2183 ± 0.013 |
| Entropy-regularized demonstration return | 0.182 ± 0.0189 | 0.197 ± 0.0219 | 73.85 ± 8.12 | — | — | 0.2222 ± 0.0167 |
| VNM optimal demonstration return | 0.2438 ± 0.0183 | 0.2676 ± 0.0226 | 71.97 ± 8.52 | — | — | 0.2195 ± 0.0151 |
| VNM terminal-return network | 0.01741 ± 0.00233 | 0.01985 ± 0.00347 | 31.23 ± 5.69 | 0.03723 ± 0.0209 | 0.02382 ± 0.00458 | 0.2256 ± 0.0196 |
| VNM completed-path network | 0.01926 ± 0.0013 | 0.01136 ± 0.00257 | 27.15 ± 5.53 | 0.03746 ± 0.0208 | 0.02434 ± 0.00518 | 0.2281 ± 0.0183 |
| VNM planner student | 0.02009 ± 0.0023 | 0.02399 ± 0.00246 | 28.74 ± 4.3 | 0.03797 ± 0.0194 | 0.02404 ± 0.00486 | 0.2262 ± 0.0179 |
| Exploratory line-pattern VNM path V | 0.007488 ± 0.00377 | 0.01098 ± 0.00372 | 26 ± 8.34 | 0.02207 ± 0.0074 | 0.01903 ± 0.00391 | 7.842 ± 0.456 |
| Exploratory line-pattern VNM path Q | 0.007231 ± 0.00349 | 0.01137 ± 0.00312 | 27.42 ± 6.11 | 0.02072 ± 0.00835 | 0.01793 ± 0.00406 | 8.173 ± 0.457 |
| Exploratory line-pattern frequency Q | 0.04511 ± 0.0114 | 0.07398 ± 0.0183 | 89.3 ± 3.1 | — | — | 8.018 ± 0.581 |
| Exploratory line-pattern VNM planner student V | 0.006854 ± 0.000673 | 0.01332 ± 0.00191 | 29.61 ± 7.32 | 0.02249 ± 0.00689 | 0.01407 ± 0.00256 | 8.071 ± 0.566 |
| Exploratory constant terminal-score VNM V | 0.008623 ± 0.000989 | 0.01447 ± 0.0014 | 24.64 ± 10.8 | 0.03083 ± 0.00867 | 0.02285 ± 0.00374 | 8.811 ± 0.646 |

### Planned paired changes in percentage points

A paired change subtracts the reference within original. The 95% interval describes uncertainty in the mean across originals. The two-sided p-value is the probability under a zero-mean reference of a difference at least as extreme. Holm adjusts all planned comparisons across both games. The machine-readable summary also gives the secondary family of paired comparisons, including comparisons among new methods and with the historical direct networks.

| Method minus reference | Measure | Change ± spread | 95% interval | Raw / adjusted p |
|---|---|---:|---:|---:|
| Inverse soft value minus Matched immediate frequency | win | -0.02 ± 2.73 | [-1.67, +1.62] | 0.973 / 1 |
| Inverse soft value minus Matched immediate frequency | agreement | -0.08 ± 0.71 | [-0.51, +0.35] | 0.684 / 1 |
| Inverse soft value minus Visit-only VNM Q | win | -31.32 ± 9.62 | [-35.79, -26.86] | 7.74e-10 / 1.93e-08 |
| Inverse soft value minus Visit-only VNM Q | agreement | +52.90 ± 12.34 | [+49.96, +55.84] | 2.7e-15 / 1.02e-13 |
| VNM optimal demonstration return minus Matched immediate frequency | win | -0.76 ± 1.62 | [-1.70, +0.18] | 0.102 / 0.614 |
| VNM optimal demonstration return minus Matched immediate frequency | agreement | +0.11 ± 0.35 | [-0.10, +0.31] | 0.261 / 1 |
| VNM optimal demonstration return minus Visit-only VNM Q | win | -32.06 ± 9.72 | [-36.54, -27.57] | 3.49e-09 / 7.67e-08 |
| VNM optimal demonstration return minus Visit-only VNM Q | agreement | +53.09 ± 12.27 | [+50.15, +56.02] | 2.06e-15 / 8.05e-14 |
| Entropy-regularized demonstration return minus Matched immediate frequency | win | +0.00 ± 0.99 | [-0.49, +0.49] | 1 / 1 |
| Entropy-regularized demonstration return minus Matched immediate frequency | agreement | +0.17 ± 0.34 | [-0.03, +0.36] | 0.0821 / 0.575 |
| Entropy-regularized demonstration return minus Visit-only VNM Q | win | -31.30 ± 9.27 | [-35.64, -26.96] | 2.81e-09 / 6.46e-08 |
| Entropy-regularized demonstration return minus Visit-only VNM Q | agreement | +53.14 ± 12.21 | [+50.23, +56.06] | 1.87e-15 / 7.49e-14 |
| VNM terminal-return network minus Matched immediate frequency | win | -7.35 ± 6.47 | [-10.93, -3.77] | 0.000605 / 0.00605 |
| VNM terminal-return network minus Matched immediate frequency | agreement | -54.62 ± 14.12 | [-62.23, -47.00] | 5.04e-10 / 1.31e-08 |
| VNM terminal-return network minus Visit-only VNM Q | win | -38.65 ± 10.11 | [-43.13, -34.17] | 1.13e-10 / 3.05e-09 |
| VNM terminal-return network minus Visit-only VNM Q | agreement | -1.64 ± 14.04 | [-8.21, +4.93] | 0.599 / 1 |
| VNM completed-path network minus Matched immediate frequency | win | -7.76 ± 5.53 | [-10.59, -4.94] | 3.97e-05 / 0.000556 |
| VNM completed-path network minus Matched immediate frequency | agreement | -59.31 ± 12.33 | [-66.26, -52.36] | 2.62e-08 / 5.25e-07 |
| VNM completed-path network minus Visit-only VNM Q | win | -39.06 ± 11.04 | [-43.37, -34.76] | 2.36e-11 / 7.07e-10 |
| VNM completed-path network minus Visit-only VNM Q | agreement | -6.33 ± 17.89 | [-12.07, -0.59] | 0.0339 / 0.271 |
