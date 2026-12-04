# Hidden-unit measurements

A hidden unit supplies one number to the next layer. Direct copying fits the fraction of visits taking each legal move. Von Neumann–Morgenstern (VNM) here means choosing the highest learned expected score of a complete game under uniform continuations. Its unsigned final-move score is constant or depends on the demonstrated final choice. Width counts units in the last hidden layer. Depth counts hidden layers. Fixed means that the hidden weights retain their random initialization. Each cell gives the mean ± sample standard deviation across 16 originals after averaging both partitions and both network initializations. Board examples and interpretations are in the [phase report](../../PHASE_VIII.md).

## Architectures

Agreement is the percentage of withheld boards on which the original's move is recovered. Win, draw and loss percentages give both seats and four opponent groups equal weight. Loss during fitting is the mean squared value error plus 0.1 times the negative log probability of the correct stopping indicator. Each board and then its eligible moves receive equal weight.

### tictactoe

| Objective | Width | Depth | Hidden weights | Fitting loss | Value squared error | Agreement % | Win % | Draw % | Loss % |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|
| Copying, board and move | 2 | 2 | trained | 0.152 ± 0.044 | 0.116 ± 0.035 | 69.6 ± 9.7 | 38.9 ± 3.4 | 28.4 ± 11.7 | 32.7 ± 14.2 |
| Copying, board and move | 8 | 2 | trained | 0.079 ± 0.007 | 0.076 ± 0.006 | 80.5 ± 2.2 | 41.1 ± 3.8 | 37.1 ± 8.0 | 21.8 ± 8.2 |
| Copying, board and move | 1 | 2 | trained | 0.193 ± 0.023 | 0.144 ± 0.020 | 60.8 ± 5.1 | 36.9 ± 3.4 | 21.2 ± 7.4 | 41.9 ± 9.3 |
| Copying, board and move | 32 | 2 | trained | 0.066 ± 0.005 | 0.065 ± 0.005 | 82.1 ± 1.7 | 41.7 ± 4.0 | 37.0 ± 9.0 | 21.3 ± 9.9 |
| Copying, board and move | 8 | 1 | trained | 0.134 ± 0.007 | 0.121 ± 0.007 | 72.4 ± 2.7 | 36.8 ± 4.9 | 30.5 ± 12.2 | 32.7 ± 14.0 |
| Copying, board and move | 8 | 3 | trained | 0.062 ± 0.006 | 0.060 ± 0.005 | 82.2 ± 1.8 | 41.2 ± 3.0 | 37.5 ± 9.4 | 21.3 ± 10.0 |
| Copying, board and move | 8 | 2 | fixed | 0.274 ± 0.003 | 0.218 ± 0.003 | 40.1 ± 4.3 | 24.3 ± 5.1 | 12.8 ± 6.0 | 62.8 ± 6.6 |
| VNM, constant final score | 2 | 2 | trained | 0.062 ± 0.042 | 0.041 ± 0.034 | 59.5 ± 3.3 | 44.3 ± 2.5 | 24.4 ± 5.0 | 31.3 ± 6.4 |
| VNM, constant final score | 8 | 2 | trained | 0.001 ± 0.000 | 0.001 ± 0.000 | 63.8 ± 2.8 | 46.7 ± 1.2 | 27.6 ± 3.3 | 25.7 ± 3.0 |
| VNM, constant final score | 1 | 2 | trained | 0.153 ± 0.064 | 0.109 ± 0.059 | 51.7 ± 6.8 | 40.0 ± 4.6 | 15.1 ± 6.4 | 44.8 ± 10.5 |
| VNM, constant final score | 32 | 2 | trained | 0.001 ± 0.000 | 0.000 ± 0.000 | 63.8 ± 2.7 | 47.4 ± 1.2 | 28.2 ± 3.3 | 24.4 ± 3.1 |
| VNM, constant final score | 8 | 1 | trained | 0.026 ± 0.003 | 0.015 ± 0.003 | 65.3 ± 2.7 | 46.5 ± 1.5 | 32.0 ± 4.8 | 21.5 ± 5.0 |
| VNM, constant final score | 8 | 3 | trained | 0.001 ± 0.002 | 0.001 ± 0.000 | 63.8 ± 2.8 | 47.1 ± 1.0 | 29.3 ± 3.2 | 23.6 ± 2.7 |
| VNM, constant final score | 8 | 2 | fixed | 0.267 ± 0.013 | 0.212 ± 0.011 | 37.6 ± 2.2 | 24.5 ± 2.5 | 11.0 ± 6.2 | 64.5 ± 5.3 |
| VNM, demonstrated final move | 2 | 2 | trained | 0.112 ± 0.050 | 0.085 ± 0.045 | 58.5 ± 4.4 | 42.0 ± 2.3 | 23.7 ± 6.1 | 34.2 ± 7.7 |
| VNM, demonstrated final move | 8 | 2 | trained | 0.030 ± 0.003 | 0.029 ± 0.003 | 62.5 ± 3.2 | 43.3 ± 1.9 | 27.3 ± 3.4 | 29.4 ± 4.3 |
| VNM, demonstrated final move | 1 | 2 | trained | 0.226 ± 0.091 | 0.178 ± 0.086 | 51.3 ± 6.2 | 38.2 ± 3.9 | 16.9 ± 9.1 | 44.8 ± 12.1 |
| VNM, demonstrated final move | 32 | 2 | trained | 0.029 ± 0.003 | 0.029 ± 0.003 | 62.6 ± 3.8 | 42.4 ± 2.0 | 28.3 ± 3.8 | 29.3 ± 3.8 |
| VNM, demonstrated final move | 8 | 1 | trained | 0.074 ± 0.007 | 0.058 ± 0.006 | 64.5 ± 3.5 | 44.5 ± 1.7 | 27.8 ± 6.7 | 27.7 ± 6.0 |
| VNM, demonstrated final move | 8 | 3 | trained | 0.031 ± 0.006 | 0.030 ± 0.004 | 62.6 ± 3.5 | 42.5 ± 2.3 | 28.1 ± 2.2 | 29.4 ± 2.6 |
| VNM, demonstrated final move | 8 | 2 | fixed | 0.377 ± 0.022 | 0.322 ± 0.021 | 37.3 ± 2.1 | 24.6 ± 2.9 | 11.6 ± 6.7 | 63.9 ± 6.1 |
| Copying, board alone | 2 | 2 | trained | 0.163 ± 0.028 | 0.132 ± 0.023 | 64.6 ± 8.4 | 38.3 ± 3.4 | 28.2 ± 12.3 | 33.5 ± 14.0 |
| Copying, board alone | 8 | 2 | trained | 0.104 ± 0.008 | 0.102 ± 0.007 | 74.1 ± 2.9 | 41.7 ± 2.3 | 37.4 ± 9.7 | 20.9 ± 10.2 |
| Copying, board alone | 1 | 2 | trained | 0.214 ± 0.039 | 0.166 ± 0.035 | 55.4 ± 10.9 | 36.1 ± 3.9 | 20.3 ± 12.8 | 43.6 ± 15.1 |
| Copying, board alone | 32 | 2 | trained | 0.102 ± 0.007 | 0.101 ± 0.006 | 74.7 ± 3.0 | 41.4 ± 3.0 | 36.8 ± 9.6 | 21.9 ± 9.9 |
| Copying, board alone | 8 | 1 | trained | 0.138 ± 0.008 | 0.127 ± 0.007 | 71.8 ± 3.0 | 39.5 ± 3.3 | 35.4 ± 10.5 | 25.1 ± 12.8 |
| Copying, board alone | 8 | 3 | trained | 0.105 ± 0.015 | 0.101 ± 0.011 | 73.7 ± 3.0 | 40.4 ± 3.1 | 37.6 ± 11.5 | 22.0 ± 12.6 |
| Copying, board alone | 8 | 2 | fixed | 0.268 ± 0.009 | 0.214 ± 0.007 | 38.8 ± 3.4 | 23.2 ± 3.8 | 14.1 ± 6.0 | 62.7 ± 6.3 |

### connect4

| Objective | Width | Depth | Hidden weights | Fitting loss | Value squared error | Agreement % | Win % | Draw % | Loss % |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|
| Copying, board and move | 2 | 2 | trained | 0.114 ± 0.025 | 0.089 ± 0.023 | 68.3 ± 23.5 | 50.9 ± 2.6 | 0.0 ± 0.0 | 49.1 ± 2.6 |
| Copying, board and move | 8 | 2 | trained | 0.061 ± 0.013 | 0.057 ± 0.014 | 92.9 ± 7.3 | 51.9 ± 4.0 | 0.0 ± 0.0 | 48.1 ± 4.0 |
| Copying, board and move | 1 | 2 | trained | 0.146 ± 0.024 | 0.115 ± 0.026 | 47.9 ± 27.1 | 50.5 ± 2.2 | 0.0 ± 0.0 | 49.5 ± 2.2 |
| Copying, board and move | 32 | 2 | trained | 0.052 ± 0.013 | 0.051 ± 0.013 | 94.2 ± 6.1 | 51.8 ± 3.8 | 0.0 ± 0.0 | 48.2 ± 3.8 |
| Copying, board and move | 8 | 1 | trained | 0.093 ± 0.013 | 0.080 ± 0.015 | 89.2 ± 11.1 | 51.6 ± 3.4 | 0.0 ± 0.1 | 48.3 ± 3.4 |
| Copying, board and move | 8 | 3 | trained | 0.053 ± 0.015 | 0.051 ± 0.014 | 94.3 ± 6.0 | 52.1 ± 4.6 | 0.0 ± 0.0 | 47.9 ± 4.6 |
| Copying, board and move | 8 | 2 | fixed | 0.183 ± 0.010 | 0.156 ± 0.006 | 22.3 ± 10.0 | 38.0 ± 5.6 | 0.0 ± 0.1 | 61.9 ± 5.6 |
| VNM, constant final score | 2 | 2 | trained | 0.041 ± 0.017 | 0.023 ± 0.012 | 23.1 ± 17.6 | 81.7 ± 12.5 | 0.1 ± 0.2 | 18.2 ± 12.5 |
| VNM, constant final score | 8 | 2 | trained | 0.013 ± 0.001 | 0.010 ± 0.002 | 25.1 ± 13.0 | 92.1 ± 2.1 | 0.3 ± 0.5 | 7.6 ± 2.3 |
| VNM, constant final score | 1 | 2 | trained | 0.066 ± 0.023 | 0.037 ± 0.018 | 18.9 ± 17.7 | 72.9 ± 10.3 | 0.0 ± 0.1 | 27.0 ± 10.3 |
| VNM, constant final score | 32 | 2 | trained | 0.009 ± 0.001 | 0.009 ± 0.001 | 25.0 ± 12.7 | 92.1 ± 1.6 | 0.3 ± 0.6 | 7.5 ± 1.8 |
| VNM, constant final score | 8 | 1 | trained | 0.027 ± 0.006 | 0.017 ± 0.003 | 25.5 ± 13.5 | 87.9 ± 3.6 | 0.1 ± 0.2 | 12.0 ± 3.5 |
| VNM, constant final score | 8 | 3 | trained | 0.012 ± 0.008 | 0.011 ± 0.006 | 25.0 ± 13.0 | 91.2 ± 2.7 | 0.2 ± 0.3 | 8.6 ± 2.8 |
| VNM, constant final score | 8 | 2 | fixed | 0.092 ± 0.028 | 0.065 ± 0.021 | 15.5 ± 4.3 | 35.1 ± 6.4 | 0.2 ± 0.3 | 64.6 ± 6.3 |
| VNM, demonstrated final move | 2 | 2 | trained | 0.038 ± 0.013 | 0.018 ± 0.006 | 24.0 ± 16.7 | 74.6 ± 10.9 | 0.1 ± 0.2 | 25.2 ± 10.9 |
| VNM, demonstrated final move | 8 | 2 | trained | 0.013 ± 0.004 | 0.010 ± 0.004 | 26.5 ± 11.3 | 85.0 ± 6.1 | 0.1 ± 0.2 | 14.9 ± 6.1 |
| VNM, demonstrated final move | 1 | 2 | trained | 0.051 ± 0.009 | 0.022 ± 0.004 | 19.3 ± 17.3 | 64.9 ± 7.5 | 0.2 ± 0.4 | 34.9 ± 7.3 |
| VNM, demonstrated final move | 32 | 2 | trained | 0.009 ± 0.004 | 0.008 ± 0.004 | 26.3 ± 11.8 | 85.0 ± 4.7 | 0.2 ± 0.5 | 14.8 ± 4.8 |
| VNM, demonstrated final move | 8 | 1 | trained | 0.027 ± 0.006 | 0.015 ± 0.003 | 25.4 ± 10.0 | 82.1 ± 5.5 | 0.3 ± 0.7 | 17.6 ± 5.2 |
| VNM, demonstrated final move | 8 | 3 | trained | 0.011 ± 0.007 | 0.009 ± 0.005 | 26.8 ± 12.1 | 83.9 ± 6.0 | 0.2 ± 0.3 | 15.9 ± 6.0 |
| VNM, demonstrated final move | 8 | 2 | fixed | 0.058 ± 0.005 | 0.031 ± 0.008 | 14.2 ± 3.8 | 36.3 ± 5.2 | 0.3 ± 0.4 | 63.5 ± 5.4 |
| Copying, board alone | 2 | 2 | trained | 0.142 ± 0.015 | 0.118 ± 0.013 | 60.2 ± 14.3 | 49.1 ± 13.3 | 0.1 ± 0.2 | 50.8 ± 13.4 |
| Copying, board alone | 8 | 2 | trained | 0.099 ± 0.013 | 0.095 ± 0.013 | 81.1 ± 5.3 | 50.5 ± 17.3 | 0.1 ± 0.3 | 49.4 ± 17.4 |
| Copying, board alone | 1 | 2 | trained | 0.158 ± 0.015 | 0.128 ± 0.015 | 49.9 ± 19.2 | 48.9 ± 12.0 | 0.0 ± 0.1 | 51.1 ± 12.0 |
| Copying, board alone | 32 | 2 | trained | 0.089 ± 0.012 | 0.088 ± 0.012 | 82.0 ± 3.1 | 50.0 ± 17.6 | 0.2 ± 0.4 | 49.8 ± 17.6 |
| Copying, board alone | 8 | 1 | trained | 0.131 ± 0.012 | 0.118 ± 0.010 | 71.8 ± 6.4 | 54.7 ± 13.1 | 0.2 ± 0.2 | 45.1 ± 13.2 |
| Copying, board alone | 8 | 3 | trained | 0.096 ± 0.013 | 0.092 ± 0.012 | 78.2 ± 5.3 | 44.6 ± 23.0 | 0.5 ± 1.0 | 55.0 ± 23.4 |
| Copying, board alone | 8 | 2 | fixed | 0.183 ± 0.010 | 0.156 ± 0.007 | 15.5 ± 5.0 | 36.5 ± 6.2 | 0.1 ± 0.2 | 63.4 ± 6.3 |

## Confirmation comparisons

Association is the absolute held-out correlation of a unit selected for its association on training boards. Favorite compares copying minus constant-score VNM. Stopping compares constant-score VNM minus copying. The intervention changes one candidate board's most influential unit to another legal board's activity. The move-change comparison subtracts copying from constant-score VNM. Each row gives the paired difference, its sample spread, individual 95% interval and two-sided p-value under a zero average difference. The last column adjusts all 12 tests together by Holm's method.

| Game | Width | Measure | Mean difference ± spread | 95% interval | Raw p | Adjusted p |
|---|---:|---|---:|---:|---:|---:|
| tictactoe | 2 | favorite_r | +0.166 ± 0.155 | [0.083, 0.248] | 0.000656 | 0.00356 |
| tictactoe | 8 | favorite_r | +0.193 ± 0.030 | [0.177, 0.209] | 7.43e-14 | 8.18e-13 |
| tictactoe | 2 | stop_r | +0.088 ± 0.220 | [-0.029, 0.206] | 0.129 | 0.129 |
| tictactoe | 8 | stop_r | +0.020 ± 0.026 | [0.006, 0.034] | 0.00691 | 0.0148 |
| tictactoe | 2 | anchor_flip | +0.061 ± 0.074 | [0.021, 0.100] | 0.00493 | 0.0148 |
| tictactoe | 8 | anchor_flip | +0.063 ± 0.059 | [0.032, 0.095] | 0.000593 | 0.00356 |
| connect4 | 2 | favorite_r | +0.537 ± 0.250 | [0.415, 0.659] | 1.85e-07 | 1.67e-06 |
| connect4 | 8 | favorite_r | +0.716 ± 0.215 | [0.707, 0.725] | 2.01e-24 | 2.41e-23 |
| connect4 | 2 | stop_r | +0.296 ± 0.275 | [0.174, 0.418] | 0.000201 | 0.00141 |
| connect4 | 8 | stop_r | +0.162 ± 0.109 | [0.118, 0.206] | 2.6e-06 | 2.08e-05 |
| connect4 | 2 | anchor_flip | +0.125 ± 0.122 | [0.061, 0.188] | 0.000891 | 0.00356 |
| connect4 | 8 | anchor_flip | +0.191 ± 0.032 | [0.173, 0.209] | 3.55e-12 | 3.55e-11 |

## Seat-specific and earlier-layer predictions

The two single units are selected on training boards, one per absolute seat. Explained variance measures held-out squared-error reduction relative to always predicting the training mean. A negative result means greater error than that reference. The routed probe fits a different linear combination of the whole layer for each mover. The final two columns count the percent of withheld moves changed by replacing the three selected earlier contributions to one final unit, or three randomly chosen contributions. X and O chances here use random continuations. The archive also gives the three outcomes under original self-play.

| Game and objective | Width | Single X | Single O | Whole layer X | Whole layer O | Routed X | Routed O | Selected flip % | Random flip % |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| tictactoe Copying, board and move | 2 | -0.00 ± 0.01 | -0.01 ± 0.01 | -0.01 ± 0.02 | -0.01 ± 0.02 | 0.29 ± 0.10 | 0.27 ± 0.10 | 4.8 ± 1.4 | 1.6 ± 0.8 |
| tictactoe Copying, board and move | 8 | -0.01 ± 0.03 | -0.02 ± 0.02 | 0.02 ± 0.03 | -0.01 ± 0.03 | 0.52 ± 0.05 | 0.51 ± 0.04 | 3.4 ± 1.4 | 1.1 ± 0.7 |
| tictactoe VNM, constant final score | 2 | -0.01 ± 0.02 | -0.01 ± 0.01 | -0.01 ± 0.02 | -0.01 ± 0.02 | 0.50 ± 0.08 | 0.72 ± 0.13 | 6.5 ± 1.7 | 2.9 ± 1.0 |
| tictactoe VNM, constant final score | 8 | -0.01 ± 0.03 | 0.00 ± 0.03 | 0.06 ± 0.05 | 0.11 ± 0.07 | 0.66 ± 0.04 | 0.90 ± 0.02 | 5.7 ± 2.0 | 2.3 ± 1.2 |
| tictactoe VNM, demonstrated final move | 2 | -0.01 ± 0.01 | 0.00 ± 0.01 | -0.01 ± 0.02 | 0.00 ± 0.02 | 0.41 ± 0.08 | 0.65 ± 0.11 | 6.9 ± 1.8 | 3.0 ± 0.9 |
| tictactoe VNM, demonstrated final move | 8 | -0.00 ± 0.03 | 0.03 ± 0.03 | 0.04 ± 0.03 | 0.13 ± 0.04 | 0.61 ± 0.05 | 0.80 ± 0.02 | 6.8 ± 2.3 | 2.3 ± 0.9 |
| tictactoe Copying, board alone | 2 | -0.00 ± 0.02 | -0.01 ± 0.01 | -0.01 ± 0.02 | -0.01 ± 0.01 | 0.32 ± 0.09 | 0.29 ± 0.09 | 5.1 ± 1.0 | 2.0 ± 0.8 |
| tictactoe Copying, board alone | 8 | -0.01 ± 0.02 | -0.01 ± 0.02 | 0.01 ± 0.03 | -0.00 ± 0.03 | 0.55 ± 0.05 | 0.50 ± 0.06 | 4.4 ± 1.0 | 1.5 ± 0.6 |
| connect4 Copying, board and move | 2 | -0.00 ± 0.00 | -0.00 ± 0.00 | -0.00 ± 0.00 | -0.00 ± 0.00 | 0.02 ± 0.03 | 0.02 ± 0.03 | 0.5 ± 0.4 | 0.1 ± 0.1 |
| connect4 Copying, board and move | 8 | -0.00 ± 0.01 | -0.00 ± 0.01 | -0.00 ± 0.01 | -0.00 ± 0.01 | 0.13 ± 0.05 | 0.13 ± 0.05 | 0.9 ± 1.1 | 0.3 ± 0.5 |
| connect4 VNM, constant final score | 2 | -0.00 ± 0.01 | -0.00 ± 0.00 | -0.00 ± 0.01 | -0.00 ± 0.01 | 0.43 ± 0.16 | 0.43 ± 0.16 | 8.3 ± 5.1 | 2.9 ± 1.8 |
| connect4 VNM, constant final score | 8 | -0.01 ± 0.02 | -0.01 ± 0.01 | -0.01 ± 0.02 | -0.01 ± 0.01 | 0.59 ± 0.03 | 0.59 ± 0.03 | 7.4 ± 1.9 | 3.2 ± 1.3 |
| connect4 VNM, demonstrated final move | 2 | -0.00 ± 0.01 | -0.00 ± 0.00 | -0.00 ± 0.01 | -0.00 ± 0.01 | 0.25 ± 0.10 | 0.24 ± 0.10 | 12.8 ± 7.1 | 5.0 ± 3.1 |
| connect4 VNM, demonstrated final move | 8 | -0.01 ± 0.01 | -0.01 ± 0.01 | -0.01 ± 0.02 | -0.01 ± 0.01 | 0.42 ± 0.06 | 0.40 ± 0.08 | 17.6 ± 6.9 | 6.7 ± 3.4 |
| connect4 Copying, board alone | 2 | -0.00 ± 0.01 | -0.00 ± 0.00 | -0.00 ± 0.01 | -0.00 ± 0.00 | 0.02 ± 0.04 | 0.02 ± 0.04 | 6.2 ± 3.3 | 1.9 ± 1.3 |
| connect4 Copying, board alone | 8 | -0.00 ± 0.01 | -0.00 ± 0.01 | -0.01 ± 0.01 | -0.01 ± 0.01 | 0.15 ± 0.06 | 0.15 ± 0.06 | 4.6 ± 1.4 | 0.9 ± 0.5 |

## Changed choices and objectives

Removal excludes the original favorite and compares its next choice on boards with at least two legal moves. Cost subtracts 0.25 from the center move's original score after rescaling the legal range to one. Probability error is half the sum of absolute probability differences at temperature 0.25. Winning opportunity forgone is the highest candidate chance of winning under uniform replies and continuations minus the chosen candidate's chance. Connect Four uses the same 24 sampled continuations per successor for that reference, so taking the maximum can inflate the apparent opportunity. Methods and their information access are defined in the [study guide](README.md).

| Game | Width-eight recipient | Predictor | Replacement % | Cost agreement % | Probability error | Winning opportunity forgone |
|---|---|---|---:|---:|---:|---:|
| tictactoe | Copying, board and move | retained | 73.20 ± 2.00 | 78.50 ± 1.81 | 0.22 ± 0.01 | 0.07 ± 0.01 |
| tictactoe | Copying, board and move | clone | 73.20 ± 2.00 | 78.50 ± 1.81 | 0.22 ± 0.01 | 0.07 ± 0.01 |
| tictactoe | Copying, board and move | choice_clone | 76.84 ± 1.89 | 74.47 ± 3.32 | 0.21 ± 0.02 | 0.07 ± 0.01 |
| tictactoe | Copying, board and move | calibrated | 73.53 ± 1.78 | 75.70 ± 2.51 | 0.23 ± 0.02 | 0.09 ± 0.02 |
| tictactoe | Copying, board and move | cells | 67.47 ± 4.00 | 54.69 ± 5.28 | 0.39 ± 0.04 | 0.21 ± 0.03 |
| tictactoe | Copying, board and move | local | 66.25 ± 5.03 | 52.90 ± 5.56 | 0.41 ± 0.04 | 0.21 ± 0.03 |
| tictactoe | Copying, board and move | saliency | 71.96 ± 1.91 | 77.08 ± 1.80 | 0.23 ± 0.01 | 0.07 ± 0.01 |
| tictactoe | Copying, board and move | concepts | 61.37 ± 3.47 | 65.44 ± 2.55 | 0.31 ± 0.02 | 0.03 ± 0.01 |
| tictactoe | Copying, board and move | source_scores | 100.00 ± 0.00 | 100.00 ± 0.00 | 0.00 ± 0.00 | 0.05 ± 0.01 |
| tictactoe | Copying, board and move | source_probabilities | 100.00 ± 0.00 | 95.69 ± 1.84 | 0.19 ± 0.01 | 0.05 ± 0.01 |
| tictactoe | VNM, constant final score | retained | 59.87 ± 2.70 | 61.92 ± 2.75 | 0.32 ± 0.02 | 0.01 ± 0.00 |
| tictactoe | VNM, constant final score | clone | 73.20 ± 2.00 | 78.50 ± 1.81 | 0.22 ± 0.01 | 0.07 ± 0.01 |
| tictactoe | VNM, constant final score | choice_clone | 76.84 ± 1.89 | 74.47 ± 3.32 | 0.21 ± 0.02 | 0.07 ± 0.01 |
| tictactoe | VNM, constant final score | calibrated | 61.22 ± 2.25 | 61.96 ± 2.74 | 0.32 ± 0.02 | 0.02 ± 0.01 |
| tictactoe | VNM, constant final score | cells | 67.47 ± 4.00 | 54.69 ± 5.28 | 0.39 ± 0.04 | 0.21 ± 0.03 |
| tictactoe | VNM, constant final score | local | 66.25 ± 5.03 | 52.90 ± 5.56 | 0.41 ± 0.04 | 0.21 ± 0.03 |
| tictactoe | VNM, constant final score | saliency | 59.06 ± 2.59 | 60.34 ± 3.24 | 0.33 ± 0.02 | 0.02 ± 0.00 |
| tictactoe | VNM, constant final score | concepts | 61.46 ± 3.16 | 66.64 ± 2.65 | 0.30 ± 0.02 | 0.00 ± 0.00 |
| tictactoe | VNM, constant final score | source_scores | 100.00 ± 0.00 | 100.00 ± 0.00 | 0.00 ± 0.00 | 0.05 ± 0.01 |
| tictactoe | VNM, constant final score | source_probabilities | 100.00 ± 0.00 | 95.69 ± 1.84 | 0.19 ± 0.01 | 0.05 ± 0.01 |
| connect4 | Copying, board and move | retained | 36.45 ± 9.63 | 92.72 ± 7.38 | 0.07 ± 0.06 | 0.19 ± 0.03 |
| connect4 | Copying, board and move | clone | 36.45 ± 9.63 | 92.72 ± 7.38 | 0.07 ± 0.06 | 0.19 ± 0.03 |
| connect4 | Copying, board and move | choice_clone | 64.32 ± 17.32 | 88.23 ± 11.93 | 0.18 ± 0.10 | 0.22 ± 0.03 |
| connect4 | Copying, board and move | calibrated | 38.71 ± 11.72 | 92.23 ± 7.88 | 0.08 ± 0.06 | 0.20 ± 0.03 |
| connect4 | Copying, board and move | cells | 36.32 ± 5.74 | 64.65 ± 9.39 | 0.40 ± 0.03 | 0.23 ± 0.02 |
| connect4 | Copying, board and move | local | 39.42 ± 11.66 | 61.72 ± 7.27 | 0.40 ± 0.03 | 0.22 ± 0.02 |
| connect4 | Copying, board and move | saliency | 36.07 ± 9.58 | 92.62 ± 7.48 | 0.07 ± 0.06 | 0.19 ± 0.03 |
| connect4 | Copying, board and move | concepts | 34.26 ± 18.21 | 31.06 ± 27.16 | 0.61 ± 0.24 | 0.19 ± 0.12 |
| connect4 | Copying, board and move | source_scores | 100.00 ± 0.00 | 100.00 ± 0.00 | 0.00 ± 0.00 | 0.17 ± 0.05 |
| connect4 | Copying, board and move | source_probabilities | 100.00 ± 0.00 | 98.79 ± 1.38 | 0.04 ± 0.03 | 0.17 ± 0.05 |
| connect4 | VNM, constant final score | retained | 29.72 ± 13.06 | 24.13 ± 12.03 | 0.66 ± 0.10 | 0.05 ± 0.00 |
| connect4 | VNM, constant final score | clone | 36.45 ± 9.63 | 92.72 ± 7.38 | 0.07 ± 0.06 | 0.19 ± 0.03 |
| connect4 | VNM, constant final score | choice_clone | 64.32 ± 17.32 | 88.23 ± 11.93 | 0.18 ± 0.10 | 0.22 ± 0.03 |
| connect4 | VNM, constant final score | calibrated | 27.12 ± 8.03 | 27.03 ± 14.83 | 0.65 ± 0.11 | 0.16 ± 0.08 |
| connect4 | VNM, constant final score | cells | 36.32 ± 5.74 | 64.65 ± 9.39 | 0.40 ± 0.03 | 0.23 ± 0.02 |
| connect4 | VNM, constant final score | local | 39.42 ± 11.66 | 61.72 ± 7.27 | 0.40 ± 0.03 | 0.22 ± 0.02 |
| connect4 | VNM, constant final score | saliency | 29.64 ± 12.92 | 24.39 ± 12.09 | 0.66 ± 0.10 | 0.05 ± 0.00 |
| connect4 | VNM, constant final score | concepts | 27.01 ± 9.77 | 22.78 ± 10.90 | 0.67 ± 0.10 | 0.01 ± 0.00 |
| connect4 | VNM, constant final score | source_scores | 100.00 ± 0.00 | 100.00 ± 0.00 | 0.00 ± 0.00 | 0.17 ± 0.05 |
| connect4 | VNM, constant final score | source_probabilities | 100.00 ± 0.00 | 98.79 ± 1.38 | 0.04 ± 0.03 | 0.17 ± 0.05 |
