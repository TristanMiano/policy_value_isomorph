# Whole-layer comparisons

A policy picks the highest-scoring legal move. A Q reconstruction predicts a score for each action from the current board. A V reconstruction gives a single score to each board reached by a candidate. Move frequency means the number of recorded visits taking an action divided by all visits to its parent board. Von Neumann–Morgenstern (VNM) final-move value predicts the expected signed, discounted demonstrated frequency of the last move under uniformly random continuations in both seats. Definitions, training settings, tie handling and source information are in the [study guide](README.md).

Each cell gives the mean ± sample standard deviation across ten independently trained original players per game. Each original has two board partitions and two reconstruction starts per partition. Each geometry panel contains 256 distinct held decision boards, equally weighted. Geometry compares the centered tables of how similarly each pair of boards activates a layer. It ranges from zero to one. The same-objective gap subtracts cross-objective similarity with independent starts from the average of the policy–policy and value–value similarities. Small gaps can accompany low absolute similarity when same-objective repeats also differ.

## Tic-tac-toe, 4 hidden layers

### Similarity to the actual frozen policy

| Model | Layer 1 | Layer 2 | Layer 3 | Layer 4 |
| --- | ---: | ---: | ---: | ---: |
| Policy copy | 0.899 ± 0.008 | 0.787 ± 0.023 | 0.675 ± 0.065 | 0.683 ± 0.083 |
| Move frequency, Q | 0.888 ± 0.012 | 0.744 ± 0.032 | 0.486 ± 0.050 | 0.387 ± 0.067 |
| Move frequency, V | 0.837 ± 0.010 | 0.554 ± 0.036 | 0.181 ± 0.035 | 0.028 ± 0.004 |
| VNM final move, Q | 0.856 ± 0.013 | 0.538 ± 0.042 | 0.192 ± 0.050 | 0.096 ± 0.026 |
| VNM final move, V | 0.832 ± 0.015 | 0.403 ± 0.033 | 0.089 ± 0.027 | 0.026 ± 0.016 |
| Sum-constrained frequency, Q | 0.893 ± 0.011 | 0.773 ± 0.031 | 0.547 ± 0.061 | 0.427 ± 0.068 |
| Probability-normalized frequency, Q | 0.894 ± 0.009 | 0.770 ± 0.029 | 0.637 ± 0.056 | 0.637 ± 0.077 |

### Same-objective gap

| Model | Layer 1 | Layer 2 | Layer 3 | Layer 4 |
| --- | ---: | ---: | ---: | ---: |
| Move frequency, Q | 0.010 ± 0.002 | 0.048 ± 0.021 | 0.171 ± 0.067 | 0.254 ± 0.077 |
| Move frequency, V | 0.056 ± 0.009 | 0.172 ± 0.021 | 0.414 ± 0.082 | 0.584 ± 0.061 |
| VNM final move, Q | 0.059 ± 0.008 | 0.312 ± 0.036 | 0.582 ± 0.064 | 0.679 ± 0.065 |
| VNM final move, V | 0.072 ± 0.010 | 0.447 ± 0.031 | 0.697 ± 0.055 | 0.753 ± 0.048 |
| Sum-constrained frequency, Q | 0.003 ± 0.002 | 0.023 ± 0.021 | 0.134 ± 0.068 | 0.203 ± 0.075 |
| Probability-normalized frequency, Q | 0.001 ± 0.001 | 0.005 ± 0.005 | 0.019 ± 0.012 | 0.022 ± 0.011 |

### Correlation of Euclidean board distances, independent policy copy and value

| Model | Layer 1 | Layer 2 | Layer 3 | Layer 4 |
| --- | ---: | ---: | ---: | ---: |
| Move frequency, Q | 0.821 ± 0.015 | 0.633 ± 0.044 | 0.418 ± 0.070 | 0.294 ± 0.073 |
| Move frequency, V | 0.739 ± 0.021 | 0.389 ± 0.052 | 0.094 ± 0.036 | -0.005 ± 0.019 |
| VNM final move, Q | 0.766 ± 0.014 | 0.398 ± 0.050 | 0.116 ± 0.049 | 0.053 ± 0.043 |
| VNM final move, V | 0.742 ± 0.016 | 0.313 ± 0.038 | 0.049 ± 0.031 | -0.002 ± 0.017 |

### What can be read from each layer?

For every previously withheld symmetry group, train a linear reader on other withheld groups and evaluate on this one. The three numbers in each cell are next-move accuracy, percentage of variation explained in the mover's uniformly continued winning chance, and percentage explained in the best available demonstrated-final-move expected score. Negative explained variation is more squared error than the fitting mean. Draws are included in calculating the probabilities. Tic-tac-toe labels are exact. Connect Four uses fresh 96-path estimates. The independently fitted readers do not alter the deployed player.

| Model | Layer 1 | Layer 2 | Layer 3 | Layer 4 |
| --- | ---: | ---: | ---: | ---: |
| Frozen original | 69.7 ± 3.3 / 37.8 ± 6.8 / 34.4 ± 7.9 | 73.6 ± 2.0 / 30.8 ± 5.9 / 32.2 ± 7.0 | 78.0 ± 2.1 / 23.0 ± 6.8 / 24.3 ± 8.1 | 82.8 ± 1.5 / 12.4 ± 4.8 / 7.7 ± 6.5 |
| Policy copy | 68.8 ± 3.2 / 37.0 ± 6.7 / 34.4 ± 7.6 | 70.6 ± 2.4 / 27.9 ± 6.2 / 29.6 ± 6.6 | 72.6 ± 2.2 / 17.6 ± 5.6 / 18.1 ± 5.1 | 74.6 ± 2.5 / 11.4 ± 4.1 / 6.6 ± 2.7 |
| Move frequency, Q | 68.3 ± 3.4 / 36.6 ± 7.8 / 33.7 ± 7.9 | 70.8 ± 2.9 / 21.9 ± 9.3 / 25.6 ± 8.6 | 74.0 ± 2.5 / 9.1 ± 7.0 / 7.4 ± 8.4 | 76.6 ± 2.4 / 0.9 ± 3.9 / -4.3 ± 5.7 |
| Move frequency, V | 65.8 ± 4.0 / 38.5 ± 7.1 / 35.3 ± 8.1 | 62.2 ± 4.6 / 32.0 ± 6.6 / 32.3 ± 6.9 | 58.8 ± 5.2 / 26.6 ± 5.3 / 25.7 ± 6.5 | 56.1 ± 5.9 / 20.7 ± 4.1 / 15.9 ± 6.7 |
| VNM final move, Q | 66.1 ± 4.1 / 43.3 ± 7.1 / 39.9 ± 7.3 | 66.7 ± 3.7 / 43.2 ± 8.1 / 59.5 ± 5.0 | 66.7 ± 3.4 / 45.0 ± 7.4 / 71.1 ± 2.9 | 67.1 ± 3.5 / 44.5 ± 7.1 / 73.8 ± 2.6 |
| VNM final move, V | 65.2 ± 4.1 / 40.9 ± 6.6 / 37.9 ± 7.3 | 61.7 ± 3.6 / 41.9 ± 6.9 / 54.9 ± 5.4 | 58.0 ± 4.3 / 48.3 ± 6.6 / 69.5 ± 3.0 | 55.0 ± 5.7 / 45.7 ± 7.0 / 74.5 ± 3.5 |

### What happens when the frozen policy supplies a value layer?

Fit a linear translation on up to 768 training boards and run the recipient's remaining layers with translated held activities. Values are percentages of choices changed. For Q, all legal outputs on a held board change together. For V, replace one candidate's score, holding competing moves fixed, and retain candidates whose successor is also held. The twin uses an independent fit of the recipient objective as the supplier.

| Receiving model and supplier | Layer 1 | Layer 2 | Layer 3 | Layer 4 |
| --- | ---: | ---: | ---: | ---: |
| Move frequency, Q · original → fitted | 10.1 ± 1.2 | 15.6 ± 1.6 | 18.6 ± 1.9 | 19.4 ± 1.8 |
| Move frequency, Q · twin → fitted | 10.3 ± 1.7 | 14.2 ± 2.3 | 15.2 ± 2.5 | 14.8 ± 2.3 |
| Move frequency, Q · fitted → original | 11.5 ± 2.6 | 18.5 ± 2.3 | 21.2 ± 3.1 | 22.5 ± 3.4 |
| Move frequency, V · original → fitted | 12.2 ± 1.7 | 19.7 ± 3.2 | 21.3 ± 3.3 | 24.8 ± 3.4 |
| Move frequency, V · twin → fitted | 11.3 ± 3.0 | 12.9 ± 2.4 | 11.7 ± 2.3 | 12.6 ± 2.7 |
| Move frequency, V · fitted → original | 14.9 ± 1.8 | 30.9 ± 3.6 | 37.3 ± 4.1 | 40.7 ± 5.5 |
| VNM final move, Q · original → fitted | 13.5 ± 1.2 | 21.0 ± 1.8 | 26.4 ± 1.6 | 32.5 ± 2.4 |
| VNM final move, Q · twin → fitted | 12.3 ± 1.6 | 17.4 ± 1.5 | 19.7 ± 1.7 | 20.5 ± 1.7 |
| VNM final move, Q · fitted → original | 13.3 ± 2.0 | 24.9 ± 2.5 | 29.7 ± 3.4 | 32.5 ± 3.5 |
| VNM final move, V · original → fitted | 12.4 ± 1.3 | 22.6 ± 1.5 | 24.1 ± 2.2 | 26.8 ± 4.0 |
| VNM final move, V · twin → fitted | 11.9 ± 1.7 | 15.2 ± 2.1 | 12.3 ± 2.0 | 11.4 ± 1.4 |
| VNM final move, V · fitted → original | 14.5 ± 2.4 | 29.7 ± 2.9 | 36.4 ± 4.3 | 40.3 ± 5.4 |

### Fitting and play

Each reconstruction plays the legal action with the highest predicted score, with lowest-index ties. Agreement is on all held evaluation decision boards. External win/draw/loss gives both seats and four opponent groups equal weight. Self-draw measures draws playing an exact copy. Loss is negative log probability for the policy, and mean squared error for value predictions, with equal root weight and legal moves averaged within root.

| Model | Fitting loss | Agreement % | Win % | Draw % | Loss % | Self-draw % |
|---|---:|---:|---:|---:|---:|---:|
| Frozen original | see source record | 100.0 ± 0.0 | 43.4 ± 6.2 | 56.6 ± 6.2 | 0.0 ± 0.0 | 100.0 ± 0.0 |
| Policy copy | 0.1929 ± 0.0337 | 81.4 ± 1.9 | 40.6 ± 3.3 | 39.0 ± 6.5 | 20.4 ± 7.6 | 25.0 ± 35.4 |
| Move frequency, Q | 0.0589 ± 0.0056 | 80.0 ± 2.1 | 40.6 ± 3.3 | 35.4 ± 10.3 | 23.9 ± 11.8 | 42.5 ± 35.5 |
| Move frequency, V | 0.1090 ± 0.0029 | 69.6 ± 3.1 | 39.4 ± 3.3 | 28.6 ± 11.9 | 32.0 ± 13.2 | 22.5 ± 24.9 |
| VNM final move, Q | 0.0461 ± 0.0031 | 60.8 ± 2.9 | 41.6 ± 2.5 | 28.8 ± 2.2 | 29.6 ± 1.7 | 2.5 ± 7.9 |
| VNM final move, V | 0.0360 ± 0.0020 | 57.9 ± 2.9 | 41.6 ± 2.6 | 29.5 ± 2.7 | 28.9 ± 1.5 | 5.0 ± 10.5 |
| Sum-constrained frequency, Q | 0.0424 ± 0.0043 | 81.0 ± 2.0 | 40.8 ± 3.0 | 37.0 ± 10.9 | 22.1 ± 12.0 | 47.5 ± 34.3 |
| Probability-normalized frequency, Q | 0.0309 ± 0.0038 | 80.8 ± 2.1 | 40.3 ± 3.5 | 36.2 ± 9.7 | 23.5 ± 10.8 | 32.5 ± 33.4 |

### Identical-board and board-feature controls

Each row reports the paired same-objective gap. The identical-board control trains every method on the same batch of continuing boards, averaging the two scalar targets over available training arrivals. The other controls subtract each layer's linear prediction from the named public board features before comparing the remaining activities.

| Model and control | Layer 1 | Layer 2 | Layer 3 | Layer 4 |
|---|---:|---:|---:|---:|
| Move frequency, Q · identical fitting boards | 0.012 ± 0.002 | 0.045 ± 0.021 | 0.168 ± 0.067 | 0.244 ± 0.067 |
| Move frequency, Q · remove turn and move count | 0.009 ± 0.001 | 0.042 ± 0.020 | 0.134 ± 0.061 | 0.201 ± 0.069 |
| Move frequency, Q · remove linear cells and turn | 0.029 ± 0.007 | 0.115 ± 0.039 | 0.205 ± 0.070 | 0.267 ± 0.086 |
| Move frequency, V · identical fitting boards | 0.045 ± 0.007 | 0.133 ± 0.027 | 0.339 ± 0.078 | 0.551 ± 0.076 |
| Move frequency, V · remove turn and move count | 0.027 ± 0.005 | 0.130 ± 0.024 | 0.374 ± 0.081 | 0.550 ± 0.066 |
| Move frequency, V · remove linear cells and turn | 0.083 ± 0.017 | 0.268 ± 0.040 | 0.508 ± 0.076 | 0.608 ± 0.062 |
| VNM final move, Q · identical fitting boards | 0.060 ± 0.009 | 0.299 ± 0.051 | 0.569 ± 0.087 | 0.670 ± 0.069 |
| VNM final move, Q · remove turn and move count | 0.026 ± 0.003 | 0.143 ± 0.022 | 0.420 ± 0.085 | 0.523 ± 0.089 |
| VNM final move, Q · remove linear cells and turn | 0.074 ± 0.010 | 0.215 ± 0.022 | 0.316 ± 0.035 | 0.427 ± 0.056 |
| VNM final move, V · identical fitting boards | 0.086 ± 0.012 | 0.486 ± 0.040 | 0.695 ± 0.057 | 0.754 ± 0.062 |
| VNM final move, V · remove turn and move count | 0.027 ± 0.003 | 0.123 ± 0.021 | 0.416 ± 0.053 | 0.628 ± 0.051 |
| VNM final move, V · remove linear cells and turn | 0.085 ± 0.012 | 0.295 ± 0.032 | 0.511 ± 0.039 | 0.658 ± 0.044 |

## Connect Four, 4 hidden layers

### Similarity to the actual frozen policy

| Model | Layer 1 | Layer 2 | Layer 3 | Layer 4 |
| --- | ---: | ---: | ---: | ---: |
| Policy copy | 0.697 ± 0.038 | 0.518 ± 0.071 | 0.389 ± 0.191 | 0.384 ± 0.201 |
| Move frequency, Q | 0.603 ± 0.086 | 0.344 ± 0.114 | 0.228 ± 0.049 | 0.191 ± 0.056 |
| Move frequency, V | 0.586 ± 0.050 | 0.240 ± 0.126 | 0.056 ± 0.015 | 0.012 ± 0.003 |
| VNM final move, Q | 0.601 ± 0.067 | 0.271 ± 0.184 | 0.113 ± 0.035 | 0.082 ± 0.025 |
| VNM final move, V | 0.596 ± 0.056 | 0.236 ± 0.161 | 0.075 ± 0.035 | 0.044 ± 0.030 |
| Sum-constrained frequency, Q | 0.625 ± 0.073 | 0.370 ± 0.103 | 0.236 ± 0.034 | 0.198 ± 0.031 |
| Probability-normalized frequency, Q | 0.681 ± 0.045 | 0.475 ± 0.066 | 0.340 ± 0.190 | 0.333 ± 0.208 |

### Same-objective gap

| Model | Layer 1 | Layer 2 | Layer 3 | Layer 4 |
| --- | ---: | ---: | ---: | ---: |
| Move frequency, Q | 0.102 ± 0.084 | 0.289 ± 0.229 | 0.406 ± 0.219 | 0.481 ± 0.238 |
| Move frequency, V | 0.178 ± 0.095 | 0.399 ± 0.233 | 0.517 ± 0.178 | 0.560 ± 0.171 |
| VNM final move, Q | 0.182 ± 0.091 | 0.447 ± 0.245 | 0.504 ± 0.167 | 0.470 ± 0.153 |
| VNM final move, V | 0.184 ± 0.097 | 0.467 ± 0.244 | 0.526 ± 0.158 | 0.452 ± 0.148 |
| Sum-constrained frequency, Q | 0.076 ± 0.069 | 0.231 ± 0.205 | 0.342 ± 0.216 | 0.436 ± 0.223 |
| Probability-normalized frequency, Q | 0.012 ± 0.011 | 0.038 ± 0.040 | 0.049 ± 0.038 | 0.049 ± 0.036 |

### Correlation of Euclidean board distances, independent policy copy and value

| Model | Layer 1 | Layer 2 | Layer 3 | Layer 4 |
| --- | ---: | ---: | ---: | ---: |
| Move frequency, Q | 0.721 ± 0.090 | 0.494 ± 0.152 | 0.360 ± 0.095 | 0.292 ± 0.069 |
| Move frequency, V | 0.687 ± 0.081 | 0.336 ± 0.122 | 0.121 ± 0.026 | 0.029 ± 0.022 |
| VNM final move, Q | 0.691 ± 0.079 | 0.373 ± 0.156 | 0.242 ± 0.072 | 0.188 ± 0.056 |
| VNM final move, V | 0.679 ± 0.075 | 0.319 ± 0.130 | 0.171 ± 0.043 | 0.142 ± 0.031 |

### What can be read from each layer?

For every previously withheld symmetry group, train a linear reader on other withheld groups and evaluate on this one. The three numbers in each cell are next-move accuracy, percentage of variation explained in the mover's uniformly continued winning chance, and percentage explained in the best available demonstrated-final-move expected score. Negative explained variation is more squared error than the fitting mean. Draws are included in calculating the probabilities. Tic-tac-toe labels are exact. Connect Four uses fresh 96-path estimates. The independently fitted readers do not alter the deployed player.

| Model | Layer 1 | Layer 2 | Layer 3 | Layer 4 |
| --- | ---: | ---: | ---: | ---: |
| Frozen original | 87.1 ± 12.4 / -20.0 ± 8.9 / -8.6 ± 14.1 | 88.7 ± 10.8 / -12.8 ± 9.9 / -4.2 ± 16.7 | 89.9 ± 9.5 / -3.7 ± 6.0 / 7.1 ± 9.4 | 92.2 ± 7.4 / -0.9 ± 5.2 / 10.8 ± 10.3 |
| Policy copy | 86.5 ± 13.0 / -20.9 ± 8.6 / -12.4 ± 10.3 | 86.9 ± 12.9 / -10.2 ± 7.9 / -6.4 ± 12.3 | 87.4 ± 12.6 / -2.6 ± 4.9 / 3.4 ± 10.4 | 87.4 ± 12.5 / -2.0 ± 4.1 / 3.7 ± 10.2 |
| Move frequency, Q | 85.8 ± 13.5 / -29.9 ± 7.9 / -17.7 ± 14.7 | 85.6 ± 13.4 / -31.1 ± 7.3 / -41.2 ± 41.6 | 86.1 ± 13.1 / -24.4 ± 5.9 / -47.9 ± 53.4 | 86.5 ± 12.8 / -13.2 ± 5.7 / -24.9 ± 33.1 |
| Move frequency, V | 85.8 ± 13.7 / -21.9 ± 9.3 / -13.1 ± 9.1 | 84.7 ± 14.3 / -26.7 ± 9.5 / -38.0 ± 22.4 | 85.9 ± 13.4 / -16.5 ± 10.1 / -50.4 ± 31.3 | 87.3 ± 12.5 / -4.4 ± 5.3 / -13.0 ± 15.7 |
| VNM final move, Q | 85.8 ± 13.6 / -12.1 ± 6.2 / -9.8 ± 10.1 | 85.0 ± 13.8 / -16.6 ± 8.6 / -46.6 ± 46.1 | 85.3 ± 13.2 / -17.0 ± 8.8 / -55.3 ± 28.2 | 85.6 ± 12.7 / -6.8 ± 7.7 / -60.4 ± 31.9 |
| VNM final move, V | 85.6 ± 13.8 / -10.3 ± 7.0 / -9.3 ± 10.2 | 85.2 ± 13.6 / -21.0 ± 10.5 / -80.5 ± 49.5 | 85.7 ± 13.0 / -17.9 ± 6.5 / -105.2 ± 40.1 | 86.5 ± 12.5 / 0.8 ± 6.9 / -68.0 ± 37.6 |

### What happens when the frozen policy supplies a value layer?

Fit a linear translation on up to 768 training boards and run the recipient's remaining layers with translated held activities. Values are percentages of choices changed. For Q, all legal outputs on a held board change together. For V, replace one candidate's score, holding competing moves fixed, and retain candidates whose successor is also held. The twin uses an independent fit of the recipient objective as the supplier.

| Receiving model and supplier | Layer 1 | Layer 2 | Layer 3 | Layer 4 |
| --- | ---: | ---: | ---: | ---: |
| Move frequency, Q · original → fitted | 14.2 ± 7.7 | 22.2 ± 9.1 | 22.9 ± 7.9 | 20.6 ± 8.3 |
| Move frequency, Q · twin → fitted | 8.5 ± 7.9 | 8.8 ± 8.0 | 8.9 ± 7.9 | 9.3 ± 8.1 |
| Move frequency, Q · fitted → original | 15.8 ± 16.8 | 12.1 ± 12.8 | 12.1 ± 12.9 | 12.3 ± 13.1 |
| Move frequency, V · original → fitted | 30.2 ± 3.8 | 41.7 ± 5.0 | 55.9 ± 3.5 | 57.5 ± 2.0 |
| Move frequency, V · twin → fitted | 20.6 ± 1.2 | 20.1 ± 1.7 | 29.1 ± 3.4 | 35.9 ± 4.4 |
| Move frequency, V · fitted → original | 17.2 ± 18.6 | 13.0 ± 13.9 | 12.2 ± 13.0 | 11.7 ± 12.4 |
| VNM final move, Q · original → fitted | 46.6 ± 5.9 | 53.5 ± 7.4 | 59.7 ± 8.5 | 64.3 ± 8.7 |
| VNM final move, Q · twin → fitted | 43.4 ± 7.8 | 49.9 ± 8.4 | 52.2 ± 9.6 | 55.5 ± 10.1 |
| VNM final move, Q · fitted → original | 16.4 ± 17.8 | 12.7 ± 13.5 | 12.1 ± 12.9 | 11.7 ± 12.5 |
| VNM final move, V · original → fitted | 28.7 ± 2.9 | 32.8 ± 4.7 | 32.7 ± 3.0 | 35.1 ± 3.3 |
| VNM final move, V · twin → fitted | 25.6 ± 1.5 | 29.8 ± 2.7 | 28.3 ± 2.1 | 30.2 ± 1.6 |
| VNM final move, V · fitted → original | 17.5 ± 18.8 | 12.6 ± 13.5 | 12.2 ± 12.9 | 11.7 ± 12.4 |

### Fitting and play

Each reconstruction plays the legal action with the highest predicted score, with lowest-index ties. Agreement is on all held evaluation decision boards. External win/draw/loss gives both seats and four opponent groups equal weight. Self-draw measures draws playing an exact copy. Loss is negative log probability for the policy, and mean squared error for value predictions, with equal root weight and legal moves averaged within root.

| Model | Fitting loss | Agreement % | Win % | Draw % | Loss % | Self-draw % |
|---|---:|---:|---:|---:|---:|---:|
| Frozen original | see source record | 100.0 ± 0.0 | 51.1 ± 4.3 | 0.0 ± 0.0 | 48.9 ± 4.3 | 3.8 ± 4.0 |
| Policy copy | 0.1628 ± 0.1449 | 86.3 ± 14.5 | 49.7 ± 2.0 | 0.0 ± 0.0 | 50.3 ± 2.0 | 4.0 ± 4.2 |
| Move frequency, Q | 0.0259 ± 0.0133 | 86.2 ± 13.5 | 50.6 ± 1.8 | 0.0 ± 0.1 | 49.4 ± 1.9 | 7.7 ± 11.0 |
| Move frequency, V | 0.0803 ± 0.0089 | 45.0 ± 4.2 | 44.7 ± 6.1 | 0.2 ± 0.4 | 55.1 ± 6.1 | 4.8 ± 6.2 |
| VNM final move, Q | 0.0120 ± 0.0039 | 32.2 ± 11.4 | 46.9 ± 3.6 | 0.1 ± 0.2 | 53.0 ± 3.6 | 0.0 ± 0.0 |
| VNM final move, V | 0.0117 ± 0.0018 | 12.6 ± 6.9 | 50.6 ± 5.9 | 0.1 ± 0.2 | 49.3 ± 5.9 | 0.1 ± 0.2 |
| Sum-constrained frequency, Q | 0.0211 ± 0.0120 | 85.9 ± 14.4 | 50.1 ± 1.9 | 0.0 ± 0.0 | 49.9 ± 1.9 | 7.1 ± 11.4 |
| Probability-normalized frequency, Q | 0.0209 ± 0.0163 | 86.2 ± 14.6 | 49.7 ± 1.5 | 0.0 ± 0.0 | 50.3 ± 1.5 | 5.5 ± 7.3 |

### Identical-board and board-feature controls

Each row reports the paired same-objective gap. The identical-board control trains every method on the same batch of continuing boards, averaging the two scalar targets over available training arrivals. The other controls subtract each layer's linear prediction from the named public board features before comparing the remaining activities.

| Model and control | Layer 1 | Layer 2 | Layer 3 | Layer 4 |
|---|---:|---:|---:|---:|
| Move frequency, Q · identical fitting boards | 0.094 ± 0.073 | 0.277 ± 0.220 | 0.393 ± 0.204 | 0.449 ± 0.210 |
| Move frequency, Q · remove turn and move count | 0.099 ± 0.084 | 0.332 ± 0.294 | 0.466 ± 0.314 | 0.532 ± 0.328 |
| Move frequency, Q · remove linear cells and turn | 0.108 ± 0.090 | 0.316 ± 0.176 | 0.448 ± 0.185 | 0.493 ± 0.190 |
| Move frequency, V · identical fitting boards | 0.191 ± 0.049 | 0.427 ± 0.141 | 0.600 ± 0.098 | 0.642 ± 0.091 |
| Move frequency, V · remove turn and move count | 0.168 ± 0.083 | 0.410 ± 0.215 | 0.546 ± 0.175 | 0.590 ± 0.153 |
| Move frequency, V · remove linear cells and turn | 0.110 ± 0.054 | 0.314 ± 0.150 | 0.496 ± 0.144 | 0.535 ± 0.150 |
| VNM final move, Q · identical fitting boards | 0.160 ± 0.083 | 0.449 ± 0.238 | 0.502 ± 0.177 | 0.452 ± 0.144 |
| VNM final move, Q · remove turn and move count | 0.117 ± 0.064 | 0.333 ± 0.176 | 0.423 ± 0.143 | 0.489 ± 0.169 |
| VNM final move, Q · remove linear cells and turn | 0.102 ± 0.053 | 0.310 ± 0.157 | 0.408 ± 0.133 | 0.477 ± 0.153 |
| VNM final move, V · identical fitting boards | 0.157 ± 0.078 | 0.447 ± 0.238 | 0.525 ± 0.132 | 0.448 ± 0.116 |
| VNM final move, V · remove turn and move count | 0.126 ± 0.069 | 0.326 ± 0.171 | 0.396 ± 0.118 | 0.438 ± 0.121 |
| VNM final move, V · remove linear cells and turn | 0.100 ± 0.051 | 0.321 ± 0.137 | 0.376 ± 0.111 | 0.443 ± 0.165 |

## Tic-tac-toe, 2 hidden layers

### Similarity to the actual frozen policy

| Model | Layer 1 | Layer 2 |
| --- | ---: | ---: |
| Policy copy | 0.951 ± 0.004 | 0.873 ± 0.013 |
| Move frequency, Q | 0.939 ± 0.006 | 0.786 ± 0.034 |
| Move frequency, V | 0.897 ± 0.009 | 0.613 ± 0.026 |
| VNM final move, Q | 0.890 ± 0.013 | 0.542 ± 0.045 |
| VNM final move, V | 0.866 ± 0.010 | 0.426 ± 0.024 |
| Sum-constrained frequency, Q | 0.939 ± 0.005 | 0.797 ± 0.029 |
| Probability-normalized frequency, Q | 0.950 ± 0.004 | 0.857 ± 0.015 |

### Same-objective gap

| Model | Layer 1 | Layer 2 |
| --- | ---: | ---: |
| Move frequency, Q | 0.011 ± 0.002 | 0.072 ± 0.028 |
| Move frequency, V | 0.062 ± 0.009 | 0.222 ± 0.022 |
| VNM final move, Q | 0.084 ± 0.012 | 0.366 ± 0.028 |
| VNM final move, V | 0.107 ± 0.014 | 0.490 ± 0.025 |
| Sum-constrained frequency, Q | 0.009 ± 0.003 | 0.063 ± 0.022 |
| Probability-normalized frequency, Q | 0.001 ± 0.000 | 0.009 ± 0.003 |

### Correlation of Euclidean board distances, independent policy copy and value

| Model | Layer 1 | Layer 2 |
| --- | ---: | ---: |
| Move frequency, Q | 0.903 ± 0.009 | 0.720 ± 0.030 |
| Move frequency, V | 0.835 ± 0.017 | 0.538 ± 0.025 |
| VNM final move, Q | 0.832 ± 0.014 | 0.435 ± 0.034 |
| VNM final move, V | 0.799 ± 0.018 | 0.378 ± 0.023 |

### What can be read from each layer?

For every previously withheld symmetry group, train a linear reader on other withheld groups and evaluate on this one. The three numbers in each cell are next-move accuracy, percentage of variation explained in the mover's uniformly continued winning chance, and percentage explained in the best available demonstrated-final-move expected score. Negative explained variation is more squared error than the fitting mean. Draws are included in calculating the probabilities. Tic-tac-toe labels are exact. Connect Four uses fresh 96-path estimates. The independently fitted readers do not alter the deployed player.

| Model | Layer 1 | Layer 2 |
| --- | ---: | ---: |
| Frozen original | 71.6 ± 3.0 / 43.3 ± 7.2 / 33.8 ± 8.8 | 76.2 ± 1.7 / 34.4 ± 7.9 / 31.9 ± 8.7 |
| Policy copy | 71.2 ± 3.2 / 42.3 ± 6.6 / 34.1 ± 8.8 | 73.2 ± 2.6 / 31.8 ± 7.5 / 31.0 ± 7.2 |
| Move frequency, Q | 70.1 ± 3.4 / 43.0 ± 6.5 / 35.5 ± 8.4 | 73.2 ± 2.8 / 30.4 ± 8.4 / 33.8 ± 8.8 |
| Move frequency, V | 68.9 ± 3.7 / 45.6 ± 6.4 / 37.2 ± 8.4 | 64.7 ± 3.6 / 48.7 ± 5.0 / 38.8 ± 7.8 |
| VNM final move, Q | 68.9 ± 3.7 / 49.1 ± 6.8 / 44.5 ± 6.8 | 68.4 ± 3.2 / 54.5 ± 6.7 / 70.2 ± 4.4 |
| VNM final move, V | 67.8 ± 3.4 / 47.9 ± 6.7 / 41.3 ± 7.4 | 63.4 ± 3.2 / 58.8 ± 5.2 / 68.9 ± 4.0 |

### What happens when the frozen policy supplies a value layer?

Fit a linear translation on up to 768 training boards and run the recipient's remaining layers with translated held activities. Values are percentages of choices changed. For Q, all legal outputs on a held board change together. For V, replace one candidate's score, holding competing moves fixed, and retain candidates whose successor is also held. The twin uses an independent fit of the recipient objective as the supplier.

| Receiving model and supplier | Layer 1 | Layer 2 |
| --- | ---: | ---: |
| Move frequency, Q · original → fitted | 6.8 ± 1.2 | 15.2 ± 1.6 |
| Move frequency, Q · twin → fitted | 7.1 ± 1.1 | 11.2 ± 1.9 |
| Move frequency, Q · fitted → original | 7.7 ± 1.8 | 17.5 ± 2.8 |
| Move frequency, V · original → fitted | 9.2 ± 1.3 | 19.5 ± 2.1 |
| Move frequency, V · twin → fitted | 8.1 ± 1.6 | 9.0 ± 1.6 |
| Move frequency, V · fitted → original | 9.5 ± 1.4 | 26.3 ± 3.2 |
| VNM final move, Q · original → fitted | 10.4 ± 1.5 | 19.8 ± 0.9 |
| VNM final move, Q · twin → fitted | 9.9 ± 1.1 | 14.7 ± 1.4 |
| VNM final move, Q · fitted → original | 8.8 ± 2.0 | 21.1 ± 3.0 |
| VNM final move, V · original → fitted | 11.4 ± 1.3 | 21.6 ± 2.3 |
| VNM final move, V · twin → fitted | 10.1 ± 1.4 | 9.1 ± 1.8 |
| VNM final move, V · fitted → original | 9.9 ± 2.1 | 25.8 ± 3.1 |

### Fitting and play

Each reconstruction plays the legal action with the highest predicted score, with lowest-index ties. Agreement is on all held evaluation decision boards. External win/draw/loss gives both seats and four opponent groups equal weight. Self-draw measures draws playing an exact copy. Loss is negative log probability for the policy, and mean squared error for value predictions, with equal root weight and legal moves averaged within root.

| Model | Fitting loss | Agreement % | Win % | Draw % | Loss % | Self-draw % |
|---|---:|---:|---:|---:|---:|---:|
| Frozen original | see source record | 100.0 ± 0.0 | 43.4 ± 6.2 | 56.6 ± 6.2 | 0.0 ± 0.0 | 100.0 ± 0.0 |
| Policy copy | 0.1875 ± 0.0319 | 83.7 ± 2.1 | 41.5 ± 3.4 | 36.9 ± 9.5 | 21.6 ± 10.3 | 37.5 ± 37.7 |
| Move frequency, Q | 0.0657 ± 0.0062 | 79.9 ± 2.2 | 41.1 ± 4.2 | 33.7 ± 12.0 | 25.2 ± 13.4 | 45.0 ± 40.5 |
| Move frequency, V | 0.1109 ± 0.0036 | 71.2 ± 2.8 | 40.6 ± 3.5 | 37.3 ± 5.3 | 22.1 ± 8.2 | 17.5 ± 26.5 |
| VNM final move, Q | 0.0429 ± 0.0022 | 62.0 ± 2.9 | 42.5 ± 2.4 | 27.5 ± 3.0 | 30.0 ± 3.0 | 5.0 ± 15.8 |
| VNM final move, V | 0.0408 ± 0.0031 | 58.5 ± 2.7 | 40.5 ± 2.6 | 30.9 ± 2.3 | 28.6 ± 1.0 | 5.0 ± 10.5 |
| Sum-constrained frequency, Q | 0.0491 ± 0.0042 | 79.8 ± 2.0 | 40.6 ± 3.0 | 33.6 ± 9.6 | 25.8 ± 10.8 | 25.0 ± 26.4 |
| Probability-normalized frequency, Q | 0.0275 ± 0.0043 | 83.3 ± 2.3 | 41.4 ± 3.4 | 37.3 ± 9.2 | 21.3 ± 10.5 | 22.5 ± 36.2 |

## Paired differences from comparisons on the same objective

Each interval is an individual 95% confidence interval on the mean gap. Two-sided p-values give the chance, under a zero-mean gap, of a result at least as extreme. Holm adjustment accounts for examining 32 game, objective and layer combinations. The individual player means and the comparisons of adjacent layers are in [contrasts.json](contrasts.json).

| Game | Value objective | Layer | Gap ± spread | 95% interval | Raw p | Adjusted p |
|---|---|---:|---:|---:|---:|---:|
| Tic-tac-toe | Move frequency, Q | 1 | 0.010 ± 0.002 | [0.008, 0.011] | 7.39e-08 | 1.33e-06 |
| Tic-tac-toe | Move frequency, Q | 2 | 0.048 ± 0.021 | [0.033, 0.063] | 5.2e-05 | 0.00026 |
| Tic-tac-toe | Move frequency, Q | 3 | 0.171 ± 0.067 | [0.123, 0.219] | 2.01e-05 | 0.000141 |
| Tic-tac-toe | Move frequency, Q | 4 | 0.254 ± 0.077 | [0.199, 0.309] | 2.55e-06 | 3.31e-05 |
| Tic-tac-toe | Move frequency, V | 1 | 0.056 ± 0.009 | [0.049, 0.062] | 1.16e-08 | 2.45e-07 |
| Tic-tac-toe | Move frequency, V | 2 | 0.172 ± 0.021 | [0.157, 0.187] | 8.28e-10 | 2.07e-08 |
| Tic-tac-toe | Move frequency, V | 3 | 0.414 ± 0.082 | [0.355, 0.473] | 6.6e-08 | 1.25e-06 |
| Tic-tac-toe | Move frequency, V | 4 | 0.584 ± 0.061 | [0.541, 0.628] | 2.22e-10 | 6.22e-09 |
| Tic-tac-toe | VNM final move, Q | 1 | 0.059 ± 0.008 | [0.053, 0.065] | 2.46e-09 | 5.9e-08 |
| Tic-tac-toe | VNM final move, Q | 2 | 0.312 ± 0.036 | [0.286, 0.338] | 5.64e-10 | 1.47e-08 |
| Tic-tac-toe | VNM final move, Q | 3 | 0.582 ± 0.064 | [0.536, 0.628] | 3.45e-10 | 9.33e-09 |
| Tic-tac-toe | VNM final move, Q | 4 | 0.679 ± 0.065 | [0.633, 0.726] | 1.06e-10 | 3.08e-09 |
| Tic-tac-toe | VNM final move, V | 1 | 0.072 ± 0.010 | [0.065, 0.080] | 2.97e-09 | 6.84e-08 |
| Tic-tac-toe | VNM final move, V | 2 | 0.447 ± 0.031 | [0.425, 0.469] | 5.56e-12 | 1.72e-10 |
| Tic-tac-toe | VNM final move, V | 3 | 0.697 ± 0.055 | [0.658, 0.737] | 1.99e-11 | 5.98e-10 |
| Tic-tac-toe | VNM final move, V | 4 | 0.753 ± 0.048 | [0.719, 0.787] | 2.78e-12 | 8.89e-11 |
| Connect Four | Move frequency, Q | 1 | 0.102 ± 0.084 | [0.063, 0.140] | 0.0017 | 0.0017 |
| Connect Four | Move frequency, Q | 2 | 0.289 ± 0.229 | [0.198, 0.379] | 0.000744 | 0.00149 |
| Connect Four | Move frequency, Q | 3 | 0.406 ± 0.219 | [0.327, 0.486] | 2.54e-05 | 0.000152 |
| Connect Four | Move frequency, Q | 4 | 0.481 ± 0.238 | [0.443, 0.518] | 3.05e-07 | 4.57e-06 |
| Connect Four | Move frequency, V | 1 | 0.178 ± 0.095 | [0.134, 0.221] | 0.000238 | 0.000714 |
| Connect Four | Move frequency, V | 2 | 0.399 ± 0.233 | [0.362, 0.437] | 1.85e-07 | 2.96e-06 |
| Connect Four | Move frequency, V | 3 | 0.517 ± 0.178 | [0.491, 0.543] | 9.28e-08 | 1.58e-06 |
| Connect Four | Move frequency, V | 4 | 0.560 ± 0.171 | [0.532, 0.588] | 1.12e-08 | 2.45e-07 |
| Connect Four | VNM final move, Q | 1 | 0.182 ± 0.091 | [0.152, 0.212] | 2.01e-06 | 2.81e-05 |
| Connect Four | VNM final move, Q | 2 | 0.447 ± 0.245 | [0.404, 0.491] | 1.22e-08 | 2.45e-07 |
| Connect Four | VNM final move, Q | 3 | 0.504 ± 0.167 | [0.443, 0.565] | 4.9e-06 | 4.9e-05 |
| Connect Four | VNM final move, Q | 4 | 0.470 ± 0.153 | [0.414, 0.527] | 3.58e-06 | 3.94e-05 |
| Connect Four | VNM final move, V | 1 | 0.184 ± 0.097 | [0.142, 0.226] | 0.000112 | 0.000447 |
| Connect Four | VNM final move, V | 2 | 0.467 ± 0.244 | [0.406, 0.528] | 8.63e-06 | 6.9e-05 |
| Connect Four | VNM final move, V | 3 | 0.526 ± 0.158 | [0.468, 0.585] | 3.1e-06 | 3.72e-05 |
| Connect Four | VNM final move, V | 4 | 0.452 ± 0.148 | [0.405, 0.500] | 5.63e-06 | 5.07e-05 |

## Examples of remaining visit-count disagreement

First measured disagreement for original 220, first split and fit. Moves start at zero. A tic-tac-toe board is row-major. Connect Four is column-major from bottom to top. X and O are shown by their marks. Predicted frequencies are multiplied by the same total visits as the original counts. A raw regression can assign a negative number or fail to sum to that total. For a fitted V example, every legal successor also belongs to the fitting partition.

| Game and model | Board, then next player | Legal moves | Visits | Observed counts | Predicted counts | Original → fitted |
|---|---|---|---:|---|---|---|
| Tic-tac-toe Move frequency, Q (fitted) | .../.../.X. O | [0, 1, 2, 3, 4, 5, 6, 8] | 1 | [0, 1, 0, 0, 0, 0, 0, 0] | 0.06, 0.14, 0.07, 0.31, 0.02, 0.12, -0.01, 0.11 | 1 → 3 |
| Tic-tac-toe Move frequency, Q (withheld) | .../.../... X | [0, 1, 2, 3, 4, 5, 6, 7, 8] | 1 | [0, 0, 0, 1, 0, 0, 0, 0, 0] | 0.09, 0.17, 0.22, 0.14, -0.04, 0.04, 0.03, 0.04, 0.10 | 3 → 2 |
| Tic-tac-toe Move frequency, V (fitted) | .../OXO/..X X | [0, 1, 2, 6, 7] | 1 | [0, 1, 0, 0, 0] | 0.36, 0.37, 0.43, 0.09, 0.23 | 1 → 2 |
| Tic-tac-toe Move frequency, V (withheld) | .../.../... X | [0, 1, 2, 3, 4, 5, 6, 7, 8] | 1 | [0, 0, 0, 1, 0, 0, 0, 0, 0] | 0.09, 0.00, -0.01, 0.00, 0.03, -0.01, 0.09, -0.01, 0.01 | 3 → 0 |
| Connect Four Move frequency, Q (fitted) | X...../XOX.../X...../....../O...../OO..../...... X | [0, 1, 2, 3, 4, 5, 6] | 1 | [0, 0, 0, 0, 1, 0, 0] | 0.08, 0.10, 0.04, 0.01, 0.10, 0.57, 0.04 | 4 → 5 |
| Connect Four Move frequency, Q (withheld) | OXXX../....../....../XOOX../XO..../O...../...... O | [0, 1, 2, 3, 4, 5, 6] | 1 | [0, 0, 0, 0, 0, 0, 1] | 0.15, 0.02, 0.05, -0.00, 0.00, 0.56, 0.04 | 6 → 5 |
| Connect Four Move frequency, V (fitted) | X...../XOX.../X...../....../O...../OO..../...... X | [0, 1, 2, 3, 4, 5, 6] | 1 | [0, 0, 0, 0, 1, 0, 0] | -0.09, -0.06, -0.01, -0.06, 0.02, 0.17, -0.03 | 4 → 5 |
| Connect Four Move frequency, V (withheld) | X...../....../O...../....../....../....../...... X | [0, 1, 2, 3, 4, 5, 6] | 2 | [0, 0, 0, 0, 0, 2, 0] | -0.04, 0.13, 1.24, 0.12, 0.08, 0.51, 0.14 | 5 → 2 |
