# Reading the policy and value layers on the same boards

A policy assigns scores to legal replies and chooses the highest. The move-frequency value estimates how often the original took a candidate move. The von Neumann–Morgenstern (VNM) whole-game value estimates the expected signed, discounted score of the final move under uniform random continuation. A probe is a separately fitted linear predictor of a named quantity from hidden activities. It learns its coefficients on training boards. All measurements below use different groups of boards for evaluation. Each board still has replies available. The next mover is the player now to act. For the value networks the previous mover just arrived at this board. The move-frequency model also sees that arriving move.

Each entry gives the mean ± sample standard deviation across 16 independently trained originals per game, after averaging two board partitions and both weight initializations where applicable. The learning and measurement populations, conditional cases and additional controls are defined in the [review](../../../CHECKPOINT_I.md). [All individual original means, intervals and comparisons](confirm.json) · [Additional control results](controls.json)

## Tic-tac-toe

Next choice measures how often the probe predicts the original's next legal move. Winning chance is estimated with both players moving uniformly at random. Explained variation is the percentage reduction in squared error relative to always predicting the training average. Negative values indicate more error. The individual-unit column gives the absolute correlation in the range zero to one of the training-selected unit with the next mover's winning chance. The last column gives the actual policies' agreement with the original using their deployed readout.

| Layer | Next choice % | Next win variation % | Previous win variation % | Single-unit correlation | Deployed policy agreement % |
|---|---:|---:|---:|---:|---:|
| Frozen original | 79.2 ± 1.7 | 39.2 ± 4.0 | 35.7 ± 5.2 | 0.262 ± 0.052 | 100.0 ± 0.0 |
| Original, first layer | 76.4 ± 2.5 | 51.0 ± 3.7 | 46.4 ± 4.4 | 0.281 ± 0.035 | — |
| Board cells and seat | 57.3 ± 5.2 | 28.4 ± 4.1 | 39.9 ± 3.2 | 0.457 ± 0.024 | — |
| Random original features | 67.1 ± 2.7 | 41.0 ± 3.6 | 37.6 ± 4.7 | 0.349 ± 0.034 | — |
| Move policy, 2 units | 61.2 ± 4.0 | 1.0 ± 0.9 | 0.6 ± 0.6 | 0.087 ± 0.038 | 62.4 ± 4.1 |
| Move policy, 8 units | 68.1 ± 2.8 | 5.8 ± 3.2 | 5.8 ± 3.1 | 0.157 ± 0.056 | 72.6 ± 2.6 |
| Move-frequency value, 2 units | 55.3 ± 5.3 | 13.9 ± 5.4 | 1.6 ± 2.7 | 0.309 ± 0.093 | — |
| Move-frequency value, 8 units | 54.5 ± 4.6 | 44.5 ± 7.4 | 25.0 ± 8.5 | 0.572 ± 0.047 | — |
| VNM whole-game value, 2 units | 55.0 ± 5.8 | 56.4 ± 10.5 | 55.6 ± 9.3 | 0.643 ± 0.110 | — |
| VNM whole-game value, 8 units | 52.9 ± 5.1 | 71.4 ± 2.7 | 71.2 ± 4.4 | 0.789 ± 0.026 | — |

The next table counts the fraction of units best described by each named property on the training boards. Every unit enters once. Constant units on withheld cases receive their own category. The raw data include the chosen label, its signed withheld correlation, additional weaker associations with target quantities and all unit replacement effects for the policies.

| Candidate description | Original % | 2-unit policy % | 8-unit policy % | 8-unit move-frequency value % | 8-unit VNM value % |
|---|---:|---:|---:|---:|---:|
| O to move | 15.1 ± 4.0 | 0.0 ± 0.0 | 1.4 ± 2.8 | 9.2 ± 5.0 | 4.1 ± 3.7 |
| arrival favorite | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 31.6 ± 8.3 | 0.0 ± 0.0 |
| blocking move | 7.4 ± 3.8 | 9.4 ± 11.6 | 10.4 ± 4.9 | 0.4 ± 1.1 | 0.0 ± 0.0 |
| cell | 12.2 ± 6.3 | 7.8 ± 11.1 | 43.6 ± 15.3 | 1.8 ± 2.3 | 1.8 ± 2.8 |
| constant | 19.3 ± 5.9 | 26.6 ± 20.9 | 14.5 ± 7.1 | 29.3 ± 11.1 | 19.5 ± 10.4 |
| legal move | 1.6 ± 1.0 | 3.1 ± 7.2 | 8.0 ± 5.5 | 0.2 ± 0.8 | 1.6 ± 2.8 |
| next choice | 7.9 ± 2.7 | 35.9 ± 18.8 | 10.9 ± 5.9 | 0.4 ± 1.1 | 0.0 ± 0.0 |
| open line | 3.8 ± 2.0 | 0.8 ± 3.1 | 1.0 ± 1.9 | 5.1 ± 4.3 | 0.6 ± 1.3 |
| outcome | 18.0 ± 4.1 | 3.9 ± 7.5 | 3.9 ± 5.4 | 18.9 ± 7.8 | 49.8 ± 12.1 |
| pieces | 1.0 ± 0.7 | 0.0 ± 0.0 | 0.4 ± 1.1 | 2.9 ± 2.9 | 22.7 ± 10.5 |
| winning move | 13.6 ± 4.4 | 12.5 ± 14.4 | 6.1 ± 4.3 | 0.2 ± 0.8 | 0.0 ± 0.0 |

For the original and compact policies, replacing a single unit with its value on another legal board matched by seat and nearby piece count changes all of its outgoing move scores. Select the unit on training boards by its activity spread times the spread of its weights across legal moves. Random replacement averages over the other units. Equal-step replacement applies the selected unit's numerical displacement to one randomly chosen different coordinate.

| Policy | Selected unit changes move % | Random unit changes move % | Equal-step random changes move % | Training loss |
|---|---:|---:|---:|---:|
| Frozen original | 1.8 ± 0.7 | 0.3 ± 0.1 | 0.9 ± 0.7 | archived original |
| Move policy, 2 units | 23.8 ± 7.3 | 12.8 ± 6.2 | 19.1 ± 6.7 | 0.785 ± 0.113 |
| Move policy, 8 units | 18.2 ± 2.8 | 11.1 ± 1.8 | 12.8 ± 3.0 | 0.416 ± 0.055 |

### Reading an actual output

Let h be the final hidden activity and let s(a) and s(c) be the scores of two legal moves. Their difference equals the bias difference plus the inner product of h with the two moves' output-weight difference. Positive favors a over c. Units and moves are numbered from zero. The examples use original 220, first partition and initialization. The selected unit and its candidate label come from training positions. The displayed board is the first withheld case where the edit changed the move, when such a case exists.

- **Frozen original.** s(0) − s(4) = 0.108 + Σᵢ (wᵢ,0 − wᵢ,4) hᵢ. Unit 18 had output weights -0.981 and +0.472 for these moves. Its nominated feature was an immediate win at 1, with held-out correlation +0.128. Replacing its activity 0.000 by 4.932 changed the score difference from +5.926 to -1.240.
- **Move policy, 2 units.** s(7) − s(6) = 0.476 + (-1.097, +1.326) · h. Unit 0 had output weights -0.446 and +0.651 for these moves. Its nominated feature was an immediate win at 3, with held-out correlation +0.304. Replacing its activity 0.000 by 5.411 changed the score difference from +3.496 to -2.440.
- **Move policy, 8 units.** s(2) − s(4) = -0.476 + (+2.167, -0.071, +1.376, +1.689, -0.937, -1.212, -1.634, +1.423) · h. Unit 0 had output weights +0.806 and -1.361 for these moves. Its nominated feature was next mover occupies cell 0, with held-out correlation +0.290. Replacing its activity 0.971 by 0.000 changed the score difference from +1.174 to -0.929.

## Connect Four

Next choice measures how often the probe predicts the original's next legal move. Winning chance is estimated with both players moving uniformly at random. Explained variation is the percentage reduction in squared error relative to always predicting the training average. Negative values indicate more error. The individual-unit column gives the absolute correlation in the range zero to one of the training-selected unit with the next mover's winning chance. The last column gives the actual policies' agreement with the original using their deployed readout.

| Layer | Next choice % | Next win variation % | Previous win variation % | Single-unit correlation | Deployed policy agreement % |
|---|---:|---:|---:|---:|---:|
| Frozen original | 93.8 ± 5.9 | 13.9 ± 12.1 | 13.2 ± 11.8 | 0.186 ± 0.070 | 100.0 ± 0.0 |
| Board cells and seat | 87.0 ± 13.2 | 16.2 ± 5.1 | 17.3 ± 4.8 | 0.192 ± 0.060 | — |
| Random original features | 79.0 ± 8.9 | 3.2 ± 4.3 | 3.1 ± 4.7 | 0.206 ± 0.053 | — |
| Move policy, 2 units | 79.1 ± 12.9 | 0.4 ± 1.0 | 0.6 ± 1.0 | 0.097 ± 0.037 | 84.9 ± 13.4 |
| Move policy, 8 units | 82.8 ± 11.2 | -9.6 ± 42.2 | -5.9 ± 30.0 | 0.137 ± 0.059 | 87.0 ± 13.2 |
| Move-frequency value, 2 units | 79.2 ± 10.4 | -0.1 ± 0.5 | -0.0 ± 0.5 | 0.040 ± 0.022 | — |
| Move-frequency value, 8 units | 78.2 ± 9.2 | -0.8 ± 2.0 | 0.1 ± 1.4 | 0.083 ± 0.030 | — |
| VNM whole-game value, 2 units | 82.4 ± 9.4 | 37.0 ± 14.4 | 37.3 ± 14.4 | 0.471 ± 0.184 | — |
| VNM whole-game value, 8 units | 78.6 ± 6.9 | 49.8 ± 3.0 | 50.3 ± 2.4 | 0.612 ± 0.049 | — |

The next table counts the fraction of units best described by each named property on the training boards. Every unit enters once. Constant units on withheld cases receive their own category. The raw data include the chosen label, its signed withheld correlation, additional weaker associations with target quantities and all unit replacement effects for the policies.

| Candidate description | Original % | 2-unit policy % | 8-unit policy % | 8-unit move-frequency value % | 8-unit VNM value % |
|---|---:|---:|---:|---:|---:|
| O to move | 1.1 ± 1.9 | 3.1 ± 7.2 | 7.4 ± 6.5 | 0.2 ± 0.8 | 0.0 ± 0.0 |
| arrival favorite | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 31.1 ± 6.3 | 0.0 ± 0.0 |
| blocking move | 3.4 ± 3.8 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.2 ± 0.8 | 0.0 ± 0.0 |
| cell | 60.0 ± 3.5 | 11.7 ± 10.7 | 35.4 ± 14.0 | 3.7 ± 4.3 | 2.9 ± 2.7 |
| constant | 0.0 ± 0.0 | 32.0 ± 18.2 | 20.7 ± 12.4 | 38.7 ± 11.7 | 42.4 ± 7.8 |
| legal move | 14.7 ± 7.1 | 21.1 ± 13.5 | 10.4 ± 9.6 | 3.5 ± 4.8 | 1.8 ± 2.8 |
| next choice | 7.3 ± 3.2 | 13.3 ± 11.6 | 10.5 ± 8.1 | 0.2 ± 0.8 | 0.2 ± 0.8 |
| open line | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 2.9 ± 2.7 | 13.5 ± 6.6 |
| outcome | 0.0 ± 0.0 | 1.6 ± 4.3 | 2.0 ± 2.5 | 2.0 ± 2.2 | 23.0 ± 7.1 |
| pieces | 1.6 ± 1.1 | 17.2 ± 17.0 | 13.7 ± 7.6 | 17.4 ± 9.1 | 16.2 ± 6.6 |
| winning move | 11.9 ± 4.6 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.2 ± 0.8 | 0.0 ± 0.0 |

For the original and compact policies, replacing a single unit with its value on another legal board matched by seat and nearby piece count changes all of its outgoing move scores. Select the unit on training boards by its activity spread times the spread of its weights across legal moves. Random replacement averages over the other units. Equal-step replacement applies the selected unit's numerical displacement to one randomly chosen different coordinate.

| Policy | Selected unit changes move % | Random unit changes move % | Equal-step random changes move % | Training loss |
|---|---:|---:|---:|---:|
| Frozen original | 1.7 ± 1.9 | 0.3 ± 0.3 | 0.9 ± 0.6 | archived original |
| Move policy, 2 units | 2.6 ± 2.6 | 0.7 ± 0.9 | 7.5 ± 5.1 | 0.695 ± 0.215 |
| Move policy, 8 units | 0.8 ± 0.9 | 0.4 ± 0.5 | 1.2 ± 1.4 | 0.538 ± 0.199 |

### Reading an actual output

Let h be the final hidden activity and let s(a) and s(c) be the scores of two legal moves. Their difference equals the bias difference plus the inner product of h with the two moves' output-weight difference. Positive favors a over c. Units and moves are numbered from zero. The examples use original 220, first partition and initialization. The selected unit and its candidate label come from training positions. The displayed board is the first withheld case where the edit changed the move, when such a case exists.

- **Frozen original.** s(4) − s(5) = 0.000 + Σᵢ (wᵢ,4 − wᵢ,5) hᵢ. Unit 57 had output weights +1.000 and +0.000 for these moves. Its nominated feature was an immediate threat at 4, with held-out correlation +0.744. Replacing its activity 1.067 by -0.236 changed the score difference from +1.136 to -0.167.
- **Move policy, 2 units.** s(4) − s(2) = -0.833 + (-0.709, +0.300) · h. Unit 1 had output weights +0.422 and +0.122 for these moves. Its nominated feature was previous mover occupies cell 14, with held-out correlation -0.287. Replacing its activity 5.200 by 0.920 changed the score difference from +0.727 to -0.557.
- **Move policy, 8 units.** s(3) − s(2) = 0.282 + (-0.503, -0.465, +0.348, -0.587, -0.085, -0.678, -0.216, +0.609) · h. Unit 1 had output weights +0.045 and +0.511 for these moves. Its nominated feature was legal move 3, with held-out correlation +0.172. Replacing its activity 0.000 by 1.977 changed the score difference from +0.644 to -0.276.

## Paired differences

Subtract the eight-unit value network's result from the original policy layer's result on the same boards. Each difference and its 95% interval are in percentage points. A p-value gives the two-sided probability of a result at least this extreme under a zero-mean reference. The adjusted probabilities account for the eight comparisons together using Holm's procedure.

| Game | Reference | Measurement | Difference ± spread | 95% interval | Raw p | Adjusted p |
|---|---|---|---:|---:|---:|---:|
| Tic-tac-toe | Move-frequency value, 8 units | Next choice | 24.7 ± 3.9 | [22.62, 26.82] | 1.16e-13 | 8.09e-13 |
| Tic-tac-toe | Move-frequency value, 8 units | Next win variation | -5.3 ± 7.9 | [-9.50, -1.08] | 0.0172 | 0.0172 |
| Tic-tac-toe | VNM whole-game value, 8 units | Next choice | 26.3 ± 4.3 | [23.98, 28.61] | 1.94e-13 | 1.16e-12 |
| Tic-tac-toe | VNM whole-game value, 8 units | Next win variation | -32.2 ± 4.6 | [-34.68, -29.77] | 2.31e-14 | 1.85e-13 |
| Connect Four | Move-frequency value, 8 units | Next choice | 15.6 ± 4.5 | [13.54, 17.62] | 6.22e-10 | 1.87e-09 |
| Connect Four | Move-frequency value, 8 units | Next win variation | 14.7 ± 13.1 | [11.68, 17.76] | 3.98e-07 | 7.96e-07 |
| Connect Four | VNM whole-game value, 8 units | Next choice | 15.1 ± 2.7 | [13.67, 16.61] | 9.08e-12 | 4.54e-11 |
| Connect Four | VNM whole-game value, 8 units | Next win variation | -35.9 ± 13.7 | [-39.20, -32.61] | 8.14e-11 | 3.26e-10 |

## Width, board and simulation controls

A legal-priority rule chooses the most commonly preferred available move in the fitting data. The influential-eight reading retains the eight native coordinates with the largest training influence. The additional board-only move-frequency network estimates the same counts without seeing the arriving action. The demonstrated-final-move VNM network weights the final move by its demonstration frequency. For the outcome-label replay, a bounded prediction clips a probability to zero through one. Connect Four uses 96 newly simulated continuations per withheld board, independent of the 24-path training estimates. Tic-tac-toe enumerates all continuations exactly.

| Measurement % | Tic-tac-toe | Connect Four |
|---|---:|---:|
| Forced move share | 6.1 ± 0.9 | 0.0 ± 0.0 |
| Legal-priority accuracy | 55.8 ± 5.6 | 87.1 ± 13.1 |
| Uniform legal choice accuracy | 36.0 ± 1.0 | 14.8 ± 0.1 |
| Eight influential policy coordinates, next choice | 63.7 ± 3.7 | 88.8 ± 10.9 |
| Eight random policy coordinates, next choice | 62.9 ± 4.2 | 73.3 ± 15.7 |
| Eight influential coordinates, next win variation | 6.3 ± 3.9 | 4.8 ± 8.3 |
| Eight random coordinates, next win variation | 6.5 ± 4.5 | 1.1 ± 3.4 |
| Board-only move-frequency value, next win variation | 45.1 ± 9.1 | -1.0 ± 3.1 |
| Demonstrated-final-move VNM value, next win variation | 61.3 ± 5.1 | 30.0 ± 8.0 |
| Original, bounded win prediction and independent outcomes | 39.5 ± 4.1 | 19.7 ± 15.1 |
| Eight-unit policy, bounded win prediction and independent outcomes | 5.8 ± 3.2 | 2.5 ± 2.9 |
| Eight-unit move-frequency value, bounded win prediction and independent outcomes | 44.9 ± 7.5 | -1.2 ± 2.4 |
| Eight-unit VNM value, bounded win prediction and independent outcomes | 72.0 ± 2.7 | 60.8 ± 3.3 |
