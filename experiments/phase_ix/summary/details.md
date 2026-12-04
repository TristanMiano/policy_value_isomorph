# Transfer, exposure and source quality

A reward pays a scalar prize on the last tic-tac-toe board. A source learns one prize. A target player learns a new prize using only the source’s frozen hidden activities. Return is the target prize earned in a complete game against an opponent choosing uniformly among legal moves. Raw payoff is in units from −1 to +1. Advantages and regrets below use percentage points of this two-unit span. For each table, mean ± SD gives the mean and sample standard deviation over the independent confirmation groups. Brackets give individual 95% intervals for paired differences under a Student t model. The main report defines each reward and control. [Reward definitions and study design](results.md#rewards-players-and-repeats)

## What the players actually earned

A win means that the learner's seat completed the winning line under ordinary stopping. A draw is a full board with neither seat winning. A loss is the remaining probability. These happen even when the player's assigned prize rewards a different outcome. New prizes, both seats and the six families receive equal weight. The best possible and uniform-move returns use exact game calculations for the same starts.

| Teacher or reference | Starting position | Target prize, mean ± SD | Ordinary wins (%) | Draws (%) | Losses (%) |
|---|---|---|---|---|---|
| Winning | empty | 0.156 ± 0.013 | 48.523 ± 2.719 | 11.862 ± 1.335 | 39.614 ± 2.425 |
| Winning | held, nonempty | 0.062 ± 0.012 | 48.849 ± 2.504 | 16.386 ± 1.889 | 34.765 ± 2.093 |
| Losing | empty | 0.153 ± 0.014 | 47.329 ± 2.396 | 11.877 ± 1.486 | 40.794 ± 2.132 |
| Losing | held, nonempty | 0.061 ± 0.012 | 48.296 ± 2.435 | 16.431 ± 1.880 | 35.273 ± 2.044 |
| Weighted squares | empty | 0.154 ± 0.014 | 47.709 ± 2.184 | 11.834 ± 1.508 | 40.458 ± 1.885 |
| Weighted squares | held, nonempty | 0.061 ± 0.012 | 48.315 ± 2.309 | 16.422 ± 1.907 | 35.263 ± 2.007 |
| Raw board | empty | 0.145 ± 0.016 | 44.384 ± 2.248 | 11.959 ± 0.860 | 43.657 ± 2.205 |
| Raw board | held, nonempty | 0.050 ± 0.013 | 46.848 ± 2.046 | 16.335 ± 1.580 | 36.816 ± 1.902 |
| Shared, one label per board | empty | 0.155 ± 0.015 | 46.833 ± 2.608 | 12.173 ± 1.549 | 40.994 ± 2.371 |
| Shared, one label per board | held, nonempty | 0.060 ± 0.012 | 47.928 ± 2.393 | 16.510 ± 1.884 | 35.562 ± 1.915 |

| Starting population | Uniform expected prize | Best possible prize | Available improvement over uniform |
|---|---|---|---|
| empty | 0.000 ± 0.007 | 0.369 ± 0.014 | 0.369 ± 0.012 |
| held, nonempty | 0.002 ± 0.011 | 0.180 ± 0.012 | 0.178 ± 0.005 |

The fraction of the possible improvement achieved divides earned minus uniform payoff by best possible minus uniform payoff. Division uses each target and start separately. A constant target has an undefined fraction. The full arrays carry both exact references in each repeat, with every matrix cell, and the [aggregate arrays](all_cells.npz) give means and spreads. A fixed list of randomly generated prizes is used during development. Fresh prizes are independently redrawn for each confirmation group.

## How much labeled data and which layer?

An affine reader fits one weighted sum plus an intercept per move. The nonlinear reader also learns 32 hidden activities and uses two random initializations. Inputs are calibrated on the permitted fitting roots. Regularization shrinks an affine reader’s coefficients. A rectified hidden activity clips a negative weighted sum to zero. Each teacher has four such hidden layers, all of width 64 in the main comparison. The table gives the winning teacher’s advantage over raw cells with the same kind of reader, on the twelve new prizes. Every layer–budget combination and the average area under the curve on a log board-count scale are in the [learning table](learning.tsv).

| Source hidden layer | Reader | 32 boards | 128 boards | 512 boards | All fitting boards |
|---|---|---|---|---|---|
| 1 | Affine | +0.785 [+0.728, +0.843] | +0.598 [+0.504, +0.693] | +1.207 [+1.112, +1.303] | +1.549 [+1.447, +1.650] |
| 1 | Nonlinear | +0.131 [+0.103, +0.159] | +0.520 [+0.482, +0.558] | +0.677 [+0.632, +0.723] | +0.688 [+0.648, +0.728] |
| 2 | Affine | +0.962 [+0.886, +1.038] | +0.415 [+0.317, +0.513] | +0.944 [+0.848, +1.040] | +1.357 [+1.255, +1.459] |
| 2 | Nonlinear | +0.243 [+0.197, +0.289] | +0.544 [+0.487, +0.600] | +0.649 [+0.597, +0.701] | +0.642 [+0.591, +0.692] |
| 3 | Affine | +0.968 [+0.870, +1.066] | +0.273 [+0.178, +0.368] | +0.762 [+0.668, +0.857] | +1.153 [+1.048, +1.258] |
| 3 | Nonlinear | +0.326 [+0.257, +0.394] | +0.440 [+0.369, +0.510] | +0.476 [+0.420, +0.532] | +0.450 [+0.395, +0.506] |
| 4 | Affine | +0.758 [+0.661, +0.855] | +0.201 [+0.096, +0.306] | +0.611 [+0.516, +0.706] | +0.948 [+0.842, +1.054] |
| 4 | Nonlinear | +0.294 [+0.210, +0.378] | +0.259 [+0.185, +0.332] | +0.251 [+0.192, +0.309] | +0.217 [+0.162, +0.272] |

## What the sources learned

Exact action-value training minimizes the mean squared difference between predicted and exact move payoffs. Each board counts equally and divides its weight equally among legal moves. It uses exact values without visit counts or outcome sampling. Choice training minimizes negative log probability averaged over all equally optimal legal moves. Joint training adds that loss to the action-value squared error. Adam updates weights using running estimates of the gradient and its squared size. The four 64-unit hidden layers receive 128 boards per update at learning rate 0.002. The standard source checkpoint is update 640. Source loss files also record validation boards withheld from the updates.

| What source training predicted | Fitting loss, mean ± SD | Validation loss, mean ± SD |
|---|---|---|
| Action payoffs (squared payoff units) | +0.024 ± 0.000 [+0.024, +0.024] | +0.040 ± 0.001 [+0.040, +0.041] |
| Move distribution (natural-log units) | +0.562 ± 0.004 [+0.560, +0.564] | +0.785 ± 0.015 [+0.779, +0.790] |
| Both (sum of the two losses) | +0.606 ± 0.004 [+0.604, +0.607] | +0.831 ± 0.015 [+0.825, +0.836] |

| Value-source updates | Mean own regret (span points) | Mean fresh target return | Fresh difference from update 640 (span points) |
|---|---|---|---|
| 64 | 7.648 ± 0.275 | 0.058 ± 0.012 | -0.087 [-0.102, -0.071] |
| 256 | 3.090 ± 0.085 | 0.059 ± 0.012 | -0.029 [-0.035, -0.023] |
| 640 | 2.185 ± 0.055 | 0.060 ± 0.012 | +0.000 [+0.000, +0.000] |
| 1280 | 1.843 ± 0.046 | 0.060 ± 0.012 | +0.012 [+0.008, +0.015] |

For comparable source playing strengths we took a choice or joint fit’s own regret, found the two surrounding regrets across the four value-training checkpoints of the same reward and repeat, and linearly interpolated the corresponding downstream returns. This comparison is descriptive and only includes overlaps in observed regret. Matching which sources reached the same performance can change the composition. [Counts included per group and objective](matched_source_regret.tsv)

| Change at matched source regret | Downstream difference in span points |
|---|---|
| choice | -0.027 ± 0.020 [-0.034, -0.019] |
| joint | +0.001 ± 0.026 [-0.009, +0.010] |

Centered linear alignment compares the relative geometry of hidden activities on the same boards. It ranges from zero to one, with one meaning the centered inner-product structures are proportional. The table averages the 16 teaching rewards, the first 256 withheld decision boards ordered by placement count then board code, and the two board partitions. The independently initialized same-objective pairs calibrate the cross-objective comparison.

| Layer | Two value fits | Two choice fits | Value and choice | Cross minus mean within-objective |
|---|---|---|---|---|
| 1 | +0.904 ± 0.005 [+0.903, +0.906] | +0.897 ± 0.005 [+0.895, +0.898] | +0.851 ± 0.005 [+0.849, +0.853] | -0.050 ± 0.003 [-0.051, -0.049] |
| 2 | +0.853 ± 0.008 [+0.850, +0.856] | +0.780 ± 0.010 [+0.776, +0.784] | +0.655 ± 0.009 [+0.651, +0.658] | -0.162 ± 0.008 [-0.165, -0.159] |
| 3 | +0.802 ± 0.011 [+0.798, +0.806] | +0.655 ± 0.012 [+0.651, +0.660] | +0.405 ± 0.010 [+0.401, +0.408] | -0.324 ± 0.012 [-0.328, -0.319] |
| 4 | +0.826 ± 0.008 [+0.823, +0.829] | +0.639 ± 0.013 [+0.635, +0.644] | +0.252 ± 0.007 [+0.250, +0.255] | -0.480 ± 0.009 [-0.484, -0.477] |

## Coverage during play

Each collection pays for 12,288 actual placements per teacher, across eight rounds and 64 parallel game streams. Half the streams start in either focal seat and the focal seat alternates when new games start. With at least nine moves left in a round, starts are half empty and half uniformly drawn from the permitted nonterminal fitting boards. Shorter remaining budgets use positions that can finish in time. Only focal actions on fitting boards enter the sampled-payoff squared-error loss. Shared-experience training uses one common collection per split; exchanged experience takes the collection made by the teacher seven entries later in the circular registry. Each update uses 128 records, 48 updates per round. A visited move means a distinct board-and-action pair.

| Collection | Focal fitting visits | Distinct boards | Distinct moves | Training squared error | Own expected prize | Fresh target prize |
|---|---|---|---|---|---|---|
| Own exploring games | 3943.131 ± 68.178 | 1696.229 ± 14.781 | 2230.077 ± 20.672 | 0.095 ± 0.002 | 0.180 ± 0.005 | 0.058 ± 0.012 |
| Uniform shared collection | 3927.953 ± 74.802 | 1897.469 ± 21.861 | 2737.344 ± 33.555 | 0.117 ± 0.003 | 0.185 ± 0.005 | 0.058 ± 0.012 |
| Another reward’s games | 3943.131 ± 68.178 | 1696.229 ± 14.781 | 2230.077 ± 20.672 | 0.104 ± 0.003 | 0.174 ± 0.005 | 0.058 ± 0.012 |

The full move, seat, board and terminal records allow counting any specific missing action. The next table compares poorly and frequently visited sets of source rewards within each repeat. The split uses the eight smallest versus eight largest counts of distinct fitted board–action pairs in the original exploring collections, breaking ties in registry order. An association across rewards can reflect prize structure as well as exposure.

| Source rewards | Distinct fitted moves | Fresh prize | Advantage over common experience |
|---|---|---|---|
| Least-covered eight | 2176.962 ± 20.086 | 0.059 ± 0.012 | -0.001 [-0.011, +0.009] |
| Most-covered eight | 2283.192 ± 22.545 | 0.058 ± 0.012 | -0.000 [-0.010, +0.010] |

## Changing the ending

Ordinary tic-tac-toe stops on the first line. The second environment always takes nine moves and then compares completed line counts for the two seats. Each environment has its own source, target labels, best possible play and random-player reference. Common starts are exactly the withheld nonempty, ordinary decision positions in the corresponding split. Equal weighting across the two seats applies to all three panels. The fixed informative comparison removes both teachers’ own targets and constant duration prizes, then reweights represented families equally.

| Final-target panel | Teacher compared with winning | Ordinary advantage | Nine-placement advantage | Paired change |
|---|---|---|---|---|
| common fixed informative | losing | +0.024 ± 0.108 [-0.015, +0.063] | -0.016 ± 0.108 [-0.055, +0.023] | -0.040 ± 0.149 [-0.093, +0.014] |
| common fixed informative | weighted cells | +0.250 ± 0.091 [+0.217, +0.282] | +0.271 ± 0.102 [+0.234, +0.308] | +0.021 ± 0.113 [-0.020, +0.062] |
| common fixed informative | random prize A | +0.377 ± 0.142 [+0.325, +0.428] | +0.232 ± 0.092 [+0.198, +0.265] | -0.145 ± 0.158 [-0.202, -0.088] |
| fresh | losing | +0.077 ± 0.083 [+0.047, +0.107] | -0.009 ± 0.083 [-0.038, +0.021] | -0.086 ± 0.121 [-0.129, -0.042] |
| fresh | weighted cells | +0.068 ± 0.100 [+0.032, +0.104] | +0.041 ± 0.074 [+0.014, +0.068] | -0.027 ± 0.092 [-0.060, +0.006] |
| fresh | random prize A | +0.202 ± 0.088 [+0.170, +0.234] | +0.089 ± 0.082 [+0.059, +0.118] | -0.113 ± 0.103 [-0.150, -0.076] |

| Nine-placement population | Win teacher on fresh targets | Uniform reference | Optimal reference |
|---|---|---|---|
| empty | 0.173 ± 0.026 | 0.000 ± 0.022 | 0.330 ± 0.024 |
| all held nine-placement starts | 0.059 ± 0.022 | 0.000 ± 0.021 | 0.135 ± 0.022 |
| held starts shared with ordinary play | 0.067 ± 0.022 | -0.000 ± 0.021 | 0.152 ± 0.022 |

Under fixed length the long and short prizes pay +1 and −1 on every ending, respectively, with zero gain available for any move for either seat. Both absolute returns remain in the saved arrays. Of the ordinary game’s 958 terminal boards, none contains lines for both seats. Of the 126 nine-placement endings, 36 do. The change in ordering measures the combined consequences of an altered rule for ending play and altered opportunities to earn each prize.

## Width and the shuffled-label controls

The original middle-layer shuffle reassigned 14.313 ± 2.297% of the 128 boards within groups sharing a legal menu. Many boards had unique menus. A supplementary shuffle reassigns each legal action’s payoff independently among boards where that action is legal. It reassigned 97.965 ± 0.325% of legal label positions while preserving each move’s marginal payoff distribution. The table also includes a randomly initialized eight-unit network matched to the smaller source layer. The same independent groups and new prizes enter every comparison.

| Paired difference in span points | Mean ± SD [95% interval] | Holm p (five supplementary contrasts) |
|---|---|---|
| wide minus narrow random network | +0.206 ± 0.162 [+0.147, +0.264] | 1.35e-07 |
| narrow trained minus narrow random, all teachers | +0.092 ± 0.063 [+0.070, +0.115] | 8.94e-09 |
| narrow winning minus narrow random | +0.110 ± 0.099 [+0.075, +0.146] | 1.02e-06 |
| strong shuffle winning minus cells, generation three | -0.195 ± 0.051 [-0.214, -0.177] | 1.16e-19 |
| trained minus strong shuffle, change in winning advantage | -0.003 ± 0.055 [-0.023, +0.017] | 0.75 |

## Time and fitting coverage

Across the 32 independent groups, the mean full target-fitting budget was 2917.703 ± 26.541 boards per partition. The sum of per-slot source, matrix, recursive and robustness wall times was 0.75 worker-hours. Workers overlapped on the same graphics processor. Supplements and file verification are additional. The per-group mean time per slot was 21.038 ± 1.776 seconds. The archive contains finite conditional evaluations, network weights and the random seeds for each fit. [File schema and reproduction](../README.md)
