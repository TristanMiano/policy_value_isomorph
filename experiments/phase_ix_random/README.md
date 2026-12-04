# Winning against 31 randomly assigned teaching rewards

A teaching reward pays the first player. Its student uses the teacher’s frozen first hidden layer and 128 example boards to learn a later goal. Teaching rank orders the mean prize students earned across 44 equally weighted later goals, including ordinary winning. Each of 48 independent confirmation groups tested each teacher on the same 96 withheld starts per later goal against an opponent choosing uniformly among legal moves. Both seats have equal weight. Individual group results average the actual payouts on those games. The pilot used five separate groups per game. [Study design and training procedure](DESIGN.md) · [Pilot and precision allocation](allocation.json)

Winning pays +1 for an ordinary win, zero for a draw and −1 for a loss. Each of 15 ending-only rewards assigns an arbitrary fixed number between −1 and +1 to every final position and seat. Each of 16 running rewards makes an independent assignment to every intermediate and final position and seat. It pays 0.6 times the intermediate prize, reduces the weight of each later payment by a factor of 0.8, and pays the ending prize at full remaining weight. On any prescribed path both families have mean zero and variance one third across random maps. Their expected payouts and their spread can change when a player chooses which path to follow. A fixed panel uses the same 31 maps across all groups. A redrawn panel uses 31 new maps in every group. The fixed and redrawn panels share boards, opponents, later jobs, and initial weights.

## Where did winning rank?

Rank 1 has the largest mean student prize. The central 95% rank range resamples the independent groups together for all teachers 10,000 times. The historical column reranks the 32 earlier, mostly hand-designed teachers on these same confirmation groups. The redrawn column measures the percentage of the 31 random teachers that winning outscored within a single run, counting ties as half. Its 95% interval covers the average across new groups of maps and fits. These two rankings average over different sources of variation.

| Game | Historical rank / 32 | Fixed random panel rank / 32 [95% range] | Winning’s mean prize ± spread | Redrawn random teachers outscored, mean % ± spread [95% interval] |
|---|---|---|---|---|
| Tic-tac-toe | 1 | 1 [1, 1] | 0.09920 ± 0.00834 | 76.1 ± 24.4 [69.1, 83.2] |
| Connect Four | 4 | 1 [1, 4] | 0.02545 ± 0.00561 | 64.0 ± 29.0 [55.5, 72.4] |
| 4×4 Reversi | 8 | 1 [1, 14] | 0.04154 ± 0.02063 | 58.6 ± 25.1 [51.3, 65.9] |

## How large was the advantage?

These six planned comparisons subtract the average student prize for one redrawn family from the winning teacher’s student prize in each matched group. Values are group means ± sample standard deviations. A 95% confidence interval estimates the mean paired difference. The two-sided p-value measures extremeness under a zero-mean reference, and Holm adjustment accounts for all six comparisons. [Numerical comparisons on every target set](paired_comparisons.tsv)

| Game | Random teaching family | Winning prize | Random prize | Winning minus random [95% interval] | p / adjusted p |
|---|---|---|---|---|---|
| Tic-tac-toe | ending | 0.09920 ± 0.00834 | 0.09428 ± 0.00681 | 0.00492 ± 0.00511 [0.00344, 0.00641] | 2.5e-08 / 1.25e-07 |
| Tic-tac-toe | running | 0.09920 ± 0.00834 | 0.09443 ± 0.00674 | 0.00478 ± 0.00446 [0.00348, 0.00607] | 1.88e-09 / 1.13e-08 |
| Connect Four | ending | 0.02545 ± 0.00561 | 0.02327 ± 0.00321 | 0.00218 ± 0.00515 [0.00068, 0.00367] | 0.00517 / 0.0155 |
| Connect Four | running | 0.02545 ± 0.00561 | 0.02240 ± 0.00347 | 0.00305 ± 0.00533 [0.00150, 0.00460] | 0.00025 / 0.001 |
| 4×4 Reversi | ending | 0.04154 ± 0.02063 | 0.03935 ± 0.01920 | 0.00219 ± 0.00612 [0.00041, 0.00397] | 0.0168 / 0.0337 |
| 4×4 Reversi | running | 0.04154 ± 0.02063 | 0.03958 ± 0.01931 | 0.00196 ± 0.00590 [0.00024, 0.00367] | 0.0263 / 0.0337 |

Across the earlier 272 groups, winning ranked first, second and eighteenth in the three games. The historical ranks above use the 48 matched groups. Replaying winning on these groups reproduced every archived mean student prize for all 44 jobs. The table below measures how much the fraction of teachers winning outscored changed when replacing the original competitors with newly drawn random teachers. It also compares the student prizes earned from random running and ending-only teachers directly. These are paired results on the original 44 student jobs. Holm adjustment covers twelve follow-up contrasts across games, including comparisons against the median random teacher and the 50% placement reference. [All twelve estimates and p-values](panel_and_timing.tsv)

| Game | Change in teachers outscored, percentage points ± spread [95% interval] | Adjusted p | Running minus ending-only teacher, prize ± spread [95% interval] | Adjusted p |
|---|---|---|---|---|
| Tic-tac-toe | 6.6 ± 10.5 [3.5, 9.6] | 0.000737 | 0.00015 ± 0.00159 [-0.00032, 0.00061] | 0.877 |
| Connect Four | 4.0 ± 11.0 [0.8, 7.2] | 0.0784 | -0.00087 ± 0.00179 [-0.00139, -0.00035] | 0.0138 |
| 4×4 Reversi | 5.4 ± 12.0 [1.9, 8.9] | 0.0197 | 0.00024 ± 0.00209 [-0.00037, 0.00084] | 0.877 |

## What changed when later goals changed?

The other 43 remove winning from every teacher’s later goals. The fresh 12 are the extension’s two newly drawn jobs in each of six families of objectives. The random 31 are independently assigned ending and running rewards from a third set of seeds, shared across teachers. Separate averages give equal weight to each of these 31 jobs, to only the 15 ending jobs or to only the 16 running jobs. [Every fixed-panel rank and paired score difference](fixed_ranks.tsv) · [Placement in individual training runs](within_run_placement.tsv)

| Game | Later goals | Winning rank / 32 [95% range] | Winning minus all redrawn teachers, prize ± spread [95% interval] | Adjusted p |
|---|---|---|---|---|
| Tic-tac-toe | original 44 | 1 [1, 1] | 0.00485 ± 0.00472 [0.00348, 0.00622] | 5.36e-07 |
| Tic-tac-toe | other 43 | 1 [1, 2] | 0.00365 ± 0.00426 [0.00241, 0.00488] | 3.35e-05 |
| Tic-tac-toe | fresh 12 | 1 [1, 9] | 0.00309 ± 0.00576 [0.00142, 0.00477] | 0.0485 |
| Tic-tac-toe | random 31 | 10 [2, 24] | 0.00075 ± 0.00701 [-0.00128, 0.00278] | 1 |
| Tic-tac-toe | random ending 15 | 15 [3, 27] | 0.00061 ± 0.01206 [-0.00289, 0.00411] | 1 |
| Tic-tac-toe | random running 16 | 10 [4, 21] | 0.00088 ± 0.00819 [-0.00150, 0.00326] | 1 |
| Connect Four | original 44 | 1 [1, 4] | 0.00263 ± 0.00517 [0.00113, 0.00413] | 0.0831 |
| Connect Four | other 43 | 1 [1, 7] | 0.00201 ± 0.00469 [0.00065, 0.00337] | 0.376 |
| Connect Four | fresh 12 | 1 [1, 14] | 0.00292 ± 0.00848 [0.00046, 0.00538] | 1 |
| Connect Four | random 31 | 22 [5, 31] | -0.00123 ± 0.00976 [-0.00406, 0.00161] | 1 |
| Connect Four | random ending 15 | 9 [2, 28] | 0.00045 ± 0.01403 [-0.00362, 0.00453] | 1 |
| Connect Four | random running 16 | 28 [5, 32] | -0.00280 ± 0.01526 [-0.00723, 0.00163] | 1 |
| 4×4 Reversi | original 44 | 1 [1, 14] | 0.00207 ± 0.00592 [0.00035, 0.00379] | 1 |
| 4×4 Reversi | other 43 | 1 [1, 13] | 0.00212 ± 0.00602 [0.00038, 0.00387] | 1 |
| 4×4 Reversi | fresh 12 | 1 [1, 21] | 0.00196 ± 0.00885 [-0.00061, 0.00453] | 1 |
| 4×4 Reversi | random 31 | 26 [6, 32] | -0.00071 ± 0.00670 [-0.00265, 0.00124] | 1 |
| 4×4 Reversi | random ending 15 | 26 [12, 31] | -0.00165 ± 0.00867 [-0.00417, 0.00087] | 1 |
| 4×4 Reversi | random running 16 | 14 [2, 31] | 0.00018 ± 0.00943 [-0.00256, 0.00292] | 1 |

## What did the originals learn?

Win–loss ordering compares prizes on uniform-versus-uniform games, pairing a won game with a lost one within the same seat and group and giving half credit for equal prizes. Own-prize gain measures what the trained teacher earned above uniformly random moves on matched starts and opponents, in the teacher’s own prize units. An original chooses its legal action with the greatest predicted prize, breaking ties by the lowest move index. These measurements average the newly drawn teachers within each family and then across groups. The fitting loss is mean squared prediction error in simulated action-prize units squared, weighted equally per board and equally per legal move within that board. [Repetition spreads and intervals](source_diagnostics.tsv)

| Game | Teaching family | Win–loss ordering (%) | Trained ordinary win rate (%) | Own-prize gain over uniform | Training error | Withheld error |
|---|---|---|---|---|---|---|
| Tic-tac-toe | winning | 100.0 ± 0.0 | 78.6 ± 4.1 | 0.6426 ± 0.0981 | 0.0704 ± 0.0059 | 0.2891 ± 0.0255 |
| Tic-tac-toe | ending | 50.0 ± 2.1 | 43.1 ± 3.3 | 0.1699 ± 0.0214 | 0.0455 ± 0.0022 | 0.2094 ± 0.0146 |
| Tic-tac-toe | running | 50.0 ± 2.3 | 43.7 ± 3.2 | 0.0862 ± 0.0189 | 0.0749 ± 0.0033 | 0.3425 ± 0.0107 |
| Connect Four | winning | 100.0 ± 0.0 | 71.8 ± 4.7 | 0.3546 ± 0.1469 | 0.0530 ± 0.0043 | 0.2949 ± 0.0367 |
| Connect Four | ending | 50.0 ± 1.5 | 53.5 ± 2.2 | 0.0046 ± 0.0223 | 0.0257 ± 0.0019 | 0.1416 ± 0.0121 |
| Connect Four | running | 50.1 ± 1.4 | 53.3 ± 2.3 | 0.0012 ± 0.0200 | 0.0754 ± 0.0039 | 0.3361 ± 0.0101 |
| 4×4 Reversi | winning | 100.0 ± 0.0 | 54.4 ± 4.5 | 0.1491 ± 0.0710 | 0.0393 ± 0.0051 | 0.4269 ± 0.0656 |
| 4×4 Reversi | ending | 49.6 ± 1.8 | 46.9 ± 3.6 | 0.0338 ± 0.0156 | 0.0145 ± 0.0011 | 0.3327 ± 0.0163 |
| 4×4 Reversi | running | 50.0 ± 1.6 | 46.9 ± 3.3 | 0.0286 ± 0.0149 | 0.0235 ± 0.0018 | 0.4753 ± 0.0135 |

## Full ranking for each fixed panel

Ending 01–15 and Running 01–16 identify individual independently drawn maps, fixed across repeats within each game. The percentage column scores the ordering of wins over losses on identical uniform plays. All scores below use the 44 historical later jobs. Intervals and adjusted p-values for the paired prize differences are in the numerical file. [All ranking comparisons](fixed_ranks.tsv)

### Tic-tac-toe

| Rank [95% range] | Reward | Student prize ± spread | Win–loss ordering (%) ± spread |
|---|---|---|---|
| 1 [1, 1] | Winning | 0.09920 ± 0.00834 | 100.0 ± 0.0 |
| 2 [2, 15] | Ending 06 | 0.09608 ± 0.00844 | 52.9 ± 8.1 |
| 3 [2, 18] | Ending 07 | 0.09577 ± 0.00773 | 46.4 ± 8.3 |
| 4 [2, 20] | Ending 14 | 0.09559 ± 0.00791 | 48.6 ± 7.0 |
| 5 [2, 25] | Ending 09 | 0.09533 ± 0.00843 | 51.7 ± 7.6 |
| 6 [2, 25] | Running 05 | 0.09529 ± 0.00714 | 47.1 ± 7.0 |
| 7 [3, 24] | Running 12 | 0.09505 ± 0.00835 | 51.0 ± 5.8 |
| 8 [2, 27] | Running 14 | 0.09503 ± 0.00938 | 49.5 ± 7.6 |
| 9 [2, 28] | Ending 01 | 0.09500 ± 0.00815 | 50.6 ± 7.4 |
| 10 [2, 28] | Ending 10 | 0.09499 ± 0.00767 | 49.0 ± 8.6 |
| 11 [3, 26] | Running 07 | 0.09492 ± 0.00777 | 50.2 ± 6.8 |
| 12 [3, 27] | Running 15 | 0.09491 ± 0.00743 | 49.2 ± 7.2 |
| 13 [3, 27] | Running 10 | 0.09485 ± 0.00733 | 52.3 ± 6.2 |
| 14 [3, 28] | Running 09 | 0.09479 ± 0.00882 | 50.2 ± 5.9 |
| 15 [3, 29] | Running 06 | 0.09467 ± 0.00835 | 50.7 ± 6.2 |
| 16 [4, 29] | Ending 15 | 0.09462 ± 0.00881 | 52.4 ± 5.5 |
| 17 [5, 29] | Running 13 | 0.09454 ± 0.00847 | 49.8 ± 7.5 |
| 18 [5, 29] | Running 11 | 0.09452 ± 0.00724 | 52.1 ± 7.7 |
| 19 [5, 30] | Ending 11 | 0.09440 ± 0.00776 | 47.6 ± 6.8 |
| 20 [5, 30] | Ending 13 | 0.09436 ± 0.00779 | 50.5 ± 6.7 |
| 21 [5, 31] | Running 02 | 0.09427 ± 0.00806 | 50.3 ± 6.7 |
| 22 [7, 32] | Running 01 | 0.09401 ± 0.00822 | 49.1 ± 7.1 |
| 23 [8, 32] | Ending 12 | 0.09398 ± 0.00908 | 49.5 ± 5.6 |
| 24 [9, 32] | Running 08 | 0.09397 ± 0.00754 | 52.4 ± 5.7 |
| 25 [9, 32] | Running 03 | 0.09395 ± 0.00834 | 49.0 ± 7.0 |
| 26 [10, 32] | Ending 04 | 0.09385 ± 0.00871 | 46.6 ± 6.6 |
| 27 [9, 32] | Ending 03 | 0.09379 ± 0.00793 | 50.6 ± 6.3 |
| 28 [12, 32] | Ending 02 | 0.09366 ± 0.00880 | 49.4 ± 6.6 |
| 29 [13, 32] | Running 16 | 0.09364 ± 0.00794 | 49.3 ± 6.7 |
| 30 [11, 32] | Ending 05 | 0.09360 ± 0.00867 | 49.7 ± 7.2 |
| 31 [12, 32] | Running 04 | 0.09356 ± 0.00889 | 47.3 ± 7.5 |
| 32 [14, 32] | Ending 08 | 0.09343 ± 0.00791 | 52.8 ± 6.8 |

### Connect Four

| Rank [95% range] | Reward | Student prize ± spread | Win–loss ordering (%) ± spread |
|---|---|---|---|
| 1 [1, 4] | Winning | 0.02545 ± 0.00561 | 100.0 ± 0.0 |
| 2 [1, 24] | Ending 13 | 0.02357 ± 0.00647 | 50.1 ± 6.9 |
| 3 [2, 21] | Ending 14 | 0.02348 ± 0.00573 | 49.7 ± 5.6 |
| 4 [1, 25] | Ending 04 | 0.02344 ± 0.00641 | 49.0 ± 4.6 |
| 5 [2, 26] | Running 11 | 0.02342 ± 0.00660 | 50.5 ± 6.2 |
| 6 [2, 25] | Ending 05 | 0.02338 ± 0.00659 | 49.4 ± 7.0 |
| 7 [2, 24] | Ending 06 | 0.02338 ± 0.00579 | 49.5 ± 5.3 |
| 8 [2, 26] | Ending 10 | 0.02326 ± 0.00488 | 49.1 ± 6.3 |
| 9 [2, 27] | Running 09 | 0.02314 ± 0.00562 | 50.6 ± 5.5 |
| 10 [2, 27] | Running 12 | 0.02303 ± 0.00623 | 50.0 ± 6.7 |
| 11 [2, 30] | Running 07 | 0.02290 ± 0.00642 | 50.0 ± 6.2 |
| 12 [3, 29] | Ending 01 | 0.02285 ± 0.00546 | 51.6 ± 5.5 |
| 13 [3, 30] | Running 03 | 0.02275 ± 0.00654 | 50.0 ± 6.4 |
| 14 [4, 29] | Running 08 | 0.02273 ± 0.00597 | 50.7 ± 5.2 |
| 15 [3, 30] | Running 05 | 0.02271 ± 0.00620 | 49.1 ± 5.7 |
| 16 [3, 30] | Ending 09 | 0.02269 ± 0.00613 | 49.0 ± 6.2 |
| 17 [3, 30] | Ending 03 | 0.02263 ± 0.00604 | 50.3 ± 5.8 |
| 18 [5, 29] | Ending 11 | 0.02261 ± 0.00457 | 49.7 ± 7.0 |
| 19 [4, 30] | Running 04 | 0.02260 ± 0.00640 | 49.5 ± 5.4 |
| 20 [6, 29] | Ending 07 | 0.02254 ± 0.00460 | 50.4 ± 6.0 |
| 21 [4, 31] | Ending 15 | 0.02248 ± 0.00566 | 51.2 ± 6.4 |
| 22 [5, 31] | Ending 02 | 0.02246 ± 0.00621 | 51.3 ± 6.7 |
| 23 [4, 31] | Ending 12 | 0.02246 ± 0.00585 | 49.5 ± 6.1 |
| 24 [5, 31] | Running 10 | 0.02236 ± 0.00535 | 49.2 ± 6.1 |
| 25 [6, 31] | Running 14 | 0.02230 ± 0.00573 | 49.9 ± 6.6 |
| 26 [5, 31] | Running 13 | 0.02226 ± 0.00624 | 50.5 ± 6.2 |
| 27 [8, 31] | Running 15 | 0.02212 ± 0.00650 | 51.8 ± 5.5 |
| 28 [6, 32] | Running 06 | 0.02195 ± 0.00621 | 50.4 ± 5.5 |
| 29 [10, 32] | Ending 08 | 0.02186 ± 0.00613 | 51.1 ± 6.1 |
| 30 [11, 32] | Running 16 | 0.02160 ± 0.00628 | 50.8 ± 6.8 |
| 31 [16, 32] | Running 02 | 0.02138 ± 0.00566 | 50.3 ± 6.7 |
| 32 [22, 32] | Running 01 | 0.02112 ± 0.00604 | 50.2 ± 6.1 |

### 4×4 Reversi

| Rank [95% range] | Reward | Student prize ± spread | Win–loss ordering (%) ± spread |
|---|---|---|---|
| 1 [1, 14] | Winning | 0.04154 ± 0.02063 | 100.0 ± 0.0 |
| 2 [1, 18] | Ending 03 | 0.04135 ± 0.02075 | 48.0 ± 6.4 |
| 3 [1, 22] | Ending 02 | 0.04084 ± 0.02061 | 50.8 ± 7.1 |
| 4 [1, 21] | Running 07 | 0.04073 ± 0.02203 | 49.8 ± 7.7 |
| 5 [1, 22] | Running 15 | 0.04073 ± 0.02009 | 52.0 ± 7.5 |
| 6 [1, 24] | Ending 11 | 0.04070 ± 0.02118 | 51.5 ± 8.1 |
| 7 [1, 24] | Ending 04 | 0.04053 ± 0.02070 | 52.3 ± 6.9 |
| 8 [1, 24] | Ending 10 | 0.04052 ± 0.02050 | 48.6 ± 7.7 |
| 9 [1, 23] | Running 11 | 0.04050 ± 0.02124 | 51.8 ± 6.6 |
| 10 [1, 25] | Ending 05 | 0.04042 ± 0.01917 | 51.6 ± 6.9 |
| 11 [1, 26] | Running 09 | 0.04040 ± 0.01919 | 50.1 ± 6.6 |
| 12 [1, 26] | Running 06 | 0.04014 ± 0.02054 | 51.5 ± 5.6 |
| 13 [2, 27] | Running 03 | 0.04001 ± 0.02135 | 50.8 ± 6.8 |
| 14 [3, 27] | Ending 14 | 0.03985 ± 0.02054 | 50.6 ± 5.7 |
| 15 [5, 28] | Ending 09 | 0.03953 ± 0.02032 | 49.0 ± 6.5 |
| 16 [2, 31] | Ending 06 | 0.03949 ± 0.02106 | 49.1 ± 7.5 |
| 17 [4, 31] | Running 12 | 0.03935 ± 0.01968 | 47.9 ± 6.4 |
| 18 [4, 31] | Ending 12 | 0.03928 ± 0.02037 | 52.0 ± 6.3 |
| 19 [4, 31] | Ending 07 | 0.03916 ± 0.02219 | 52.8 ± 6.5 |
| 20 [7, 30] | Ending 01 | 0.03904 ± 0.01870 | 52.2 ± 6.5 |
| 21 [7, 31] | Running 02 | 0.03900 ± 0.02024 | 52.7 ± 6.1 |
| 22 [5, 32] | Running 16 | 0.03895 ± 0.02230 | 48.4 ± 7.1 |
| 23 [10, 32] | Ending 13 | 0.03854 ± 0.02031 | 52.4 ± 6.1 |
| 24 [8, 32] | Running 04 | 0.03850 ± 0.02229 | 51.4 ± 6.9 |
| 25 [12, 32] | Running 08 | 0.03841 ± 0.02249 | 50.2 ± 6.3 |
| 26 [9, 32] | Running 01 | 0.03831 ± 0.02142 | 51.9 ± 6.9 |
| 27 [13, 32] | Ending 08 | 0.03830 ± 0.02114 | 50.6 ± 7.1 |
| 28 [11, 32] | Running 13 | 0.03828 ± 0.02071 | 51.9 ± 6.0 |
| 29 [11, 32] | Running 10 | 0.03828 ± 0.01989 | 50.5 ± 7.0 |
| 30 [9, 32] | Running 05 | 0.03820 ± 0.02119 | 49.5 ± 6.4 |
| 31 [11, 32] | Running 14 | 0.03810 ± 0.01995 | 47.7 ± 6.8 |
| 32 [15, 32] | Ending 15 | 0.03776 ± 0.01933 | 49.4 ± 5.4 |

## Scope and reproduction

The fixed random competitors put winning first by mean student prize in every game on the original later goals. A single fresh run was less predictable, particularly in Reversi. When the students themselves faced independent arbitrary rewards, winning ranked 10th, 22nd and 26th respectively and all three mean differences from the random teachers had 95% intervals spanning zero. This supports an advantage for the particular collection of later goals used in Phase IX. Winning’s broader rank depends on the distribution used to sample possible rewards.

Some arbitrary scoring rules were difficult to learn from 1,024 boards. In Connect Four, original players pursuing random ending prizes improved their own expected payment over uniform play by only 0.0046 ± 0.0223 on the sampled starts. Running-prize players gained 0.0012 ± 0.0200. These comparisons include what the original can learn under its fixed training budget as well as what a later student can reuse.

The experiment estimates placement within two specified distributions of board rewards. A random assignment to every board favors unrelated payments on nearby positions. Other ways to sample rewards can favor symmetry, board patterns, opponents, history or a different time horizon. The original rank and the control rank concern the same three games, this learner, and this opponent. Each game's redrawn comparison used 1,488 distinct teaching maps. Reward draws and board collections varied together in this comparison. A single-run placement also includes network and game variation. [Earlier ranked rewards beside their similarity](../phase_ix_extension/summary/rank_and_similarity.md)

From the repository root with the Phase IX dependencies installed on Linux or WSL, run the following commands in order. The first two generate the pilot and its confirmation allocation. Confirmation refits the teachers, then fits and plays the students. The summary reads saved records without refitting.

```sh
python scripts/ix_random_control.py pilot
python scripts/ix_random_control.py allocate
python scripts/ix_random_control.py confirm
python scripts/ix_random_summary.py
```

Each game/group record stores both sets of map seeds, the independent later-job seeds for confirmation, evaluation boards, seats and opponent seeds, the original and uniform players' single-game returns, fitting losses, and the student results for each teacher and later job. Student result columns are mean prize, win rate, draw rate, loss rate and mean remaining turns over the 96 held starts. Confirmation group 100 retains all teacher and student networks for both panels. In each example directory, load the original with `phase_ix_fit.restore` on `single.npz`. In `students.npz`, select the teacher index in `first`, apply its affine map and a rectifier, then select teacher and later goal in `final` (historical jobs) or `random_final` (random jobs). The last input column of each layer is its bias. Run `python scripts/ix_random_replay.py` to reload all examples, replay them on their archived starts, and verify their results. [Group records](records) · [Fitted examples](examples) · [Comparison with the archived winning player](historical_check.json)
