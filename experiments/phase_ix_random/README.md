# Winning against 31 randomly assigned teaching rewards

A teaching reward pays the first player. Its student uses the teacher’s frozen first hidden layer and 128 example boards to learn a later goal. Teaching rank orders the mean prize students earned across 44 equally weighted later goals, including ordinary winning. Each of 272 independent confirmation groups tested each teacher on the same 96 withheld starts per later goal against an opponent choosing uniformly among legal moves. Both seats have equal weight. Individual group results average the actual payouts on those games. A disjoint pilot of five groups per game selected 48 initial confirmation groups. After examining those results, we fixed an independent replication using all 224 remaining historical groups. The main tables combine both studies so that every comparison uses the full 272 earlier repetitions. [Initial and independent replication results](replication.md) · [Study design and training procedure](DESIGN.md) · [Pilot and precision allocation](allocation.json)

Winning pays +1 for an ordinary win, zero for a draw and −1 for a loss. Each of 15 ending-only rewards assigns an arbitrary fixed number between −1 and +1 to every final position and seat. Each of 16 running rewards makes an independent assignment to every intermediate and final position and seat. It pays 0.6 times the intermediate prize, reduces the weight of each later payment by a factor of 0.8, and pays the ending prize at full remaining weight. On any prescribed path both families have mean zero and variance one third across random maps. Their expected payouts and their spread can change when a player chooses which path to follow. A fixed panel uses the same 31 maps across all groups. A redrawn panel uses 31 new maps in every group. The fixed and redrawn panels share boards, opponents, later jobs, and initial weights.

## Where did winning rank?

Rank 1 has the largest mean student prize. The central 95% rank range resamples the independent groups together for all teachers 10,000 times. The historical column reranks the 32 earlier, mostly hand-designed teachers on these same confirmation groups. The redrawn column measures the percentage of the 31 random teachers that winning outscored within a single run, counting ties as half. Its 95% interval covers the average across new groups of maps and fits. These two rankings average over different sources of variation.

| Game | Historical rank / 32 | Fixed random panel rank / 32 [95% range] | Winning’s mean prize ± spread | Redrawn random teachers outscored, mean % ± spread [95% interval] |
|---|---|---|---|---|
| Tic-tac-toe | 1 | 1 [1, 1] | 0.09973 ± 0.00906 | 77.3 ± 23.9 [74.5, 80.2] |
| Connect Four | 2 | 1 [1, 1] | 0.02597 ± 0.00601 | 66.2 ± 27.9 [62.9, 69.6] |
| 4×4 Reversi | 18 | 1 [1, 8] | 0.04037 ± 0.02077 | 55.0 ± 28.3 [51.6, 58.4] |

Each dot in the figure marks winning’s rank among 32 teachers. The bars show how far that rank moved across resamples. The first two rows of each panel use identical later goals and change the other 31 teachers. The third row changes the students to independent random goals.

![Winning’s teaching rank under three choices of teaching and later rewards](teaching_rank.png)

## Where is winning in the distribution of random rewards?

Here each of the fixed 31 maps contributes one observation. We average student prize across all 272 groups for each map, then count how many maps winning strictly outscored. To estimate placement among other possible maps, hold those 272 sets of boards, network starts, opponents and student jobs fixed. Take a new teacher from the ending family with probability 15/31 and from the running family with probability 16/31. The last column estimates the percentage of such teachers that winning would outscore. Its conservative 95% interval combines two exact 97.5% binomial intervals with those family weights. This covers uncertainty from sampling just 31 maps, including cases where all sampled maps fall below winning. The earlier rank ranges instead vary the experimental groups. [Counts, intervals and tests against 50% within each family](distribution_placement.tsv)

| Game | Ending maps outscored | Running maps outscored | Estimated random maps outscored [95% interval] |
|---|---|---|---|
| Tic-tac-toe | 15 / 15 | 16 / 16 | 100.0% [75.4, 100.0] |
| Connect Four | 15 / 15 | 16 / 16 | 100.0% [75.4, 100.0] |
| 4×4 Reversi | 15 / 15 | 16 / 16 | 100.0% [75.4, 100.0] |

## How large was the advantage?

These six planned comparisons subtract the average student prize for one redrawn family from the winning teacher’s student prize in each matched group. Values are group means ± sample standard deviations. A 95% confidence interval estimates the mean paired difference. The two-sided p-value measures extremeness under a zero-mean reference, and Holm adjustment accounts for all six comparisons. [Numerical comparisons on every target set](paired_comparisons.tsv)

| Game | Random teaching family | Winning prize | Random prize | Winning minus random [95% interval] | p / adjusted p |
|---|---|---|---|---|---|
| Tic-tac-toe | ending | 0.09973 ± 0.00906 | 0.09481 ± 0.00827 | 0.00492 ± 0.00501 [0.00432, 0.00552] | 9.46e-42 / 4.73e-41 |
| Tic-tac-toe | running | 0.09973 ± 0.00906 | 0.09462 ± 0.00820 | 0.00511 ± 0.00491 [0.00452, 0.00570] | 3.56e-45 / 2.14e-44 |
| Connect Four | ending | 0.02597 ± 0.00601 | 0.02314 ± 0.00367 | 0.00283 ± 0.00524 [0.00221, 0.00346] | 7.74e-17 / 2.32e-16 |
| Connect Four | running | 0.02597 ± 0.00601 | 0.02245 ± 0.00366 | 0.00352 ± 0.00527 [0.00289, 0.00415] | 1.37e-23 / 5.48e-23 |
| 4×4 Reversi | ending | 0.04037 ± 0.02077 | 0.03939 ± 0.01963 | 0.00098 ± 0.00671 [0.00018, 0.00178] | 0.0166 / 0.0166 |
| 4×4 Reversi | running | 0.04037 ± 0.02077 | 0.03917 ± 0.01983 | 0.00120 ± 0.00661 [0.00041, 0.00199] | 0.00296 / 0.00592 |

Across the same 272 groups, winning ranked first, second and eighteenth among the historical rewards in the three games. Replaying winning on these groups reproduced every archived mean student prize for all 44 jobs. The table below measures how much the fraction of teachers winning outscored changed when replacing the original competitors with newly drawn random teachers. It also compares the student prizes earned from random running and ending-only teachers directly. These are paired results on the original 44 student jobs. Holm adjustment covers twelve follow-up contrasts across games, including comparisons against the median random teacher and the 50% placement reference. [All twelve estimates and p-values](panel_and_timing.tsv)

| Game | Change in teachers outscored, percentage points ± spread [95% interval] | Adjusted p | Running minus ending-only teacher, prize ± spread [95% interval] | Adjusted p |
|---|---|---|---|---|
| Tic-tac-toe | 8.8 ± 11.1 [7.4, 10.1] | 2.3e-29 | -0.00019 ± 0.00175 [-0.00040, 0.00002] | 0.148 |
| Connect Four | 6.2 ± 10.9 [4.9, 7.5] | 3.06e-17 | -0.00069 ± 0.00178 [-0.00090, -0.00048] | 5.04e-09 |
| 4×4 Reversi | 5.2 ± 13.6 [3.6, 6.8] | 6.57e-09 | -0.00022 ± 0.00242 [-0.00051, 0.00007] | 0.148 |

## What changed when later goals changed?

The other 43 remove winning from every teacher’s later goals. The fresh 12 are the extension’s two newly drawn jobs in each of six families of objectives. The random 31 are independently assigned ending and running rewards from a third set of seeds, shared across teachers. Separate averages give equal weight to each of these 31 jobs, to only the 15 ending jobs or to only the 16 running jobs. [Every fixed-panel rank and paired score difference](fixed_ranks.tsv) · [Placement in individual training runs](within_run_placement.tsv)

| Game | Later goals | Winning rank / 32 [95% range] | Winning minus all redrawn teachers, prize ± spread [95% interval] | Adjusted p |
|---|---|---|---|---|
| Tic-tac-toe | original 44 | 1 [1, 1] | 0.00502 ± 0.00488 [0.00443, 0.00560] | 1.89e-42 |
| Tic-tac-toe | other 43 | 1 [1, 1] | 0.00383 ± 0.00439 [0.00330, 0.00435] | 3.29e-33 |
| Tic-tac-toe | fresh 12 | 1 [1, 1] | 0.00225 ± 0.00648 [0.00148, 0.00302] | 2.16e-06 |
| Tic-tac-toe | random 31 | 18 [4, 30] | 0.00001 ± 0.00746 [-0.00088, 0.00090] | 1 |
| Tic-tac-toe | random ending 15 | 11 [2, 28] | 0.00057 ± 0.01114 [-0.00076, 0.00190] | 1 |
| Tic-tac-toe | random running 16 | 22 [7, 30] | -0.00051 ± 0.00965 [-0.00166, 0.00064] | 1 |
| Connect Four | original 44 | 1 [1, 1] | 0.00319 ± 0.00518 [0.00257, 0.00381] | 9.15e-19 |
| Connect Four | other 43 | 1 [1, 1] | 0.00230 ± 0.00452 [0.00176, 0.00283] | 2.69e-13 |
| Connect Four | fresh 12 | 1 [1, 3] | 0.00172 ± 0.00722 [0.00086, 0.00259] | 0.0077 |
| Connect Four | random 31 | 29 [9, 32] | -0.00095 ± 0.01019 [-0.00217, 0.00026] | 1 |
| Connect Four | random ending 15 | 13 [2, 30] | -0.00006 ± 0.01493 [-0.00184, 0.00173] | 1 |
| Connect Four | random running 16 | 32 [15, 32] | -0.00179 ± 0.01335 [-0.00339, -0.00020] | 1 |
| 4×4 Reversi | original 44 | 1 [1, 8] | 0.00110 ± 0.00655 [0.00031, 0.00188] | 0.392 |
| 4×4 Reversi | other 43 | 1 [1, 8] | 0.00104 ± 0.00632 [0.00029, 0.00180] | 0.427 |
| 4×4 Reversi | fresh 12 | 2 [1, 21] | 0.00067 ± 0.00815 [-0.00030, 0.00164] | 1 |
| 4×4 Reversi | random 31 | 22 [4, 31] | 0.00004 ± 0.00578 [-0.00065, 0.00073] | 1 |
| 4×4 Reversi | random ending 15 | 30 [13, 32] | -0.00067 ± 0.00921 [-0.00177, 0.00043] | 1 |
| 4×4 Reversi | random running 16 | 7 [1, 25] | 0.00070 ± 0.00854 [-0.00032, 0.00172] | 1 |

## What did the originals learn?

Win–loss ordering compares prizes on uniform-versus-uniform games, pairing a won game with a lost one within the same seat and group and giving half credit for equal prizes. Own-prize gain measures what the trained teacher earned above uniformly random moves on matched starts and opponents, in the teacher’s own prize units. An original chooses its legal action with the greatest predicted prize, breaking ties by the lowest move index. These measurements average the newly drawn teachers within each family and then across groups. The fitting loss is mean squared prediction error in simulated action-prize units squared, weighted equally per board and equally per legal move within that board. [Repetition spreads and intervals](source_diagnostics.tsv)

| Game | Teaching family | Win–loss ordering (%) | Trained ordinary win rate (%) | Own-prize gain over uniform | Training error | Withheld error |
|---|---|---|---|---|---|---|
| Tic-tac-toe | winning | 100.0 ± 0.0 | 78.4 ± 4.7 | 0.6285 ± 0.0922 | 0.0706 ± 0.0054 | 0.2892 ± 0.0271 |
| Tic-tac-toe | ending | 50.2 ± 2.0 | 43.4 ± 3.4 | 0.1712 ± 0.0219 | 0.0458 ± 0.0023 | 0.2110 ± 0.0129 |
| Tic-tac-toe | running | 50.0 ± 1.8 | 44.2 ± 3.3 | 0.0875 ± 0.0190 | 0.0752 ± 0.0033 | 0.3431 ± 0.0105 |
| Connect Four | winning | 100.0 ± 0.0 | 73.4 ± 4.6 | 0.4132 ± 0.1283 | 0.0516 ± 0.0041 | 0.3005 ± 0.0386 |
| Connect Four | ending | 50.1 ± 1.5 | 54.0 ± 3.0 | 0.0048 ± 0.0211 | 0.0254 ± 0.0018 | 0.1426 ± 0.0120 |
| Connect Four | running | 50.0 ± 1.5 | 53.7 ± 2.8 | 0.0047 ± 0.0199 | 0.0751 ± 0.0037 | 0.3380 ± 0.0100 |
| 4×4 Reversi | winning | 100.0 ± 0.0 | 54.2 ± 5.0 | 0.1518 ± 0.0786 | 0.0389 ± 0.0050 | 0.4458 ± 0.0694 |
| 4×4 Reversi | ending | 49.9 ± 1.8 | 46.9 ± 4.1 | 0.0311 ± 0.0155 | 0.0147 ± 0.0012 | 0.3369 ± 0.0170 |
| 4×4 Reversi | running | 50.0 ± 1.8 | 46.8 ± 4.1 | 0.0284 ± 0.0151 | 0.0238 ± 0.0019 | 0.4788 ± 0.0138 |

## Full ranking for each fixed panel

Ending 01–15 and Running 01–16 identify individual independently drawn maps, fixed across repeats within each game. The percentage column scores the ordering of wins over losses on identical uniform plays. All scores below use the 44 historical later jobs. Intervals and adjusted p-values for the paired prize differences are in the numerical file. [All ranking comparisons](fixed_ranks.tsv)

### Tic-tac-toe

| Rank [95% range] | Reward | Student prize ± spread | Win–loss ordering (%) ± spread |
|---|---|---|---|
| 1 [1, 1] | Winning | 0.09973 ± 0.00906 | 100.0 ± 0.0 |
| 2 [2, 14] | Ending 07 | 0.09539 ± 0.00932 | 46.3 ± 7.5 |
| 3 [2, 18] | Ending 06 | 0.09528 ± 0.00935 | 51.4 ± 7.1 |
| 4 [2, 20] | Ending 08 | 0.09519 ± 0.00921 | 54.5 ± 6.8 |
| 5 [2, 24] | Running 12 | 0.09505 ± 0.00947 | 51.6 ± 7.2 |
| 6 [2, 25] | Ending 13 | 0.09502 ± 0.00928 | 50.5 ± 7.2 |
| 7 [2, 25] | Running 14 | 0.09498 ± 0.00949 | 50.3 ± 7.3 |
| 8 [2, 27] | Ending 03 | 0.09496 ± 0.00983 | 50.1 ± 7.1 |
| 9 [2, 27] | Ending 14 | 0.09495 ± 0.00967 | 48.9 ± 7.1 |
| 10 [2, 27] | Ending 09 | 0.09494 ± 0.00939 | 51.4 ± 7.3 |
| 11 [3, 27] | Running 04 | 0.09493 ± 0.00948 | 48.5 ± 6.7 |
| 12 [3, 27] | Running 06 | 0.09487 ± 0.00934 | 51.5 ± 6.7 |
| 13 [3, 29] | Ending 11 | 0.09482 ± 0.00978 | 46.3 ± 7.2 |
| 14 [3, 29] | Ending 15 | 0.09482 ± 0.00973 | 52.2 ± 7.5 |
| 15 [3, 29] | Running 11 | 0.09482 ± 0.00935 | 51.8 ± 7.5 |
| 16 [3, 29] | Ending 01 | 0.09480 ± 0.00937 | 49.0 ± 6.7 |
| 17 [4, 30] | Running 13 | 0.09477 ± 0.00929 | 48.9 ± 7.2 |
| 18 [5, 30] | Ending 12 | 0.09473 ± 0.00940 | 48.5 ± 6.5 |
| 19 [5, 30] | Running 15 | 0.09471 ± 0.00961 | 48.9 ± 7.0 |
| 20 [6, 30] | Running 16 | 0.09468 ± 0.00930 | 50.1 ± 7.0 |
| 21 [6, 31] | Ending 02 | 0.09467 ± 0.00963 | 48.7 ± 7.3 |
| 22 [6, 31] | Running 08 | 0.09462 ± 0.00947 | 51.1 ± 6.5 |
| 23 [6, 31] | Ending 05 | 0.09460 ± 0.00953 | 50.5 ± 6.8 |
| 24 [6, 31] | Running 10 | 0.09459 ± 0.00900 | 52.0 ± 7.2 |
| 25 [6, 31] | Ending 10 | 0.09457 ± 0.00906 | 49.6 ± 7.2 |
| 26 [8, 32] | Running 05 | 0.09452 ± 0.00888 | 48.7 ± 7.0 |
| 27 [8, 32] | Ending 04 | 0.09451 ± 0.00939 | 45.8 ± 6.6 |
| 28 [10, 32] | Running 02 | 0.09441 ± 0.00863 | 49.1 ± 6.9 |
| 29 [13, 32] | Running 01 | 0.09434 ± 0.00922 | 49.5 ± 7.2 |
| 30 [15, 32] | Running 07 | 0.09426 ± 0.00942 | 48.7 ± 6.8 |
| 31 [16, 32] | Running 09 | 0.09421 ± 0.00961 | 50.7 ± 7.4 |
| 32 [20, 32] | Running 03 | 0.09408 ± 0.00984 | 50.1 ± 7.2 |

### Connect Four

| Rank [95% range] | Reward | Student prize ± spread | Win–loss ordering (%) ± spread |
|---|---|---|---|
| 1 [1, 1] | Winning | 0.02597 ± 0.00601 | 100.0 ± 0.0 |
| 2 [2, 8] | Ending 05 | 0.02383 ± 0.00641 | 49.6 ± 5.9 |
| 3 [2, 14] | Ending 07 | 0.02347 ± 0.00569 | 50.1 ± 6.1 |
| 4 [2, 22] | Ending 14 | 0.02327 ± 0.00614 | 49.8 ± 6.2 |
| 5 [2, 23] | Ending 12 | 0.02323 ± 0.00604 | 49.8 ± 5.7 |
| 6 [2, 25] | Ending 02 | 0.02318 ± 0.00611 | 50.5 ± 6.3 |
| 7 [3, 27] | Ending 13 | 0.02313 ± 0.00615 | 50.1 ± 6.3 |
| 8 [3, 27] | Ending 09 | 0.02307 ± 0.00590 | 49.7 ± 6.0 |
| 9 [3, 27] | Running 07 | 0.02306 ± 0.00625 | 49.4 ± 6.0 |
| 10 [3, 27] | Running 13 | 0.02302 ± 0.00598 | 50.4 ± 5.9 |
| 11 [3, 28] | Ending 04 | 0.02300 ± 0.00596 | 50.1 ± 5.8 |
| 12 [4, 28] | Ending 06 | 0.02299 ± 0.00598 | 50.2 ± 6.1 |
| 13 [4, 28] | Ending 03 | 0.02298 ± 0.00612 | 50.3 ± 5.8 |
| 14 [3, 29] | Ending 15 | 0.02295 ± 0.00576 | 50.3 ± 6.1 |
| 15 [4, 29] | Ending 01 | 0.02292 ± 0.00607 | 50.1 ± 6.2 |
| 16 [4, 29] | Ending 10 | 0.02290 ± 0.00582 | 49.7 ± 6.1 |
| 17 [5, 30] | Ending 11 | 0.02288 ± 0.00598 | 49.8 ± 6.6 |
| 18 [5, 30] | Running 09 | 0.02285 ± 0.00604 | 50.2 ± 6.1 |
| 19 [5, 30] | Running 04 | 0.02283 ± 0.00642 | 49.9 ± 6.1 |
| 20 [5, 30] | Running 08 | 0.02281 ± 0.00567 | 50.3 ± 6.3 |
| 21 [6, 30] | Running 10 | 0.02280 ± 0.00572 | 50.3 ± 6.1 |
| 22 [5, 31] | Running 03 | 0.02278 ± 0.00607 | 49.5 ± 6.5 |
| 23 [6, 30] | Running 14 | 0.02278 ± 0.00590 | 49.9 ± 6.3 |
| 24 [7, 32] | Running 05 | 0.02265 ± 0.00603 | 49.5 ± 6.0 |
| 25 [7, 32] | Running 06 | 0.02263 ± 0.00650 | 50.4 ± 5.8 |
| 26 [10, 32] | Ending 08 | 0.02258 ± 0.00571 | 50.5 ± 6.4 |
| 27 [10, 32] | Running 11 | 0.02257 ± 0.00563 | 50.7 ± 5.9 |
| 28 [9, 32] | Running 16 | 0.02255 ± 0.00620 | 50.6 ± 6.1 |
| 29 [11, 32] | Running 15 | 0.02252 ± 0.00629 | 50.6 ± 6.3 |
| 30 [13, 32] | Running 02 | 0.02242 ± 0.00645 | 50.2 ± 6.2 |
| 31 [15, 32] | Running 12 | 0.02235 ± 0.00622 | 50.4 ± 6.0 |
| 32 [21, 32] | Running 01 | 0.02214 ± 0.00627 | 49.4 ± 6.3 |

### 4×4 Reversi

| Rank [95% range] | Reward | Student prize ± spread | Win–loss ordering (%) ± spread |
|---|---|---|---|
| 1 [1, 8] | Winning | 0.04037 ± 0.02077 | 100.0 ± 0.0 |
| 2 [1, 14] | Ending 07 | 0.04006 ± 0.02113 | 53.8 ± 7.2 |
| 3 [1, 17] | Running 15 | 0.03998 ± 0.02073 | 51.6 ± 6.7 |
| 4 [1, 18] | Ending 05 | 0.03989 ± 0.02072 | 51.1 ± 6.7 |
| 5 [1, 22] | Ending 14 | 0.03969 ± 0.02049 | 50.2 ± 6.7 |
| 6 [1, 22] | Ending 12 | 0.03968 ± 0.02101 | 51.3 ± 6.9 |
| 7 [2, 23] | Ending 09 | 0.03956 ± 0.02094 | 48.6 ± 6.5 |
| 8 [2, 26] | Ending 06 | 0.03948 ± 0.02095 | 48.8 ± 6.9 |
| 9 [2, 26] | Running 07 | 0.03944 ± 0.02038 | 49.8 ± 6.8 |
| 10 [3, 26] | Running 11 | 0.03933 ± 0.02069 | 50.9 ± 6.2 |
| 11 [3, 29] | Running 06 | 0.03924 ± 0.02101 | 51.2 ± 6.2 |
| 12 [4, 29] | Running 03 | 0.03920 ± 0.02032 | 51.8 ± 6.3 |
| 13 [4, 30] | Running 02 | 0.03916 ± 0.02072 | 52.5 ± 6.8 |
| 14 [4, 30] | Running 12 | 0.03916 ± 0.02060 | 48.4 ± 7.1 |
| 15 [4, 30] | Ending 15 | 0.03910 ± 0.02062 | 49.8 ± 7.2 |
| 16 [5, 30] | Running 08 | 0.03909 ± 0.02104 | 49.7 ± 6.7 |
| 17 [5, 30] | Ending 01 | 0.03907 ± 0.02051 | 52.5 ± 7.1 |
| 18 [5, 31] | Ending 11 | 0.03902 ± 0.02146 | 51.5 ± 7.0 |
| 19 [6, 30] | Running 09 | 0.03901 ± 0.02024 | 50.1 ± 6.6 |
| 20 [6, 31] | Ending 13 | 0.03899 ± 0.02089 | 52.8 ± 6.6 |
| 21 [6, 31] | Ending 04 | 0.03897 ± 0.02154 | 52.7 ± 6.3 |
| 22 [5, 31] | Running 01 | 0.03895 ± 0.02100 | 50.1 ± 6.3 |
| 23 [6, 31] | Running 16 | 0.03892 ± 0.02121 | 49.2 ± 6.6 |
| 24 [6, 32] | Ending 02 | 0.03887 ± 0.02109 | 50.1 ± 6.9 |
| 25 [8, 31] | Ending 10 | 0.03884 ± 0.02073 | 49.3 ± 6.8 |
| 26 [7, 32] | Running 04 | 0.03883 ± 0.02050 | 51.2 ± 7.2 |
| 27 [8, 32] | Ending 03 | 0.03878 ± 0.02078 | 49.7 ± 6.8 |
| 28 [9, 32] | Running 14 | 0.03872 ± 0.02113 | 48.5 ± 6.5 |
| 29 [10, 32] | Running 10 | 0.03865 ± 0.02040 | 49.9 ± 6.3 |
| 30 [14, 32] | Running 05 | 0.03840 ± 0.02144 | 49.8 ± 6.3 |
| 31 [14, 32] | Ending 08 | 0.03840 ± 0.02005 | 50.0 ± 7.2 |
| 32 [21, 32] | Running 13 | 0.03815 ± 0.02078 | 52.0 ± 7.0 |

## Scope and reproduction

Reversi illustrates the difference between a high rank and a large advantage. The winning teacher beat every fixed random map on the pooled mean, including the second-place ending-only map by 0.00031 ± 0.00941 prize units (paired 95% interval −0.00082 to +0.00143, adjusted p = 1). In the independent replication alone it ranked second. In individual runs with fresh maps, it outscored 55.0 ± 28.3% of the random teachers. Compared with the original hand-selected set on exactly the same runs, its share of competitors outscored increased by 5.2 ± 13.6 percentage points (95% interval 3.6 to 6.8).

For tic-tac-toe, Connect Four and Reversi in order, winning’s teaching ranks on the original 44 later goals were 1, 1, 1. When the students themselves faced independent arbitrary rewards, the respective ranks were 18, 29, 22. Both the distribution of competing teaching rewards and the distribution of later goals affect the interpretation.

Some arbitrary scoring rules were difficult to learn from 1,024 boards. In Connect Four the original teachers’ gains in their own prize over uniform play were 0.0048 ± 0.0211 and 0.0047 ± 0.0199 for ending-only and running rewards. The teaching comparison includes what the original can learn under its fixed training budget as well as what a later student can reuse.

The experiment estimates placement within two specified distributions of board rewards. A random assignment to every board favors unrelated payments on nearby positions. Other ways to sample rewards can favor symmetry, board patterns, opponents, history or a different time horizon. The original rank and the control rank concern the same three games, this learner, and this opponent. Each game's redrawn comparison used 8,432 distinct teaching maps. Reward draws and board collections varied together in this comparison. A single-run placement also includes network and game variation. [Earlier ranked rewards beside their similarity](../phase_ix_extension/summary/rank_and_similarity.md)

From the repository root with the Phase IX dependencies installed on Linux or WSL, run the following commands in order. The first two generate the pilot and its confirmation allocation. Confirmation refits the teachers, then fits and plays the students. The summary reads saved records without refitting.

```sh
python scripts/ix_random_control.py pilot
python scripts/ix_random_control.py allocate
python scripts/ix_random_control.py confirm
python scripts/ix_random_control.py replicate
python scripts/ix_random_records.py
python scripts/ix_random_summary.py
python scripts/ix_random_figure.py
```

The first 48 and pilot groups have individual files. The 224 later groups are packaged in lossless 16-group ZIP archives which the summary reads directly. Each game/group record stores both sets of map seeds, the independent later-job seeds for confirmation, evaluation boards, seats and opponent seeds, the original and uniform players' single-game returns, fitting losses, and the student results for each teacher and later job. Student result columns are mean prize, win rate, draw rate, loss rate and mean remaining turns over the 96 held starts. Confirmation group 100 retains all teacher and student networks for both panels. In each example directory, load the original with `phase_ix_fit.restore` on `single.npz`. In `students.npz`, select the teacher index in `first`, apply its affine map and a rectifier, then select teacher and later goal in `final` (historical jobs) or `random_final` (random jobs). The last input column of each layer is its bias. Run `python scripts/ix_random_replay.py` to reload all examples, replay them on their archived starts, and verify their results. [Group records](records) · [Fitted examples](examples) · [Comparison with the archived winning player](historical_check.json)
