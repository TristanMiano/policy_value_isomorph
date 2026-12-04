# Which tic-tac-toe rewards taught later players useful distinctions?

A teacher is a network trained to play for one terminal prize. Its representation is the list of numbers it computes internally from a board. We froze those numbers' generating weights, gave a new player 128 examples scored for a different prize, then measured what that player actually earned against an opponent choosing uniformly among legal moves. Both seats count equally. The main comparison starts from previously withheld, nonempty positions with the evaluated player to move. The two seats, rewards and opponents stay matched when comparing teachers.

Winning rewards the ordinary game outcome. A mixed reward pays a weighted combination of features such as lines, game length and ownership of squares. The comparison player that learns from raw cells receives the board and the turn directly. Each weighted-sum reader chooses its highest-scoring legal move, taking the first in row order at a tie.

A point in the following advantage and regret tables is one percentage point of the declared two-unit prize range from −1 to +1. A difference of 0.5 points therefore means 0.010 more expected prize. Positive advantage favors the first method. Regret measures the payoff forgone relative to the best possible player against the same opponent. Smaller regret means better play. An entry written as mean ± SD [lower, upper] gives the average, the sample standard deviation (spread of independent repeats), and the individual 95% confidence interval for the mean.

**Winning had the highest average return among the 16 individual teaching rewards on the new prizes.** Its advantage over learning directly from raw board cells was +0.598 ± 0.262 [+0.504, +0.693]. The next two were mixture a and mixture c. Across the original, fixed rewards the development study selected winning. On the fresh prizes, the top two differed by +0.011 ± 0.081 [-0.018, +0.040]. The ranking answers a question about the specified mix of later uses.

**The winning teacher’s advantage changed from +0.598 ± 0.262 [+0.504, +0.693] in the second player to -0.198 ± 0.052 [-0.217, -0.180] in the third.** Both are relative to a raw-board ancestor given the same number of generations. The paired change was -0.797 ± 0.265 [-0.892, -0.701]. The signed ratio of the third advantage to the second was -33.2% (paired block-resampling interval [-39.9, -27.9]%). A negative ratio means the descendants of raw cells finished ahead. This is a ratio of two differences in payoff, without an interpretation as the fraction of board information retained.

## Rewards, players and repeats

Winning pays more for completing a line than the opponent, and losing reverses that score. Drawing pays one for a tie and zero otherwise. Avoiding a draw reverses the draw score. Long games reward later endings and short games reward earlier ones. Center ownership compares the two seats’ marks in the center, corner ownership averages the four corner marks, and weighted squares gives greater weight to later cells in row order. Open pairs count lines with two matching marks and an empty square. Adjacent pairs count edge-neighboring pairs of matching marks. Both use own minus opposing counts. Mixtures A–C independently weight these structured features. Random prizes A and B assign a fixed random payoff to each final board and seat. Exact formulas, scales and worked examples appear in the [reward registry](../REGISTRY.md).

There were 16 fixed rewards in six families. Each confirmation repeat added two independent new rewards in each of six families. Four families varied square ownership, open pairs, feature mixtures and random prizes. Two entirely reserved families scored the largest connected group of marks or matching marks opposite each other across the center. Primary fresh results give all six equal weight. The raw-board player sees the nine signed cells and turn. A shared teacher learns all 16 fixed prizes in the same network. The equal-label-budget version sees one reward label for each sampled board, just as a single teacher does.

The pilot used five independent groups. Confirmation used 32 new groups with two independent partitions of boards per group and two source initializations per partition (128 separately fitted combinations). Rotations and reflections of one board always belong to the same partition. Each group drew its own new rewards, for 384 fresh draws in total. All payoff expectations integrate over every legal reply of the uniform opponent for the given fitted player. Intervals measure variation across training, boards and fresh rewards. Games or individual moves within a group never count as independent groups. [Allocation fixed before confirmation](../CONFIRMATION.md)

## Four comparisons fixed before confirmation

The p-value measures how extreme the observed paired mean difference is under a zero-mean reference and a Student t model for independent group means. Holm’s adjustment accounts for examining all four primary differences. The second interval resamples whole groups and, inside them, paired new reward draws within each family. For the first comparison the 14 target rewards were fixed.

| Comparison | Mean ± SD [95% interval] | p | Holm p | Group-and-target 95% interval |
|---|---|---|---|---|
| winning − losing, 14 fixed rewards | -0.059 ± 0.115 [-0.101, -0.017] | 0.00691 | 0.00691 | Fixed rewards |
| winning − cells, fresh | +0.598 ± 0.262 [+0.504, +0.693] | 5.13e-14 | 1.54e-13 | +0.497, +0.696 |
| winning − equal-budget shared, fresh | +0.096 ± 0.108 [+0.057, +0.135] | 1.91e-05 | 3.82e-05 | +0.055, +0.139 |
| change in winning − cells, third generation | -0.797 ± 0.265 [-0.892, -0.701] | 2.92e-17 | 1.17e-16 | -0.896, -0.693 |

## What changed the ranking?

The fixed column excludes a teacher’s own reward and weights each remaining family equally. Entries from different rows can therefore average different targets. The fresh column compares every teacher on identical targets. Rank range gives the best and worst place among the 16 single-reward teachers in individual confirmation groups.

| Teaching reward or control | Fixed regret, mean ± SD | Fresh regret, mean ± SD | Fresh advantage over raw cells, mean ± SD [95% interval] | Observed rank |
|---|---|---|---|---|
| Winning | 7.50 ± 0.16 | 5.89 ± 0.17 | +0.598 ± 0.262 [+0.504, +0.693] | 1–8 |
| Mixture A | 7.74 ± 0.18 | 5.90 ± 0.16 | +0.587 ± 0.231 [+0.504, +0.670] | 1–8 |
| Mixture C | 7.81 ± 0.13 | 5.92 ± 0.16 | +0.573 ± 0.233 [+0.489, +0.657] | 1–9 |
| Weighted squares | 7.99 ± 0.15 | 5.96 ± 0.15 | +0.530 ± 0.220 [+0.451, +0.610] | 1–12 |
| Center ownership | 8.06 ± 0.15 | 5.96 ± 0.16 | +0.525 ± 0.240 [+0.439, +0.612] | 1–14 |
| Adjacent pairs | 7.97 ± 0.14 | 5.96 ± 0.16 | +0.524 ± 0.225 [+0.442, +0.605] | 2–14 |
| Corner ownership | 8.01 ± 0.14 | 5.97 ± 0.14 | +0.522 ± 0.217 [+0.444, +0.600] | 1–14 |
| Losing | 7.48 ± 0.17 | 5.97 ± 0.16 | +0.521 ± 0.236 [+0.436, +0.606] | 1–10 |
| Mixture B | 7.93 ± 0.15 | 6.03 ± 0.17 | +0.459 ± 0.210 [+0.383, +0.535] | 2–14 |
| Open pairs | 7.97 ± 0.12 | 6.06 ± 0.16 | +0.430 ± 0.243 [+0.342, +0.518] | 2–15 |
| Drawing | 8.36 ± 0.22 | 6.08 ± 0.15 | +0.406 ± 0.225 [+0.325, +0.487] | 6–15 |
| Random prize A | 8.16 ± 0.17 | 6.09 ± 0.16 | +0.396 ± 0.207 [+0.321, +0.471] | 8–16 |
| Short games | 8.00 ± 0.15 | 6.12 ± 0.16 | +0.366 ± 0.220 [+0.286, +0.445] | 4–16 |
| Random prize B | 8.12 ± 0.18 | 6.12 ± 0.16 | +0.364 ± 0.204 [+0.290, +0.437] | 5–16 |
| Avoiding a draw | 8.55 ± 0.19 | 6.13 ± 0.17 | +0.354 ± 0.190 [+0.285, +0.422] | 7–16 |
| Long games | 8.01 ± 0.18 | 6.14 ± 0.16 | +0.347 ± 0.222 [+0.267, +0.427] | 6–16 |
| Raw board | 10.76 ± 0.25 | 6.49 ± 0.29 | +0.000 ± 0.000 [+0.000, +0.000] | — |
| Legal moves only | 10.04 ± 0.31 | 5.69 ± 0.24 | +0.797 ± 0.146 [+0.744, +0.849] | — |
| Random 64-unit network | 8.30 ± 0.15 | 6.18 ± 0.17 | +0.310 ± 0.196 [+0.240, +0.381] | — |
| Reconstructing the board | 8.14 ± 0.14 | 6.07 ± 0.17 | +0.416 ± 0.212 [+0.340, +0.493] | — |
| Shared, 16 labels per board | 7.48 ± 0.16 | 5.89 ± 0.14 | +0.601 ± 0.236 [+0.516, +0.686] | — |
| Shared, one label per board | 7.82 ± 0.15 | 5.99 ± 0.15 | +0.502 ± 0.214 [+0.425, +0.580] | — |
| Shared, 16 labels and 16× updates | 7.35 ± 0.16 | 5.85 ± 0.14 | +0.640 ± 0.236 [+0.555, +0.725] | — |

The legal-moves-only player learns nine constant move scores, then chooses the highest legal one. The random network has the same hidden layers as a trained teacher but keeps its initial weights. Board reconstruction trains it to reproduce the ten inputs. The richer shared controls train on all 16 rewards for every sampled board, with either the same number of updates or 16 times as many.

The two leading fresh teachers were selected from the same results. Their two-sided comparison gives p = 0.448 and Holm-adjusted p = 1 across the 240 fixed and fresh teacher pairs. The family-specific rankings are descriptive, with individual paired intervals.

| What was supplied to the target player | Winning teacher minus this control | Holm p for five contrasts |
|---|---|---|
| Random 64-unit network | +0.288 ± 0.104 [+0.250, +0.326] | 1.48e-15 |
| Reconstructing the board | +0.182 ± 0.114 [+0.141, +0.223] | 1.37e-09 |
| Shared, 16 labels per board | -0.003 ± 0.088 [-0.034, +0.029] | 0.862 |
| Shared, one label per board | +0.096 ± 0.108 [+0.057, +0.135] | 5.73e-05 |
| Shared, 16 labels and 16× updates | -0.042 ± 0.112 [-0.082, -0.001] | 0.0874 |

![Transfer from each original reward to each fresh family](transfer.png)

| Target weighting | First on average | Second | First minus second, mean ± SD [95% interval] |
|---|---|---|---|
| all | Winning | Mixture A | +0.011 ± 0.081 [-0.018, +0.040] |
| familiar | Mixture A | Mixture C | +0.003 ± 0.094 [-0.030, +0.037] |
| reserved | Winning | Mixture A | +0.119 ± 0.076 [+0.092, +0.147] |
| without spatial | Winning | Mixture A | +0.051 ± 0.087 [+0.020, +0.082] |
| without pattern | Winning | Mixture A | +0.011 ± 0.098 [-0.024, +0.047] |
| without mixture | Mixture A | Winning | +0.010 ± 0.078 [-0.018, +0.039] |
| without prize | Winning | Mixture A | +0.035 ± 0.068 [+0.011, +0.060] |
| without connected | Mixture A | Mixture C | +0.007 ± 0.083 [-0.023, +0.037] |
| without opposite | Mixture A | Winning | +0.006 ± 0.097 [-0.029, +0.041] |

Rank correlation compares the ordering of teachers, with +1 for the same order and −1 for its reversal. The pilot order compared with individual confirmation orders gave +0.827 ± 0.073 [+0.800, +0.853] for fixed rewards and +0.656 ± 0.127 [+0.611, +0.702] for new rewards. In the 60 of 240 ordered distinct fixed-reward pairs with the least overlap of optimal move sets, teachers gained +3.241 ± 0.205 [+3.167, +3.315] over raw cells. In the 60 with the most overlap they gained +2.542 ± 0.195 [+2.472, +2.613]. ‘Overlap’ here counts boards on which the entire set of best moves was identical. The mean overlaps in these two groups were 11.4% and 36.2% of 4,520 decision boards. There were no distinct positive-affine or rotation-equivalent ordinary fixed prizes, so giving each equivalent objective one share reproduces the reported weights. Reversed rewards retain separate shares.

## What survives into the third player?

The second player learns one of three intermediate purposes from the original hidden activities. We freeze its new 32-number hidden layer. The third player sees only that layer and learns a fresh final prize. Each comparison with raw cells uses the same intermediate purpose, final prize, label budgets, starts and final decision rule. The table averages winning, owning the center and building open pairs as intermediate purposes. Each uses 128 labeled boards, as does the final learner.

| Original teaching signal | Second player advantage | Third player advantage |
|---|---|---|
| Winning | +0.598 ± 0.262 [+0.504, +0.693] | -0.198 ± 0.052 [-0.217, -0.180] |
| Losing | +0.521 ± 0.236 [+0.436, +0.606] | -0.242 ± 0.043 [-0.258, -0.226] |
| Long games | +0.347 ± 0.222 [+0.267, +0.427] | -0.335 ± 0.054 [-0.355, -0.316] |
| Weighted squares | +0.530 ± 0.220 [+0.451, +0.610] | -0.230 ± 0.055 [-0.250, -0.211] |
| Open pairs | +0.430 ± 0.243 [+0.342, +0.518] | -0.309 ± 0.065 [-0.332, -0.285] |
| Mixture C | +0.573 ± 0.233 [+0.489, +0.657] | -0.190 ± 0.054 [-0.210, -0.171] |
| Random prize A | +0.396 ± 0.207 [+0.321, +0.471] | -0.303 ± 0.055 [-0.323, -0.283] |
| Shared, one label per board | +0.502 ± 0.214 [+0.425, +0.580] | -0.256 ± 0.074 [-0.282, -0.229] |

![Two- and three-generation advantages with individual 95% intervals](generations.png)

| How the middle layer was trained | Winning ancestor advantage over matched raw ancestor |
|---|---|
| Winning | -0.166 ± 0.081 [-0.195, -0.136] |
| Owning the center | -0.215 ± 0.081 [-0.244, -0.186] |
| Building open pairs | -0.215 ± 0.076 [-0.242, -0.187] |
| Untrained random hidden layer | -0.272 ± 0.093 [-0.306, -0.239] |
| Intermediate labels reassigned among boards with identical legal menus | -0.210 ± 0.055 [-0.230, -0.190] |
| Both layers trained on the final purpose | +0.520 ± 0.105 [+0.482, +0.558] |

Across the seven original rewards followed into generation three, the direct and third-generation rankings had mean correlation +0.791 ± 0.151 [+0.737, +0.846]. Only those seven individual ancestors were tested through an intermediate reward. The equal-budget shared teacher and raw cells supply the two additional ancestors. The shift can reflect ease of fitting, compression into 32 activities, and what the intermediate examples teach. Each deeper representation is a deterministic function of the earlier one at evaluation time.

The relative advantage can shrink even if the better original still teaches a better descendant. The next table follows winning versus two individual teachers on exactly the same new prizes. Random prize A assigns unrelated fixed numbers to terminal boards and was the weakest recursive representative during development. For a different view, the payoff earned by winning's descendant changed by -0.692 ± 0.123 [-0.736, -0.648] span points in absolute terms when adding the intermediate learner. For raw cells the absolute change was +0.105 ± 0.170 [+0.043, +0.166].

| Winning compared with | Second player advantage | Third player advantage | Paired change |
|---|---|---|---|
| Losing | +0.077 ± 0.083 [+0.047, +0.107] | +0.044 ± 0.052 [+0.025, +0.062] | -0.034 ± 0.094 [-0.068, +0.000] |
| Random prize A | +0.202 ± 0.088 [+0.170, +0.234] | +0.105 ± 0.059 [+0.084, +0.126] | -0.097 ± 0.085 [-0.128, -0.066] |

## Where the result comes from

A source trained on action values predicts what each legal move earns under optimal subsequent focal play against the uniform opponent. A choice-trained source predicts an equal share for each optimal move. Joint training fits both targets with separate outputs. Only the hidden activities reach the new player. The following differences average the 16 source rewards and the twelve fresh targets. Interaction training learns from terminal prizes received in actual games. The active player chooses a uniform move one fifth of the time and otherwise its favorite move. Common experience uses the same uniformly played games for every reward. Exchanged experience rescores another teacher’s games for the current prize.

| Change in the teaching setup | Mean paired difference ± SD [95% interval] |
|---|---|
| Only eight hidden units versus 64 | -0.272 ± 0.163 [-0.331, -0.213] |
| Round each hidden activity to one of 16 levels | -0.061 ± 0.010 [-0.065, -0.057] |
| Shuffle which board supplies the activities | -1.773 ± 0.190 [-1.841, -1.704] |
| Learn optimal choices versus action values | -0.029 ± 0.021 [-0.036, -0.021] |
| Learn both choices and returns versus returns alone | +0.004 ± 0.019 [-0.003, +0.011] |
| Learn through play versus shared random games | -0.001 ± 0.023 [-0.009, +0.008] |
| Exchange another teacher’s games versus shared random games | -0.006 ± 0.017 [-0.012, -0.000] |
| Change in win-over-lose advantage when games always last nine moves, common informative fixed rewards | -0.040 ± 0.149 [-0.093, +0.014] |

A weighted sum fitted to recover the cells and turn from the first 64 hidden activities had held-board mean squared error +0.007 ± 0.000 [+0.007, +0.008]. The corresponding value after rounding was +0.009 ± 0.000 [+0.009, +0.009]. The mean fractions of distinct withheld codes were +1.000 ± 0.000 [+1.000, +1.000] and +1.000 ± 0.000 [+1.000, +1.000]. Distinguishing boards, cheaply recovering them, and learning the right moves for a new purpose measure different properties.

Exact full-information training shares fitting boards, board encodings, initial weights and updates across rewards. Its variation across teachers therefore requires no change in the boards a teacher visits. In the interaction comparison, exchanging games also changes subsequent play and the distribution of prizes conditional on an action. It cannot isolate a purely causal effect of coverage. Playing all nine placements gives 5,920 possible decision positions and 126 endings, including 36 with a line for both seats. With a fixed nine placements, the long and short rewards are constant. Their improvement denominators are zero. The common-position comparison removes both duration targets and reweights the other represented families equally.

## Scope of the result

These measurements answer Value Logic’s question about judging a judge in one operational sense. A player trained to judge moves for an earlier purpose can make some later purposes easier to learn. Its standing changes with the later purposes, label budget, architecture and number of generations. The experiment pays the selected prizes by construction. Preferring one final purpose would require a reason to choose that distribution of prizes. Ordinary and nine-placement tic-tac-toe, a uniform opponent, exact move-value labels and the chosen neural architectures define the tested scope. [Experimental contract and prior work](../CONTRACT.md)

The [companion tables](details.md) report learning curves, actual returns and ordinary outcomes, fit quality, interaction coverage, calibration, alternative start populations and practical precision. The [record guide](../README.md) maps each reported comparison to the individual fitted players and their game records.
