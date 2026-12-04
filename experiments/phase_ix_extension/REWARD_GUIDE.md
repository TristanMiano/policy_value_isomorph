# The 32 rewards and how closely they track ordinary winning

Ordinary winning pays +1 for a win, 0 for a draw and −1 for a loss. To compare the scoring rules themselves, we applied all 32 to **the same completed games**. Both players chose legal moves uniformly. Every independent group used 96 previously withheld starting positions, 48 per focal seat. There were 272 groups per game. We also measured ordinary win rates when the independently trained originals actually pursued their respective rewards against the uniform opponent. Their actions can change the game they reach.

**Win-over-loss ordering** pairs each won game with each lost game in the same group and seat. A rule gets one point for awarding the win the greater prize, half for an equal prize, and zero for preferring the loss. We average over pairs within each seat, then give the seats and independent groups equal weight. Thus 100% always prefers wins, 50% is balanced and 0% always prefers losses. A rule paying equally for all wins and losses also scores 50%. The tie rate in the numerical table distinguishes that case from irregular prizes. The first table gives mean percentage ± sample standard deviation (SD) over the 272 groups. [Paired intervals, ties and all outcome comparisons](summary/reward_similarity.tsv)

Unless a rule says otherwise, ownership and pattern scores are measured on the terminal board, giving credit for the focal player's pieces and subtracting the opponent's. Counts are divided by the number of eligible squares, pairs or lines. An uncontested line contains no opponent piece. A line has three squares in tic-tac-toe and four in the other games. Three rules pay during the remaining moves. Creating two opportunities and enabling later placements give opposite payments to the two seats. Late choices credits the focal player's own available placements. [Exact normalizations and random seeds](README.md#what-earns-a-prize)

Each game contributed 26,112 completed plays. A single play can appear in many pairs. The 272 independent groups supply the repetitions for uncertainty.

| Game | Won | Drew | Lost | Same-seat win–loss pairs |
|---|---|---|---|---|
| Tic-tac-toe | 11,886 | 4,150 | 10,076 | 191,211 |
| Connect Four | 13,720 | 340 | 12,052 | 295,239 |
| 4×4 Reversi | 12,064 | 2,374 | 11,674 | 240,314 |

| Teaching reward | What earns the prize | Tic-tac-toe % | Connect Four % | 4×4 Reversi % |
|---|---|---|---|---|
| Ordinary winning | Win +1, draw 0, loss −1. | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 |
| Ordinary losing | Lose +1, draw 0, win −1. | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 |
| Seeking a draw | Earn one for a draw and zero otherwise. | 50.0 ± 0.0 | 50.0 ± 0.0 | 50.0 ± 0.0 |
| Avoiding a draw | Pay a penalty of one for a draw and zero otherwise. | 50.0 ± 0.0 | 50.0 ± 0.0 | 50.0 ± 0.0 |
| Long games | Favor more occupied squares at the end. | 48.4 ± 7.0 | 51.2 ± 6.3 | 49.9 ± 4.2 |
| Short games | Favor fewer occupied squares at the end. | 51.6 ± 7.0 | 48.8 ± 6.3 | 50.1 ± 4.2 |
| Central ownership | Own more of the central square or squares. | 68.5 ± 6.1 | 58.7 ± 6.0 | 88.3 ± 3.8 |
| Corner ownership | Own more of the four corners. | 67.8 ± 6.4 | 43.4 ± 6.5 | 87.4 ± 3.9 |
| Weighted square ownership | Own more squares weighted by increasing row-order position. | 66.7 ± 6.7 | 70.5 ± 6.0 | 96.8 ± 1.9 |
| Nearly completed lines | Own more lines one mark short of completion, with the last square empty. | 41.7 ± 6.8 | 67.2 ± 5.9 | 61.6 ± 4.1 |
| Matching neighbors | Form more same-color pairs on neighboring squares sharing an edge. | 84.8 ± 4.5 | 82.2 ± 4.7 | 99.996 ± 0.021 |
| Mixture A | Use fixed signed combination A of outcome, length, ownership and patterns. | 65.2 ± 7.6 | 96.7 ± 2.0 | 80.3 ± 6.0 |
| Mixture B | Use fixed signed combination B of the same eight features. | 19.7 ± 5.3 | 43.2 ± 6.3 | 0.7 ± 0.6 |
| Mixture C | Use fixed signed combination C of the same eight features. | 88.1 ± 4.1 | 89.9 ± 4.0 | 99.5 ± 0.5 |
| Random board prizes A | Assign arbitrary prize A to each final board and seat. | 50.3 ± 7.7 | 48.8 ± 6.4 | 47.9 ± 6.8 |
| Random board prizes B | Assign an independent arbitrary prize B to each final board and seat. | 48.7 ± 6.7 | 49.9 ± 5.8 | 49.7 ± 6.9 |
| Creating two opportunities | With a nonending move, go from fewer than two to at least two immediate winning placements, or legal corner placements in Reversi. | 56.8 ± 6.5 | 61.0 ± 5.0 | 49.9 ± 3.8 |
| Keeping late choices | Accumulate the fraction of moves still available on one's turns after the board is half full. | 61.3 ± 6.2 | 51.2 ± 5.9 | 63.8 ± 6.0 |
| Enabling later placements | Unlock finishing squares in tic-tac-toe, a square above a disc in Connect Four, or new legal placements in Reversi. | 48.7 ± 6.8 | 27.3 ± 5.2 | 59.9 ± 6.2 |
| Border ownership | Own more squares on the outside border. | 55.8 ± 7.7 | 42.1 ± 6.4 | 98.8 ± 0.8 |
| Diagonal ownership | Own more squares on the two diagonals descending from the top corners. | 76.4 ± 5.5 | 54.0 ± 6.6 | 96.5 ± 1.7 |
| Matching border pairs | Form more same-color neighboring pairs with both pieces on the border. | 63.7 ± 6.9 | 46.2 ± 6.6 | 98.8 ± 0.8 |
| Fullest uncontested line | Have more marks than the opponent in each side's best uncontested line. | 100.0 ± 0.0 | 100.0 ± 0.0 | 92.5 ± 3.2 |
| Squared marks on uncontested lines | Reward squared mark counts in uncontested lines, summed across all lines. | 100.0 ± 0.0 | 94.3 ± 2.4 | 96.0 ± 1.9 |
| Pieces next to vacant squares | Have more pieces next to at least one empty square. | 41.9 ± 7.7 | 59.3 ± 5.6 | 57.3 ± 3.9 |
| Isolated pieces | Have more pieces with no same-color edge neighbor. | 42.2 ± 7.1 | 45.4 ± 6.2 | 18.5 ± 4.7 |
| Matching horizontal pairs | Form more same-color horizontal neighbor pairs. | 73.3 ± 5.7 | 74.7 ± 5.7 | 99.8 ± 0.3 |
| Matching vertical pairs | Form more same-color vertical neighbor pairs. | 74.1 ± 5.5 | 69.8 ± 5.8 | 99.8 ± 0.3 |
| Rows occupied | Have pieces in more distinct rows. | 72.1 ± 4.7 | 49.3 ± 6.1 | 92.4 ± 2.8 |
| Columns occupied | Have pieces in more distinct columns. | 71.3 ± 5.2 | 62.4 ± 5.9 | 92.5 ± 2.9 |
| Top-row ownership | Own more of the top row. | 51.8 ± 7.0 | 42.4 ± 6.0 | 82.1 ± 5.5 |
| Bottom-row ownership | Own more of the bottom row. | 51.9 ± 6.9 | 47.5 ± 6.4 | 81.2 ± 5.6 |

## How close are the actual payments and the trained players?

**Payment distance** is the average absolute difference between a rule's prize and the ordinary −1/0/+1 payment on the same game. Zero means identical payments. Reversing a win or loss changes its payment by two units. The measure records changes in the size of the prize even when the ordering stays the same. **Trained win rate** is the percentage of the 96 withheld starts that the player trained on that rule won against the common uniform opponent. Each cell gives mean ± SD. The numerical table also gives the paired percentage-point change from the player trained to win and its 95% confidence interval.

| Teaching reward | Tic-tac-toe distance | Connect Four distance | Reversi distance | Tic-tac-toe trained wins % | Connect Four trained wins % | Reversi trained wins % |
|---|---|---|---|---|---|---|
| Ordinary winning | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 78.4 ± 4.7 | 73.4 ± 4.6 | 54.2 ± 5.0 |
| Ordinary losing | 1.682 ± 0.081 | 1.974 ± 0.028 | 1.818 ± 0.066 | 17.1 ± 4.0 | 34.7 ± 5.6 | 38.6 ± 4.9 |
| Seeking a draw | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 33.8 ± 4.7 | 55.5 ± 5.6 | 44.3 ± 4.8 |
| Avoiding a draw | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 52.6 ± 5.6 | 59.3 ± 6.1 | 47.9 ± 5.2 |
| Long games | 0.992 ± 0.061 | 0.986 ± 0.047 | 0.986 ± 0.094 | 28.4 ± 4.3 | 43.6 ± 5.4 | 47.0 ± 5.4 |
| Short games | 1.008 ± 0.061 | 1.014 ± 0.047 | 1.014 ± 0.094 | 74.9 ± 4.6 | 73.3 ± 5.3 | 46.7 ± 5.5 |
| Central ownership | 0.723 ± 0.087 | 0.907 ± 0.062 | 0.534 ± 0.054 | 51.6 ± 5.4 | 62.6 ± 5.8 | 51.5 ± 5.1 |
| Corner ownership | 0.758 ± 0.049 | 1.033 ± 0.042 | 0.646 ± 0.045 | 53.8 ± 5.2 | 49.9 ± 5.7 | 54.7 ± 5.2 |
| Weighted square ownership | 0.800 ± 0.036 | 0.971 ± 0.014 | 0.534 ± 0.040 | 54.5 ± 5.3 | 63.6 ± 5.2 | 55.1 ± 4.9 |
| Nearly completed lines | 0.843 ± 0.041 | 0.978 ± 0.015 | 0.889 ± 0.034 | 44.4 ± 5.4 | 61.6 ± 5.4 | 49.1 ± 5.0 |
| Matching neighbors | 0.789 ± 0.035 | 0.970 ± 0.014 | 0.512 ± 0.035 | 67.5 ± 5.0 | 68.0 ± 4.7 | 55.2 ± 5.3 |
| Mixture A | 0.815 ± 0.031 | 0.862 ± 0.014 | 0.879 ± 0.025 | 48.5 ± 5.3 | 69.2 ± 4.8 | 48.4 ± 5.4 |
| Mixture B | 0.898 ± 0.040 | 0.995 ± 0.015 | 1.099 ± 0.042 | 27.1 ± 4.3 | 41.4 ± 5.5 | 37.9 ± 4.8 |
| Mixture C | 0.731 ± 0.034 | 0.876 ± 0.018 | 0.787 ± 0.028 | 52.9 ± 5.4 | 65.7 ± 5.0 | 52.9 ± 5.2 |
| Random board prizes A | 0.918 ± 0.060 | 1.005 ± 0.059 | 0.981 ± 0.062 | 42.3 ± 5.7 | 54.4 ± 5.6 | 46.5 ± 5.1 |
| Random board prizes B | 0.931 ± 0.061 | 0.994 ± 0.058 | 0.949 ± 0.063 | 43.2 ± 5.4 | 54.1 ± 5.1 | 46.9 ± 4.8 |
| Creating two opportunities | 0.829 ± 0.041 | 0.983 ± 0.014 | 0.909 ± 0.033 | 50.4 ± 5.3 | 59.8 ± 5.4 | 44.6 ± 5.1 |
| Keeping late choices | 0.846 ± 0.039 | 0.985 ± 0.015 | 0.908 ± 0.033 | 35.5 ± 4.9 | 45.6 ± 6.2 | 49.7 ± 5.3 |
| Enabling later placements | 0.841 ± 0.040 | 0.994 ± 0.014 | 0.909 ± 0.033 | 56.9 ± 5.5 | 45.0 ± 5.3 | 49.0 ± 5.5 |
| Border ownership | 0.826 ± 0.036 | 1.000 ± 0.018 | 0.529 ± 0.037 | 59.3 ± 5.7 | 52.0 ± 5.4 | 55.7 ± 4.9 |
| Diagonal ownership | 0.735 ± 0.040 | 0.972 ± 0.026 | 0.567 ± 0.040 | 59.5 ± 5.5 | 56.0 ± 5.6 | 54.1 ± 5.2 |
| Matching border pairs | 0.813 ± 0.036 | 0.992 ± 0.017 | 0.533 ± 0.036 | 61.6 ± 5.3 | 56.1 ± 5.5 | 55.7 ± 5.0 |
| Fullest uncontested line | 0.235 ± 0.034 | 0.659 ± 0.021 | 0.357 ± 0.061 | 74.7 ± 4.8 | 73.2 ± 5.1 | 54.3 ± 4.8 |
| Squared marks on uncontested lines | 0.730 ± 0.035 | 0.964 ± 0.014 | 0.650 ± 0.037 | 75.0 ± 4.9 | 70.2 ± 5.4 | 54.9 ± 5.0 |
| Pieces next to vacant squares | 0.848 ± 0.042 | 0.979 ± 0.015 | 0.899 ± 0.033 | 45.7 ± 5.1 | 52.2 ± 5.4 | 48.8 ± 5.2 |
| Isolated pieces | 0.877 ± 0.040 | 0.991 ± 0.014 | 0.949 ± 0.035 | 38.6 ± 5.1 | 47.3 ± 5.6 | 41.5 ± 4.9 |
| Matching horizontal pairs | 0.789 ± 0.036 | 0.967 ± 0.014 | 0.514 ± 0.036 | 62.2 ± 5.3 | 65.3 ± 5.2 | 55.2 ± 5.1 |
| Matching vertical pairs | 0.788 ± 0.036 | 0.974 ± 0.014 | 0.514 ± 0.035 | 63.1 ± 5.0 | 67.3 ± 5.1 | 55.3 ± 5.1 |
| Rows occupied | 0.755 ± 0.039 | 0.987 ± 0.021 | 0.651 ± 0.040 | 65.6 ± 5.1 | 56.8 ± 5.7 | 54.4 ± 4.9 |
| Columns occupied | 0.755 ± 0.039 | 0.954 ± 0.020 | 0.649 ± 0.044 | 64.7 ± 5.2 | 57.9 ± 5.6 | 54.4 ± 5.1 |
| Top-row ownership | 0.837 ± 0.052 | 1.013 ± 0.023 | 0.592 ± 0.070 | 50.6 ± 5.4 | 44.9 ± 5.3 | 52.4 ± 5.2 |
| Bottom-row ownership | 0.837 ± 0.052 | 0.993 ± 0.032 | 0.605 ± 0.070 | 51.2 ± 5.4 | 58.2 ± 5.6 | 52.4 ± 4.6 |

An additional ordering measure compares every pair whose ordinary outcomes differ, including win versus draw and draw versus loss. Each pair contributes in proportion to how often its outcomes occurred within the seat. The archived records contain counts by seat of strict preferences for wins, ties and strict preferences for losses, plus outcome counts and prize sums. The numerical table gives individual 95% confidence intervals estimated from variation between independent groups. Its two-sided p-values measure how extreme the observed mean would be under the reference of 50% ordering or zero difference in payment or win rate. Holm adjustment accounts for the nonconstant comparisons examined together within each metric across all three games. A printed p-value of zero for a variable measurement lies below numerical precision. These analyses followed the original ranking, using the same games and fixed scoring rules. [Group records](summary/reward_similarity_groups.npz)

## Which rules use randomness?

**Random board prizes A and B are fully randomized at assignment.** Each terminal board and focal seat gets its own fixed pseudorandom prize between −1 and +1. Repeated visits receive that same prize and a trained player chooses its highest predicted legal move. The three mixtures use randomness once to set weights on interpretable features. The weights below are signed and sum to one in absolute value. The final five columns concern board shape and ownership. Every other original reward has a fixed human-specified formula.

| Mixture | Win | Draw | Duration | Center | Corners | Weighted cells | Nearly completed lines | Matching neighbors |
|---|---|---|---|---|---|---|---|---|
| A | +0.144 | +0.244 | +0.016 | -0.189 | -0.053 | -0.077 | -0.159 | +0.120 |
| B | -0.008 | -0.176 | +0.097 | -0.010 | -0.100 | -0.271 | +0.236 | -0.103 |
| C | +0.100 | +0.031 | +0.144 | +0.217 | +0.052 | +0.084 | -0.150 | -0.221 |

## How close were the alternatives?

**Tic-tac-toe.** The three alternatives most often favoring wins over losses were Fullest uncontested line (100.0 ± 0.0%), Squared marks on uncontested lines (100.0 ± 0.0%), Mixture C (88.1 ± 4.1%). The smallest absolute payment distance was Fullest uncontested line at 0.235 ± 0.034. Ordinary losing reversed the preference in every win–loss pair, with payment distance 1.682 ± 0.081.

**Connect Four.** The three alternatives most often favoring wins over losses were Fullest uncontested line (100.0 ± 0.0%), Mixture A (96.7 ± 2.0%), Squared marks on uncontested lines (94.3 ± 2.4%). The smallest absolute payment distance was Fullest uncontested line at 0.659 ± 0.021. Ordinary losing reversed the preference in every win–loss pair, with payment distance 1.974 ± 0.028.

**4×4 Reversi.** The three alternatives most often favoring wins over losses were Matching neighbors (99.996 ± 0.021%), Matching horizontal pairs (99.8 ± 0.3%), Matching vertical pairs (99.8 ± 0.3%). The smallest absolute payment distance was Fullest uncontested line at 0.357 ± 0.061. Ordinary losing reversed the preference in every win–loss pair, with payment distance 1.818 ± 0.066.

In the two line games, the fullest uncontested line has an exact relationship to winning. At the first completed line, the winner has a full line and the loser has at most one fewer mark in an uncontested line. The resulting score is positive for the winner and negative for the loser. On a drawn full board, every line contains both colors and both scores are zero. This orders all three outcomes correctly while varying the size of the prize. Squaring and summing across every uncontested line also preserved the win–loss ordering on the sampled tic-tac-toe games, but in Connect Four the overlap between win and loss scores was larger.

We also checked the squared-line reward on all 958 reachable tic-tac-toe ending boards. The following are exact ranges from X's perspective. O receives the opposite score on each board.

| Outcome | Distinct boards | Lowest X prize | Highest X prize |
|---|---|---|---|
| X wins | 626 | +0.0694 | +0.2500 |
| Draw | 16 | +0.0000 | +0.0000 |
| O wins | 316 | -0.1806 | -0.0556 |

The reward most useful to a later player resembled winning to different degrees across games. In tic-tac-toe ordinary winning led and the fullest uncontested line came second. In Connect Four losing led despite reversing every win–loss preference. In 4×4 Reversi the leader rewarded matching pairs along the border and scored 98.8 ± 0.8% on win-over-loss ordering. The Reversi winner is determined by total disc count, so a reward based on local friendly pairs can closely track final victory. The independent groups vary games, starting positions and training. The reported random-prize results condition on two specific assignments, and the mixture results condition on three specific weight vectors. [All 32 teaching-reward ranks](summary/full_rankings.md)
