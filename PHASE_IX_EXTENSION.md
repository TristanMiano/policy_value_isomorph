# Which teaching rewards travel across games?

**Winning produced the highest average on the other 43 jobs in tic-tac-toe. In Connect Four, learning to lose ranked first. In 4×4 Reversi, learning to build neighboring pairs on the edge ranked first.** Together, the three games show how the best teaching reward changes with the game and with what the next player needs to learn.

A *teaching reward* is the rule that pays the original player. Winning pays +1 for victory, 0 for a draw and −1 for defeat. Losing reverses those payments. A *representation* is the set of internal numbers that player computes from a board. We froze its first hidden layer and taught a second player to use those numbers for a different reward. The second player received 128 example boards for that job, scored its legal moves from the frozen numbers, chose the highest-scoring one and played every subsequent turn. We measured the prize it actually earned against an opponent that chooses uniformly among legal moves. A teacher can therefore be good at its own game, good at teaching other jobs, or both to different degrees.

Tic-tac-toe and Connect Four both end when a player completes a line, or in a draw if the board fills first. Reversi ends when neither player can make another disc-flipping placement, and the final disc count decides the winner. Each game had its own newly trained teachers and students. Comparing them tests how broadly the earlier tic-tac-toe result applies.

The study used 272 independent confirmation groups per game after a separate five-group pilot. Each group drew a new board partition, one new set of network starting weights, opponent moves and twelve new prizes. The reported spread includes all these sources of variation jointly. Each teacher faced the same 96 withheld starting boards per group, 48 with each seat to move. Each later job therefore had 26,112 matched game starts per method and game. A separate population of 32 games per group began at the usual initial position. Rows below use the withheld starts unless stated. The unit is **earned prize** on the scoring rule's own scale within −1 to +1. **SD** is the sample standard deviation across 272 group averages. A paired 95% interval measures uncertainty in a mean difference using those same groups. A p-value measures how extreme the difference is under a zero-mean model. Adjusted p-values use Holm's correction for the comparisons in the linked table. The pilot targeted a 95% interval half-width of 0.008 prize units. The nine primary contrasts had observed half-widths of 0.00047 to 0.00430. These groups estimate variation within each game. [Prospective design](experiments/phase_ix_extension/DESIGN.md) · [Pilot and allocation](experiments/phase_ix_extension/allocation.json) · [All rules, populations and network settings](experiments/phase_ix_extension/README.md)

## How did the teaching rewards rank in each game?

[All 32 teaching ranks beside their similarity to winning](experiments/phase_ix_extension/summary/rank_and_similarity.md) gives a table for each game. In the 4×4 Reversi comparison, the eight highest-ranked rewards favored a won game over a lost game with an average ordering score of 84.8 ± 1.0%, compared with 52.6 ± 1.8% for the bottom eight. Equal prizes count as half. The difference on matched games was 32.1 ± 2.0 percentage points across 272 groups (95% interval 31.9 to 32.4). The top eight included losing, which reverses every preference.

The random-reward control held the winning teacher, boards, and opponents fixed within each group. It replaced the other 31 teachers with 15 that earned an arbitrary prize only on the ending board and 16 that also earned arbitrary prizes during play. The first two rank columns below change the teachers while keeping the original 44 student goals. The third keeps the same teachers and changes the student goals. Brackets in those three columns give the middle 95% of ranks when the 272 groups are resampled together. The last column draws 31 new teaching rewards in every group and measures how often winning's student earned more on the original 44 goals, counting ties as half. It gives the mean ± SD and a 95% interval for the mean. [Control design, individual rewards, and paired prize differences](experiments/phase_ix_random/README.md)

| Game | Winning’s rank among original teachers, original goals | Rank against fixed random teachers, original goals | Rank against the same teachers, 31 new random goals | Newly drawn teachers outscored in one run (%) |
|---|---:|---:|---:|---:|
| Tic-tac-toe | 1 [1–2] | 1 [1–1] | 18 [4–30] | 77.3 ± 23.9 [74.5, 80.2] |
| Connect Four | 2 [2–4] | 1 [1–1] | 29 [9–32] | 66.2 ± 27.9 [62.9, 69.6] |
| 4×4 Reversi | 18 [10–24] | 1 [1–8] | 22 [4–31] | 55.0 ± 28.3 [51.6, 58.4] |

In Reversi, winning ranked second among the fixed random teachers in the independent 224-group replication and first when pooled with the initial 48 groups. Its pooled lead over the nearest random teacher was 0.00031 ± 0.00941 in student prize, with a paired 95% interval of −0.00082 to +0.00143 and adjusted p = 1. The two mean scores were close enough that giving only the ranks would overstate the difference. [Initial and replication results](experiments/phase_ix_random/replication.md) · [Scores for all fixed random teachers](experiments/phase_ix_random/fixed_ranks.tsv)

To see how different these 32 goals actually were, we scored the same 26,112 games in each game setting with every rule. The fullest uncontested line put every sampled win above every sampled loss in both line games. In Reversi, the reward for matching border pairs put wins above losses with a mean ordering score of 98.8 ± 0.8% across 272 independent groups, counting an equal prize as half. Losing reversed the ordering in every game. The guide defines all 32 rules, shows how often they agreed with winning on these comparisons, and gives their actual prize differences and trained players’ ordinary win rates. [Definitions and measurements for all 32 rewards](experiments/phase_ix_extension/REWARD_GUIDE.md)

Each group supplied 32 fixed scoring rules and 12 newly drawn ones. For the main breadth comparison we removed ordinary winning from every teacher's later jobs and gave the other 43 jobs equal weight. In the three-game procedure, a *sampled training label* estimates a move's future prize from simulated continuations. The additional *exact training label* in tic-tac-toe averages every possible reply of the uniform opponent while the focal player always makes its best future move. Both rows play actual games after training. Ranking counts the 32 single-reward teachers. The difference compares the highest-scoring other teacher with winning, including when winning itself ranks first.

An *uncontested line* contains marks of only one color and empty squares. Its teacher scores the difference between the two players' fullest such lines as a fraction of line length. *Mixture A* combines ordinary victory, draws, game length, square ownership and board patterns with fixed signed weights. *Matching border pairs* pays for neighboring same-color pieces on the outside edge, subtracting the opponent's matching pairs and dividing by the number of eligible edges.

**Counting all 44 later jobs, including winning itself**, puts traditional winning first in tic-tac-toe, second in Connect Four and eighteenth in Reversi. The highest other reward is the runner-up when winning ranks first and the winner otherwise. A positive difference below is how far traditional winning trails that teacher. [Every reward in rank order, with scores and uncertainty](experiments/phase_ix_extension/summary/full_rankings.md)

| Game, all 44 later jobs | Winning rank / 32 | Winning, mean ± SD | Highest other reward | Its mean ± SD | Other minus winning [95% interval] | Adjusted p |
|---|---|---|---|---|---|---|
| Tic-tac-toe · sampled | 1 | 0.09973 ± 0.00906 | Most marks in an uncontested line | 0.09935 ± 0.00938 | -0.00038 ± 0.00605 [-0.00111, +0.00034] | 1 |
| Tic-tac-toe · exact | 1 | 0.11924 ± 0.00878 | Mixture A | 0.11793 ± 0.00878 | -0.00131 ± 0.00592 [-0.00201, -0.00060] | 0.704 |
| Connect Four | 2 | 0.02597 ± 0.00601 | Losing | 0.02817 ± 0.00604 | +0.00220 ± 0.00739 [+0.00132, +0.00309] | 0.00375 |
| 4×4 Reversi | 18 | 0.04037 ± 0.02077 | Matching border pairs | 0.04218 ± 0.02094 | +0.00181 ± 0.00782 [+0.00088, +0.00275] | 0.356 |

We also resampled the 272 complete groups with replacement 10,000 times and reranked all 32 teachers together. On all 44 jobs, the middle 95% of winning's sampled-label ranks were **1st–2nd in tic-tac-toe, 2nd–4th in Connect Four, and 10th–24th in Reversi**. Reversi's exact ordinal placement is therefore less stable than the single number 18 suggests. [Resampled ranks for every teacher](experiments/phase_ix_extension/summary/rank_uncertainty.tsv)

**Removing winning from everyone's later jobs** gives the following 43-job comparison.

| Game and training labels | Winning rank / 32 | Winning, mean ± SD | Highest other teacher | Its mean ± SD | Other minus winning, mean ± SD [95% interval] | p / adjusted p |
|---|---|---|---|---|---|---|
| Tic-tac-toe · sampled | 1 | 0.09217 ± 0.00816 | Most marks in an uncontested line | 0.09201 ± 0.00847 | -0.00016 ± 0.00557 [-0.00083, +0.00050] | 0.633 / 1 |
| Tic-tac-toe · exact | 1 | 0.10954 ± 0.00814 | Mixture A | 0.10950 ± 0.00812 | -0.00005 ± 0.00548 [-0.00070, +0.00061] | 0.892 / 1 |
| Connect Four | 3 | 0.01976 ± 0.00540 | Losing | 0.02180 ± 0.00563 | +0.00205 ± 0.00637 [+0.00128, +0.00281] | 2.49e-07 / 0.000639 |
| 4×4 Reversi | 17 | 0.03934 ± 0.01961 | Matching border pairs | 0.04104 ± 0.01973 | +0.00170 ± 0.00744 [+0.00081, +0.00259] | 0.000201 / 0.439 |

Winning's sampled tic-tac-toe lead was 0.00016 earned prize. The paired interval allows either ordering of the two leaders. In Connect Four the losing teacher also gets its own losing job in the 43-job average. Removing both winning and losing for everybody shrinks losing's lead to **0.00047 ± 0.00552** [−0.00019, +0.00113], adjusted p = 1. Removing both winning and matching border pairs in Reversi leaves the border teacher ahead by **0.00167 ± 0.00737** [+0.00079, +0.00255], adjusted p = 0.0152 in the separate table of controls. The intervals in the ranking table are individual paired intervals. Its adjustment covers 3,296 comparisons across the examined rankings, weights and start populations. [Common-job comparisons](experiments/phase_ix_extension/summary/controls.tsv)

A high average can also come from many close finishes. Among the 32 original fixed jobs, winning had the highest measured score on **4/32** in tic-tac-toe, **0/32** in Connect Four, and **0/32** in Reversi under the common sampled training method. [Individual target scores](experiments/phase_ix_extension/summary/per_target.tsv)

The following sensitivity table gives the leading teacher, followed in parentheses by winning's rank. The original 16 teachers face the original 15 other fixed jobs and all 12 fresh jobs in the first column. The remaining columns compare all 32 teachers. Equal family weights give each kind of reward the same total weight. Giving each distinct rule equal weight counts each fixed rule once alongside 3,264 fresh draws per game. Mixtures B and C use the same features as Mixture A with independently drawn weights. Border or corner ownership is the signed average of the pieces in those locations. Weighted square ownership gives successively greater weight to cells in row order. A draw-seeking player earns one for a draw and zero for any other ending. The registry gives the rule behind every name in the tables. [Reward definitions](experiments/phase_ix_extension/README.md#what-earns-a-prize) · [Scores, spreads and paired intervals for every rank, weighting and start population](experiments/phase_ix_extension/summary/rankings.tsv)

| Game | Original 16 on 27 other jobs | 32 on all 44 jobs | 43 other jobs, equal families | 43 other jobs, each distinct rule once | 12 new jobs |
|---|---|---|---|---|---|
| Tic-tac-toe · sampled | Winning (1) | Winning (1) | Most marks in an uncontested line (2) | Most marks in an uncontested line (3) | Most marks in an uncontested line (3) |
| Tic-tac-toe · exact | Mixture A (3) | Winning (1) | Winning (1) | Mixture A (5) | Mixture A (5) |
| Connect Four | Losing (3) | Losing (2) | Losing (2) | Winning (1) | Winning (1) |
| 4×4 Reversi | Weighted square ownership (9) | Matching border pairs (18) | Matching border pairs (19) | Border ownership (20) | Border ownership (20) |

The starting position also mattered. On the 43 jobs from the ordinary initial board, winning ranked **3rd, 12th and 2nd** in tic-tac-toe, Connect Four and Reversi. In Reversi, central ownership led winning by only 0.00032 prize [−0.00355, +0.00419] from that start, whereas matching border pairs led from the mix of held positions. Each initial-position comparison used 16 games per seat per group. [Starting-position rankings, SDs and adjusted p-values](experiments/phase_ix_extension/summary/rankings.tsv)

## What transferred to entirely different scoring rules?

The two reserved families were absent from the original teachers' objectives. One pays for the largest edge-connected patch of a player's pieces compared with its opponent's patch. The other pays for same-color pairs opposite one another across the board. Each contributes two fresh draws per group. A teacher trained to *create two opportunities* earns a small payment when its move creates at least two distinct immediate winning placements in a line game, or two available corners in Reversi, starting from fewer than two. *Board cells* gives the next player the pieces and side to move directly. Positive differences favor the first named method. The last row for each game asks how the winning-over-cells difference changes after adding one intervening player. These were the nine comparisons used to choose the number of independent groups. [Primary estimates](experiments/phase_ix_extension/summary/primary.tsv)

| Game | Difference on the four reserved jobs | Mean ± SD [95% interval] | p | Adjusted p |
|---|---|---|---|---|
| Tic-tac-toe | Winning minus losing | +0.0020 ± 0.0081 [+0.0011, +0.0030] | 4.22e-05 | 0.000253 |
| Tic-tac-toe | Winning minus two opportunities | +0.0039 ± 0.0087 [+0.0029, +0.0050] | 9.04e-13 | 7.23e-12 |
| Tic-tac-toe | Change in winning minus board cells through the middle player | -0.0082 ± 0.0117 [-0.0096, -0.0068] | 1.86e-25 | 1.68e-24 |
| Connect Four | Winning minus losing | -0.0001 ± 0.0041 [-0.0006, +0.0004] | 0.615 | 0.615 |
| Connect Four | Winning minus two opportunities | +0.0004 ± 0.0040 [-0.0001, +0.0009] | 0.103 | 0.513 |
| Connect Four | Change in winning minus board cells through the middle player | -0.0004 ± 0.0049 [-0.0010, +0.0002] | 0.178 | 0.58 |
| 4×4 Reversi | Winning minus losing | -0.0021 ± 0.0237 [-0.0049, +0.0007] | 0.145 | 0.58 |
| 4×4 Reversi | Winning minus two opportunities | +0.0018 ± 0.0244 [-0.0011, +0.0047] | 0.215 | 0.58 |
| 4×4 Reversi | Change in winning minus board cells through the middle player | -0.0142 ± 0.0360 [-0.0186, -0.0099] | 3.37e-10 | 2.36e-09 |

On these unfamiliar goals the tic-tac-toe player inherited the most from ordinary winning among the three specified teachers. In Connect Four, the win-versus-loss interval spans just one thousandth of a prize unit from end to end. In Reversi, the same contrast has an interval more than five times as wide. A rank across all 43 jobs answers a different question from transfer to these two previously untaught families.

## What survived a third generation?

The full 32-reward ranking above measures what the second player can learn. For the third generation we followed six first-player purposes chosen in advance. They were winning, losing, creating two opportunities, Mixtures A and C, and fixed random board prizes A. A seventh chain began with the board cells. An intervening player used the original representation to learn one of three jobs, namely winning, owning the center, or building nearly complete uncontested lines. We froze that player's 32 internal numbers. A third player then learned each of twelve fresh jobs from those numbers alone. The matched comparison trained the intervening player on the same purpose from either raw board cells or the representation of a teacher paid **random board prizes A**, a fixed assignment of arbitrary prizes to final boards and seats. Each comparison below averages the three intervening purposes equally. Both the second- and third-generation final players received 128 example boards. The signed survival fraction divides the third player's advantage by the second player's advantage. A negative fraction means the measured lead changed direction. A fraction can be unstable when the initial lead is small. [Every ancestor, middle job and budget, including numerical p-values](experiments/phase_ix_extension/summary/generations.tsv) · [Paired ratio estimates](experiments/phase_ix_extension/summary/retention.json)

| Game | Ancestor used for comparison | Second player's advantage | Third player's advantage | Change through middle player | Third / second, 95% interval |
|---|---|---|---|---|---|
| Tic-tac-toe | Random board prizes A | +0.0018 ± 0.0092 [+0.0007, +0.0029] | +0.0013 ± 0.0062 [+0.0005, +0.0020] | -0.0005 ± 0.0105 [-0.0018, +0.0007] | 70% [28%, 185%] |
| Tic-tac-toe | Board cells | +0.0038 ± 0.0113 [+0.0025, +0.0052] | -0.0057 ± 0.0064 [-0.0065, -0.0049] | -0.0095 ± 0.0131 [-0.0111, -0.0079] | -149% [-234%, -106%] |
| Connect Four | Random board prizes A | +0.0021 ± 0.0102 [+0.0009, +0.0033] | +0.0001 ± 0.0056 [-0.0006, +0.0007] | -0.0020 ± 0.0117 [-0.0034, -0.0006] | 3% [-35%, 44%] |
| Connect Four | Board cells | +0.0023 ± 0.0095 [+0.0011, +0.0034] | -0.0002 ± 0.0059 [-0.0009, +0.0005] | -0.0025 ± 0.0108 [-0.0038, -0.0012] | -9% [-50%, 23%] |
| 4×4 Reversi | Random board prizes A | +0.0010 ± 0.0113 [-0.0004, +0.0023] | +0.0021 ± 0.0091 [+0.0010, +0.0032] | +0.0011 ± 0.0141 [-0.0006, +0.0028] | 216% (unbounded interval) |
| 4×4 Reversi | Board cells | +0.0077 ± 0.0133 [+0.0061, +0.0093] | +0.0009 ± 0.0094 [-0.0002, +0.0020] | -0.0068 ± 0.0158 [-0.0087, -0.0049] | 12% [-3%, 27%] |

**Recursive judgment** means judging a first goal by what it helps the next player learn, then asking the same question after that player has pursued its own goal. In tic-tac-toe, some of winning's lead over arbitrary board prizes persisted. Giving the original and descendants exact training labels put the retained fraction at **39% [18%, 70%]**. The sampled-label estimate was much less precise. In Connect Four the third-generation difference at 128 boards was only 0.00005 earned prize. Reversi had a positive third-generation difference against the random-prize ancestor, but its second-generation lead was small enough that a retention percentage has an unbounded interval.

Increasing the final training budget changed what could be read from the frozen features. At 512 boards the Reversi third player earned 0.00345 ± 0.00838 more than the random-prize chain [0.00245, 0.00445], adjusted p = 6.54 × 10⁻⁸. At the same budget the tic-tac-toe third player earned 0.00454 ± 0.00530 less than the chain starting from raw cells [0.00391, 0.00517], adjusted p = 2.44 × 10⁻³¹. The middle purpose, the comparison ancestor and how much new training the final player gets are part of the result.

![Second- and third-generation prize differences at 32, 128 and 512 final training boards](experiments/phase_ix_extension/summary/generations.png)

Each point is the mean difference across 272 groups. Error bars are paired 95% intervals. The vertical unit is one hundredth of an earned prize. Both seats and all twelve fresh jobs carry equal weight.

Two further controls ask how accessible the information is to a different final player. In the first, both layers of a small final network learn the new job. In the second, the extra middle layer keeps its random starting weights while the final weighted sum learns. Those two columns give earned prize from winning's representation minus earned prize from starting with the cells. The last two columns ask how accurately a weighted sum can recover the original signed cells and turn, using 512 examples. They give the excess squared reconstruction error relative to a chain starting from the cells. Positive values mean less accurate reconstruction. All rows use 272 groups.

| Game | Both final layers fitted on the new job | Fixed random middle layer | Extra cell error from first representation | Extra cell error after learning center |
|---|---|---|---|---|
| Tic-tac-toe | +0.0077 ± 0.0090 [+0.0067, +0.0088] | -0.0063 ± 0.0102 [-0.0075, -0.0051] | +0.0078 ± 0.0010 [+0.0077, +0.0080] | +0.0568 ± 0.0104 [+0.0555, +0.0580] |
| Connect Four | +0.0003 ± 0.0098 [-0.0008, +0.0015] | -0.0003 ± 0.0100 [-0.0015, +0.0009] | +0.0811 ± 0.0069 [+0.0802, +0.0819] | +0.0453 ± 0.0149 [+0.0435, +0.0471] |
| 4×4 Reversi | +0.0012 ± 0.0116 [-0.0001, +0.0026] | -0.0009 ± 0.0139 [-0.0025, +0.0008] | +0.0415 ± 0.0035 [+0.0411, +0.0419] | +0.0845 ± 0.0148 [+0.0828, +0.0863] |

## How well did the originals learn their own rewards?

Both the trained original and the uniform comparison player face the same uniform opponent in the same seats. For winning, ordinary prize is the win fraction minus the loss fraction. Training loss is mean squared error in predicted future prize, equally weighted over boards and over the legal moves of each board. The original fits 1,024 distinct training boards. Held loss uses 192 further boards. The simulator's sampled or exact move prizes supply the training targets. [All 32 originals, their own prizes and win/draw/loss rates](experiments/phase_ix_extension/summary/sources.tsv) · [Loss for every teacher](experiments/phase_ix_extension/summary/fit.tsv) · [Measured gap to the planner's preferred move](experiments/phase_ix_extension/summary/source_decisions.tsv)

| Original trained to win | Win / draw / loss, mean % ± SD | Uniform player's win % ± SD | Ordinary prize above uniform | Training loss ± SD | Held loss ± SD |
|---|---|---|---|---|---|
| Tic-tac-toe · sampled | 78.4 ± 4.7 / 12.9 ± 3.9 / 8.7 ± 2.8 | 45.5 ± 4.9 | +0.6285 ± 0.0922 [+0.6175, +0.6395] | 0.0706 ± 0.0054 | 0.2892 ± 0.0271 |
| Tic-tac-toe · exact | 80.0 ± 4.4 / 13.1 ± 4.0 / 6.8 ± 2.3 | 45.5 ± 4.9 | +0.6625 ± 0.0892 [+0.6518, +0.6731] | 0.0184 ± 0.0020 | 0.0991 ± 0.0124 |
| Connect Four | 73.4 ± 4.6 / 1.0 ± 1.3 / 25.7 ± 4.5 | 52.5 ± 5.3 | +0.4132 ± 0.1283 [+0.3979, +0.4285] | 0.0516 ± 0.0041 | 0.3005 ± 0.0386 |
| 4×4 Reversi | 54.2 ± 5.0 / 8.3 ± 3.0 / 37.5 ± 4.9 | 46.2 ± 5.0 | +0.1518 ± 0.0786 [+0.1425, +0.1612] | 0.0389 ± 0.0050 | 0.4458 ± 0.0694 |

The Connect Four original trained to lose actually lost **64.3 ± 5.8%** of its games, compared with **46.2 ± 5.3%** for the uniform player. Its later students could reuse features of a player that had learned a recognizably different behavior. In tic-tac-toe the gap from the best achievable ordinary prize on the same held starts was **0.0604 ± 0.0489** [0.0546, 0.0663] for sampled training and **0.0264 ± 0.0381** [0.0219, 0.0310] for exact training. Original playing strength and teaching ability are measured separately. [Originals against uniform play](experiments/phase_ix_extension/summary/sources.tsv) · [Exact achievable tic-tac-toe prizes](experiments/phase_ix_extension/summary/source_decisions.tsv)

## How much did approximate planning and sampled game outcomes matter?

Force a candidate move, sample two opponent replies, choose the best next focal move separately for each reward, and estimate its remaining prize with six games in which both sides play uniformly. The higher-budget calculation takes eight replies and 24 continuations. An *exact short plan* enumerates that same limited lookahead and its uniform tail. A *full best response* allows the focal player to keep choosing its best actions through the end of the game. Comparing the sampled calculations with both references separates noise in a limited sample from error due to the assumed future choices.

On 96 withheld boards per group, the first metric is the square root of the average squared error in legal move values, averaged equally across 44 reward rules. The second is how much reference prize the estimated best move gives up compared with the reference's best move. Each cell gives mean ± SD [95% interval]. The numbers include the three rewards earned during play. [Calibration by reward](experiments/phase_ix_extension/summary/label_error.tsv) · [Matched changes in playing performance after exact training](experiments/phase_ix_extension/summary/exact_training.tsv)

| Training calculation → reference | Typical move-value error | Prize given up on the selected move |
|---|---|---|
| 2 replies × 6 continuations → full best response | 0.1133 ± 0.0057 [0.1126, 0.1139] | 0.0222 ± 0.0022 [0.0220, 0.0225] |
| 8 × 24 → full best response | 0.0740 ± 0.0063 [0.0732, 0.0747] | 0.0059 ± 0.0009 [0.0058, 0.0060] |
| All short-plan continuations → full best response | 0.0558 ± 0.0088 [0.0547, 0.0568] | 0.0011 ± 0.0003 [0.0011, 0.0012] |
| 2 × 6 → exact short plan | 0.1047 ± 0.0056 [0.1041, 0.1054] | 0.0223 ± 0.0022 [0.0221, 0.0226] |
| 8 × 24 → exact short plan | 0.0506 ± 0.0035 [0.0502, 0.0510] | 0.0052 ± 0.0008 [0.0051, 0.0053] |

We also evaluated every fitted direct tic-tac-toe player by following its chosen moves and averaging **every** possible reply by its uniform opponent. This removes opponent sampling error for the specified boards. The following ranks use the same 96 starting boards and training groups. The number of teachers is 16 for the 27-job comparison and 32 for the 43-job comparison. [Enumeration on 96 starts, all 192 withheld boards and the initial position](experiments/phase_ix_extension/summary/enumerated_play.tsv)

| Training labels | Other jobs | Winning rank | Winning, mean ± SD | Highest other teacher | Other minus winning | Adjusted p |
|---|---|---|---|---|---|---|
| sampled | 27 | 1 | 0.0971 ± 0.0090 | Mixture A | -0.0002 ± 0.0055 [-0.0008, +0.0005] | 1 |
| sampled | 43 | 1 | 0.0922 ± 0.0072 | Most marks in an uncontested line | -0.0003 ± 0.0037 [-0.0008, +0.0001] | 1 |
| exact | 27 | 3 | 0.1156 ± 0.0089 | Mixture A | +0.0008 ± 0.0053 [+0.0001, +0.0014] | 1 |
| exact | 43 | 1 | 0.1098 ± 0.0072 | Mixture A | -0.0003 ± 0.0042 [-0.0008, +0.0002] | 1 |

Giving the winning teacher and its students exact tic-tac-toe labels increased their average on the 43 other jobs by **0.01737 ± 0.00571** [0.01669, 0.01805], adjusted p = 7.51 × 10⁻¹³⁷. This joint change affects both teacher and student supervision. Averaging all opponent replies preserved winning's first-place point estimate on the expanded panel under both kinds of labels. With the original 16 teachers and exact labels, Mixture A led instead. The original Checkpoint J used a roughly 65% training split of position symmetry classes and averaged over every withheld nonempty decision board. The extension fixes 1,024 original training boards, balances stages in the 96 evaluation starts and draws new jobs. Together these differences limit how closely its 16-teacher ranking should reproduce the original one. [Original protocol and result](CHECKPOINT_J.md)

The eight saved example sets reproduced all **21,056** player-by-job deployments from their stored weights. The additional enumeration refitted direct move rules for every tic-tac-toe group. An initial implementation grouped the floating-point sums for scoring moves differently and changed **19 of 113,360,896** recorded prize, outcome or game-length triples. We restored the original arithmetic, used the same move-scoring function during play and enumeration, and refitted every direct move table. The final replay reproduced **113,360,896/113,360,896** original records. This correction shifted any individual teacher's 43-job average by less than **0.000001** earned prize under either kind of training label. The primary comparisons use the original completed-game records. [Replay counts](experiments/phase_ix_extension/summary/inventory.json)

## What else could explain the ranking?

A fixed move preference learns one score per square or column, applying the legal-move mask on the current board. Random features come from an untrained network with the same first-layer starting weights. A shared teacher trains on all 32 objectives. The matched version receives one reward label per sampled board, and the all-label version receives 32. All use the same number of update steps. These numbers give **control minus winning** on the common 43-job panel, mean ± SD [95% paired interval]. All five controls share the same later training and evaluation budgets. [Controls and common-job comparisons dropping each teacher's own job](experiments/phase_ix_extension/summary/controls.tsv) · [Full rankings and adjusted p-values](experiments/phase_ix_extension/summary/rankings.tsv)

| Game | Board cells | Random features | Fixed move preference | Shared training, matched labels | Shared training, all labels |
|---|---|---|---|---|---|
| Tic-tac-toe | -0.0203 ± 0.0080 [-0.0212, -0.0193] | -0.0049 ± 0.0061 [-0.0056, -0.0042] | -0.0024 ± 0.0082 [-0.0034, -0.0014] | -0.0007 ± 0.0058 [-0.0014, +0.0000] | +0.0019 ± 0.0058 [+0.0012, +0.0026] |
| Connect Four | -0.0039 ± 0.0060 [-0.0046, -0.0032] | -0.0028 ± 0.0062 [-0.0035, -0.0020] | +0.0103 ± 0.0063 [+0.0095, +0.0110] | +0.0006 ± 0.0064 [-0.0002, +0.0013] | +0.0022 ± 0.0058 [+0.0015, +0.0029] |
| 4×4 Reversi | -0.0096 ± 0.0113 [-0.0110, -0.0083] | -0.0019 ± 0.0086 [-0.0030, -0.0009] | +0.0166 ± 0.0139 [+0.0150, +0.0183] | +0.0020 ± 0.0090 [+0.0009, +0.0031] | +0.0007 ± 0.0096 [-0.0004, +0.0019] |

In the two larger games a player that learned only a fixed move preference earned more on the 43 jobs than a player reading the winning teacher's features. Legal moves and position preferences alone carry information about many of these jobs. In tic-tac-toe, training on all 32 labels per board gave the strongest shared teacher an advantage over the single winning teacher. These controls set the single-reward rankings in context.

Training boards, later-job labels, legal moves, opponents and initialization were matched within a group. Every teacher saw the same boards regardless of the moves it would choose for itself. The withheld positions were excluded as supervised inputs and could occur inside simulated continuations. The 43-job average gives equal weight to raw prize units. Some goals vary much less over reachable games than others. The family and distinct-rule analyses change the weighting explicitly.

These measurements concern the first hidden layer of a four-layer, 64-unit network, this collection of purposes, and a uniformly random opponent. Cells and turn supply 10, 43 and 17 inputs in the three games, whereas each teacher supplies 64 features. The calibrated approximation was tested exactly in tic-tac-toe. Connect Four and Reversi still combine differences in what the original learned with differences in how useful its features were to its descendants. A different opponent, stronger original training or another way of reading the frozen features could change the ordering.

[Results for every teacher and target](experiments/phase_ix_extension/summary/per_target.tsv) · [Breakdown by reward family](experiments/phase_ix_extension/summary/families.tsv) · [Independent group records](experiments/phase_ix_extension/records) · [Original Checkpoint J comparison](CHECKPOINT_J.md)
