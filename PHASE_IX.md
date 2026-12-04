# Which rewards taught the next player the most?

**Training for an ordinary tic-tac-toe win produced the highest average score on new jobs among the 16 individual rewards. Two rewards that combined game outcomes with board features came very close.** Here a teacher’s *representation* is the set of internal numbers it computes from the board. We froze that computation and gave a second player 128 labeled boards to learn each new scoring rule. We measured the prize it actually earned from unseen positions, playing either seat against an opponent that chooses uniformly among legal moves.

## What the second player could reuse

The three-game extension tests how the original ranking changes with 32 individual teachers, sampled training labels and two different games. It also measures what survives into the third player at three training budgets. [Phase IX extension](PHASE_IX_EXTENSION.md)

Checkpoint J revisited the ranking across the entire reward collection, including the same comparison with winning removed for every teacher. It also replayed the archived descendants with a forward probability calculation. [Checkpoint J findings](CHECKPOINT_J.md)

A *payoff-span point* is one percentage point of the declared range from −1 to +1. One point means 0.02 more expected prize. Each result below gives the mean and sample standard deviation across 32 independent groups, followed by the paired 95% confidence interval. Each group had two independent board partitions, two network starts per partition and twelve fresh prizes. The 384 new prize draws were evenly divided among six families. Four families were familiar from development. Two introduced new ways to score connected groups and pairs of marks across the center.

| What the original player learned | Second player's advantage over learning directly from raw board cells, in payoff-span points |
|---|---|
| Win the game, earning +1 for a win, 0 for a draw and −1 for a loss | +0.598 ± 0.262 [+0.504, +0.693] |
| Mixture A, one fixed combination of outcome, duration, square ownership and line or adjacency features | +0.587 ± 0.231 [+0.504, +0.670] |
| Mixture C, an independently weighted combination of the same features | +0.573 ± 0.233 [+0.489, +0.657] |
| Learn all 16 rewards jointly, with all 16 labels per board and 16 times as many updates as one teacher | +0.640 ± 0.236 [+0.555, +0.725] |

Winning’s paired lead over Mixture A was **0.011 ± 0.081** points, with an interval from **−0.018 to +0.040**. Mixture A led on the four familiar families. Winning led on the two new families, by **0.119 ± 0.076** points over Mixture A [+0.092, +0.147]. On the 14 common fixed rewards that excluded winning and losing themselves, an original trained to lose led one trained to win by **0.059 ± 0.115** [+0.017, +0.101]. The ranking depends on what the next player needs to do. [Teacher comparisons and all family weights](experiments/phase_ix/summary/results.md#what-changed-the-ranking)

Part of the advantage over raw cells was available just from supplying a wider set of internal numbers. Winning still earned **0.288 ± 0.104** points more than using the same network with randomly initialized, untrained weights [+0.250, +0.326]. Compared with joint training given the same number of labels and updates, winning led by **0.096 ± 0.108** [+0.057, +0.135]. The richer joint player in the table received substantially more supervision. [Training controls and numerical p-values](experiments/phase_ix/summary/results.md)

## What survived one more generation

The middle player learned to win, own the center, or build lines containing two matching marks and an empty square. We froze its 32 internal activities and gave the third player 128 labeled examples of each new final prize. Every original was compared using the same middle purpose and final jobs. For the raw-board comparison, the middle player in the comparison group learned directly from the cells.

| Winning ancestor compared with | Advantage in the second player | Advantage in the third player | Paired change |
|---|---|---|---|
| Raw board cells | +0.598 ± 0.262 [+0.504, +0.693] | **−0.198 ± 0.052 [−0.217, −0.180]** | −0.797 ± 0.265 [−0.892, −0.701] |
| A teacher trained to lose the game | +0.077 ± 0.083 [+0.047, +0.107] | +0.044 ± 0.052 [+0.025, +0.062] | −0.034 ± 0.094 [−0.068, +0.00024] |
| A teacher paid fixed random prizes for each final board and seat | +0.202 ± 0.088 [+0.170, +0.234] | **+0.105 ± 0.059 [+0.084, +0.126]** | −0.097 ± 0.085 [−0.128, −0.066] |

Against raw cells the advantage **reversed**. Adding the middle player reduced the winning lineage’s own return by 0.692 ± 0.123 points [0.648, 0.736], while increasing the raw-board lineage’s by 0.105 ± 0.170 [0.043, 0.166]. Against the random-prize ancestor, **51.9%** of winning’s lead survived (95% interval **42.7% to 62.7%**, resampling whole groups together). Among the seven individual ancestors followed through all three generations, Mixture C finished first on average, 0.008 ± 0.052 points ahead of winning [−0.011, +0.027]. The correlation of their second- and third-generation rankings was **0.791 ± 0.151 [0.737, 0.846]** on a scale where +1 means the same order. [All individual lineages and uncertainty](experiments/phase_ix/summary/winning_lineage.tsv) · [Rank measurements](experiments/phase_ix/summary/inference.json)

Why did raw cells pull ahead? The third player had to use the middle player’s fixed outputs. When we instead allowed both layers to learn the final prize together, the advantage of a winning ancestor was **+0.520 ± 0.105** [+0.482, +0.558]. When we shuffled the middle training payoffs independently within each legal move, the winning-versus-raw advantage was **−0.195 ± 0.051** [−0.214, −0.177]. Accurate intermediate payoffs and scrambled ones differed by **−0.003 ± 0.055** [−0.023, +0.017]. This points to the constraints of passing through a frozen, 32-number intermediate layer in this setup. The experiment leaves open how much a different width or intermediate learning rule would preserve. [Intermediate-purpose and shuffled-label controls](experiments/phase_ix/summary/details.md#width-and-the-shuffled-label-controls)

## What the evidence covers

The unit of uncertainty is the independent group. The two board partitions, network starts, final players, seats and games within each group are paired or averaged. A p-value measures how extreme a result would be under the stated zero-difference model. Accounting for the four comparisons fixed before the experiment, the adjusted p-values were 1.54 × 10⁻¹³ for winning versus raw cells, 1.17 × 10⁻¹⁶ for the change in that advantage, 3.82 × 10⁻⁵ for winning versus equal-budget joint training, and 0.00691 for winning versus losing on common fixed rewards. Payoff differences retain the two-unit prize range as their common denominator. The full study also varies layer, number of examples, training target, experience obtained during play and the rule for ending the game. It measures what is useful for these later purposes in tic-tac-toe. [Study design](PHASE_IX_DESIGN.md) · [Full results](experiments/phase_ix/summary/results.md) · [Companion comparisons](experiments/phase_ix/summary/details.md) · [Data, runnable methods and replay guide](experiments/phase_ix/README.md)
