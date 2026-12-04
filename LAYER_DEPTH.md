# Where do policy and value networks begin to differ?

In both tic-tac-toe and Connect Four, **the first hidden layer already changes with what the network is trained to predict**. For networks that assign one board a score based on how a game might finish, the largest increase in the difference between training objectives occurs **between layers 1 and 2**. By layer 3, these networks group boards very differently from the player whose moves supplied their training data. Another way of learning values preserves much more of the original player's representation through layer 4. The depth at which representations separate therefore depends on the meaning and form of the predicted score. [Numerical comparisons](experiments/layer_depth/results.md)

## How similar is each layer to the player that supplied the moves?

A **policy** scores the legal moves and plays its favorite. We trained each original policy first, froze its weights, and collected the moves it actually played in complete games. We gave each new network the same encoding of the board and side to move, and four hidden layers of 64 units each. A **layer representation** here means the activity of all its units across many boards. Each comparison uses the same 256 withheld decision boards for both networks, in the same orientation. Layer 1 is closest to the input. [Design and data](experiments/layer_depth/README.md)

We compared a **policy copy**, trained to predict the original's favorite move, with four reconstructions. **Move frequency** is the observed count for a move divided by the total visits to its parent board. **Q** predicts a score for each legal move together from the current board. **V** gives one score to the board reached by a candidate move. The **von Neumann–Morgenstern (VNM) final-move** target estimates the expected score of a completed game after forcing the candidate. Both seats then move uniformly at random. The last move earns its demonstrated frequency, positive if the choosing player moved last and negative otherwise, discounted by a factor of 0.9 per additional move. These are values learned directly from rollout targets. Evaluation uses the trained scores.

**Whole-layer similarity** compares how similarly every pair of boards activates one layer and its counterpart. A score of 1 means identical centered board-similarity patterns up to overall scale, even if units have been reordered or their coordinate axes rotated. A score near zero means little overlap by this measure. The numbers are means ± sample standard deviations across ten independently trained original players per game, each with two board partitions and two reconstruction starts. Each cell compares a reconstruction with the actual frozen original.

| Game | Prediction | Layer 1 | Layer 2 | Layer 3 | Layer 4 |
|---|---|---:|---:|---:|---:|
| Tic-tac-toe | Policy copy | .899 ± .008 | .787 ± .023 | .675 ± .065 | .683 ± .083 |
| | Move frequency, Q | .888 ± .012 | .744 ± .032 | .486 ± .050 | .387 ± .067 |
| | Move frequency, V | .837 ± .010 | .554 ± .036 | .181 ± .035 | .028 ± .004 |
| | VNM final move, Q | .856 ± .013 | .538 ± .042 | .192 ± .050 | .096 ± .026 |
| | VNM final move, V | .832 ± .015 | .403 ± .033 | .089 ± .027 | .026 ± .016 |
| Connect Four | Policy copy | .697 ± .038 | .518 ± .071 | .389 ± .191 | .384 ± .201 |
| | Move frequency, Q | .603 ± .086 | .344 ± .114 | .228 ± .049 | .191 ± .056 |
| | Move frequency, V | .586 ± .050 | .240 ± .126 | .056 ± .015 | .012 ± .003 |
| | VNM final move, Q | .601 ± .067 | .271 ± .184 | .113 ± .035 | .082 ± .025 |
| | VNM final move, V | .596 ± .056 | .236 ± .161 | .075 ± .035 | .044 ± .030 |

Comparing all 16 pairs of layers also tests whether a computation simply moves to a different depth. The final VNM V layer resembles the policy's **first** layer more than its final layer, .213 ± .022 versus .026 ± .016 in tic-tac-toe and .220 ± .030 versus .044 ± .030 in Connect Four. No corresponding late policy layer closely recovers its board-similarity pattern in these networks. [Every pair of depths](experiments/layer_depth/cross_layer.png)

For scale, shuffling which value board is paired with each policy board gave final-layer similarities of .011 ± .004 in tic-tac-toe and .008 ± .004 in Connect Four for VNM V. A second measure asks whether pairs of boards far apart in an independently fitted policy copy also lie far apart in the value network. This distance correlation fell from .742 ± .017 to −.002 ± .017 across the four layers in tic-tac-toe, and from .679 ± .075 to .142 ± .031 in Connect Four. Some late board distinctions were more reproducible across objectives in Connect Four. [Distances and shuffled-board comparisons](experiments/layer_depth/summary.json.gz)

## How much of this difference comes from changing objectives?

Even a new policy trained to do the same job can develop different activities. For a fairer baseline we fitted two copies of each objective. We measured the average similarity of independent policy–policy and value–value fits, then subtracted the average similarity of policy–value fits with independent starts. A positive **gap** gives the additional separation associated with changing objectives. It also accounts for how reproducibly each objective trains.

For the board-scoring VNM network, the individual controls below show what that average contains. Each game contributed 20 policy–policy pairs and 20 value–value pairs across ten original players and two board partitions per player. Each policy–value entry averages the two pairings with different initial weights. Each cell gives the mean ± sample standard deviation across the ten originals, after averaging each original's two partitions. This estimates variation across players. Each fixed player and partition contributed two training starts per objective. [Per-layer control measurements](experiments/layer_depth/summary.json.gz)

| Game | Networks compared | Layer 1 | Layer 2 | Layer 3 | Layer 4 |
|---|---|---:|---:|---:|---:|
| Tic-tac-toe | Policy–policy | .903 ± .011 | .799 ± .031 | .701 ± .067 | .712 ± .090 |
| | Value–value | .868 ± .012 | .817 ± .026 | .834 ± .032 | .846 ± .027 |
| | Policy–value | .813 ± .015 | .361 ± .029 | .070 ± .023 | .026 ± .009 |
| Connect Four | Policy–policy | .798 ± .042 | .764 ± .147 | .696 ± .217 | .693 ± .219 |
| | Value–value | .751 ± .038 | .666 ± .092 | .539 ± .127 | .327 ± .129 |
| | Policy–value | .591 ± .060 | .248 ± .138 | .091 ± .040 | .058 ± .031 |

For VNM V the gap across layers 1 through 4 was **.072, .447, .697, .753** in tic-tac-toe and **.184, .467, .526, .452** in Connect Four. The first-to-second increase was .374 ± .026 in tic-tac-toe, with a 95% confidence interval of [.356, .393], and .283 ± .156 in Connect Four [.250, .317]. The corresponding adjusted p-values were 1.56 × 10⁻¹⁰ and 5.42 × 10⁻⁵. A p-value measures how often the zero-mean difference model would give a result at least this extreme. The adjustment accounts for examining several depth changes. In Connect Four the final gap narrowed as fits doing the same job also became less alike. The measured similarity to the original continued to decline. [Individual player effects and uncertainty](experiments/layer_depth/contrasts.json)

Two controls help explain the early separation. First, we retrained all objectives on **identical batches of continuing boards**, including the board-only networks that ordinarily see the result of a move. The layer-1 and layer-2 gaps for VNM V were .086 ± .012 and .486 ± .040 in tic-tac-toe, and .157 ± .078 and .447 ± .238 in Connect Four. Second, we subtracted the activity predictable from whose turn it was and how many pieces were on the board. The layer-2 gap fell from .447 to .123 in tic-tac-toe and .467 to .326 in Connect Four. By layer 4 the remaining gaps were .628 and .438. How the two objectives use game stage explains part of the measured difference. [Board controls, variation and fitted losses](experiments/layer_depth/results.md)

## What is changing inside?

We trained a **linear reader**, a weighted sum of all the units in a layer, to predict an independently measured feature of a board. Each reader was evaluated on board groups excluded from its own fitting. In tic-tac-toe, the original's next move became easier to recover from its own activities, from **69.7 ± 3.3%** at layer 1 to **82.8 ± 1.5%** at layer 4. The VNM V layers went the other way, from **65.2 ± 4.1%** to **55.0 ± 5.7%**. Meanwhile the proportion of variation they explained in the best available expected final-move score rose from **37.9 ± 7.3%** to **74.5 ± 3.5%**. The two networks increasingly emphasize different questions one can ask of the same board.

We also translated the original's activities into the value network's coordinates with a fitted linear map, ran the rest of the value network unchanged, and replaced one candidate move's score. In tic-tac-toe, using policy layer 1 changed the recipient's move on **12.4 ± 1.3%** of eligible cases. Using policy layer 4 changed it on **26.8 ± 4.0%**. A separately trained VNM V supplying layer 4 changed **11.4 ± 1.4%**. The corresponding Connect Four figures were **28.7 ± 2.9%**, **35.1 ± 3.3%** and **30.2 ± 1.6%**. This test measures how much the shared information helps the recipient make its own decisions. A nonlinear translation might recover additional information. [All directions and depths](experiments/layer_depth/results.md)

Connect Four supports a narrower semantic interpretation. The original's move became easier to read, from 87.1 ± 12.4% to 92.2 ± 7.4%. Yet the final VNM V layer explained only 0.8 ± 6.9% of the variation in the current player's chance of winning under uniformly random continuation. These chances were estimated from 96 games per board. The four-layer board-only player won 50.6 ± 5.9% against the external opponents, beside the original's 51.1 ± 4.3%. The layer differences here establish different organization of the boards. Evidence for a good internal forecast of wins in this particular Connect Four network is much weaker. [Game outcomes, reader checks and earlier trained players](experiments/layer_depth/README.md)

## Can a learned value network preserve the policy's representation?

Yes in the constructive sense, and the degree of preservation changed substantially even with independent training. We repeated the move-frequency Q fit with the same data, hidden layers, starting weights, batches and squared-error loss. In one version the output scores were unrestricted. A second shifted the legal scores to sum to one, allowing negative values. A third exponentiated and normalized them into nonnegative probabilities summing to one.

| Final-layer policy–value gap | Unrestricted | Sum fixed at one | Normalized probabilities |
|---|---:|---:|---:|
| Tic-tac-toe | .254 ± .077 | .203 ± .075 | .022 ± .011 |
| Connect Four | .481 ± .238 | .436 ± .223 | .049 ± .036 |

The paired reduction from unrestricted scores to probabilities was **.233 ± .070** [.182, .283] in tic-tac-toe and **.432 ± .247** [.383, .481] in Connect Four. Adjusted p-values were .0000652 and .00000172. Yet the paired change in move agreement was +0.75 ± 0.82 percentage points in tic-tac-toe [0.17, 1.34], adjusted p = .088, and −0.02 ± 1.29 points in Connect Four [−0.53, 0.50], adjusted p = 1.00. The paired changes in external win rate were −0.32 ± 2.17 points [−1.88, 1.23] and −0.90 ± 2.08 points [−2.18, 0.38], respectively. Different hidden organization can support similar behavior. The absolute final-layer similarity to the original for probability-valued Q was .637 ± .077 and .333 ± .208 respectively, close to the policy-copy baselines in the first table. [Output-rule comparison and raw repeats](experiments/layer_depth/audit.json.gz)

There is also an exact construction for a deterministic original. Keep the policy's hidden layers and all its move scores. Assign value 1 to the legal move chosen by its existing tie rule and 0 to every other legal move. This gives the observed conditional frequencies on every visited board and reproduces its decisions everywhere. That construction uses access to the original. The experiments instead ask what representations emerge when a new network learns from demonstrations. A single number for a successor board poses a different constraint because different preceding moves can arrive at the same board.

## What carries over to previously trained players?

With the actual two-layer, 128-unit-per-layer optimal tic-tac-toe original and reconstructions of the same shape, VNM V similarity was **.866 ± .010** at layer 1 and **.426 ± .024** at layer 2. For frequency Q it was **.939 ± .006** and **.786 ± .034**. Absolute values depend on architectural depth and width, both of which changed between this check and the four-layer experiment. [Two-layer results](experiments/layer_depth/results.md#tic-tac-toe-2-hidden-layers)

We also recovered the earlier board-value networks that had inputs counting straight-line patterns and had been trained to recognize when the game ends. Their original Connect Four player has only one fixed pattern layer, so we trained a policy imitation with the same inputs and **the same two hidden widths, 64 and 8**, as those archived value models. The imitation and archived value networks share their demonstration source. In the ten-original subset, the archived demonstrated-final-move VNM V won **86.1 ± 5.2%** externally in Connect Four. Its similarity to the matching imitation fell from **.691 ± .052** to **.182 ± .064**. In tic-tac-toe the comparable similarities were **.473 ± .037** and **.064 ± .016**. The higher-winning Connect Four VNM model used a fixed final-move magnitude, with the same sign and discount. It won **91.2 ± 2.1%**, and its corresponding similarities were **.696 ± .050** and **.213 ± .075**. Thus the early-to-late separation also occurs in these stronger fitted players. The four-layer experiment above supplies the direct comparison to the exact policy that generated each reconstruction's data. [Archived weights, comparison populations and uncertainty](experiments/layer_depth/archived/summary.json)
