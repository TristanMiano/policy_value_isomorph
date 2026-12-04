# Policy–Value Isomorph Research Program — TODO

Last updated 2026-12-04

## Resume here

**Next is Phase X, Task 110, reconciling the claim ledger.** Checkpoint J found that ordinary winning ranked first among 16 individual teaching rewards in its original tic-tac-toe experiment, including when winning was removed from the later jobs. The Phase IX extension compares 32 teaching rewards in three games and follows their effects through another generation. [Three-game results](PHASE_IX_EXTENSION.md) · [Original Checkpoint J review](CHECKPOINT_J.md) · [Task 110](#phase-x--synthesis-release-and-future-branches)

Checkpoint I is complete. Its two-game review compared the original and value networks on the same boards and measured the moves changed by altering their hidden units. [Checkpoint I decision](CHECKPOINT_I.md) · [Policy and value comparisons](experiments/phase_viii/checkpoint_i/results.md) · [Phase VIII research](PHASE_VIII.md)

A completed follow-up compared every hidden layer of a frozen player with the corresponding layers of value networks trained on its own moves. It includes four-layer experiments in both games, the original two-layer tic-tac-toe players, and the earlier Connect Four value networks that used straight-line patterns. [Findings and limits](LAYER_DEPTH.md) · [Data and reproduction](experiments/layer_depth/README.md)

A completed detour tested learning a discounted whole-game value directly from a frozen original's moves in tic-tac-toe and Connect Four. It includes exact reward comparisons, held-out move agreement, external game outcomes and a control for who moves last. [Findings and reproduction](experiments/inverse_value/README.md)

Carry all tested methods and controls forward as available comparisons. In both games the two board-scoring methods that estimate a complete game's expected score copied fewer moves and won more games on average than the line-pattern network trained on immediate move counts. The size of the difference depends on the game and on which direct method is used as the reference. [Paired differences and method catalog](experiments/inverse_value/README.md#how-much-did-planning-change-copying-and-winning)

Von Neumann–Morgenstern (VNM) selection compares moves by the expected score of complete games. The supplied-outcome standard combines game results with learned move frequencies and considers four possible opponents. Keep direct selection (the highest immediate fitted frequency), the VNM comparison scoring games entirely from visits, and games against an exact copy of the tested player in reports. [Win-rate standard, matched comparisons and reproduction](experiments/win_selection/README.md)

Complete exactly one numbered task or one checkpoint per focused work session unless Tristan explicitly requests a larger batch. Preserve completed history, record negative results, and treat checkpoint revisions as part of the research rather than as administrative cleanup.

The Phase V follow-up on the value network's own contribution uses only fitted move frequencies to score complete games. It repeats the comparison with board-occupancy inputs, measures scores on wins and losses, and checks the effect of substituting a constant for every fitted frequency. [Visit-only VNM results and reproduction](experiments/visit_utility/README.md)

## Main philosophical stance

A **source policy** is the original rule that chooses moves or gives them probabilities. A **value** is a numerical score assigned to a move or its consequences. A **decoder** converts scores into moves or move probabilities. Choosing a highest-scoring move is called **argmax**. A **rollout** plays a game forward under a specified policy. Its average payoff over possible continuations is the **expected return**. Write `V(s)` for that average from position `s` and `Q(s,a)` for the average after first taking move `a` there. A **multilayer perceptron (MLP)** is a neural network that transforms inputs into predictions using successive layers of adjustable weights.

This project investigates **value-first semantics**, the idea that values give meaning to a policy's choices.

> A policy is a discrete or probabilistic behavioral readout from a richer value-like landscape over actions, reachable states, continuations, or trajectories. Values are the primary semantic object; policy choices are obtained from them by `argmax`, softmax/sampling, thresholding, or another declared decoder.

The motivating semantic ladder is:

```text
Boolean truth {0,1}
    -> uncertain truth / expectation [0,1]
    -> general signed and unbounded value R
    -> policy or decision through argmax / sampling
```

Every closed bounded real interval with two distinct endpoints can be rescaled onto `[0,1]`. Open endpoints stay open. Signed real numbers also represent unbounded differences, costs and losses. Minimizing a training loss `L` has the same solutions as maximizing `−L` on the same parameters. A utility of complete plays requires a separate definition. The historical progression from hard thresholds to sigmoid/tanh and then ReLU-like activations is a motivating hypothesis to audit, not a premise to assume.

The long-range conjecture is not that every activation literally is utility. It is that neural networks may owe part of their generality and interpretability potential to computing in a rich real-valued value carrier and postponing discrete truth, class, or action readouts until late in the computation.

The project will not define success as recovering one metaphysically unique reward hidden inside every system. It investigates four meanings of a score, each with its own evidence.

1. **Decoder value:** a score used to produce a move or distribution. A constructed score can reproduce a known policy exactly. A fitted score has measured fidelity on a declared population.
2. **Revealed value:** a ranking or cardinalized score inferred from behavior under counterfactual action sets or perturbations.
3. **Return value:** expected outcome or cumulative return under a declared environment, horizon, perspective, and payoff contract.
4. **Mechanistic value:** an internal representation that causally mediates the source policy’s computation.

Linking any two meanings requires additional assumptions or observations. A supplied game payoff, for example, can be evaluated even when it predicts a different move from the source. Failure to identify a unique reward does **not** refute policy-to-value representation; it identifies the relevant equivalence class, missing query information, or extra assumptions needed for a stronger interpretation.

## Core research objects

The [notation and recovery contract](formalism/00_notation.md) defines these symbols and the record each experiment returns. Later formal files link to that reference and state any local specialization.

```text
h in H                     state, context, or full history
C(h) subset A              feasible candidate actions/outputs
P(. | h, C)                deterministic or stochastic policy
S_P(h, C, a) in extended R recovered move score on the offered set C
D(S_P, h, C)               declared decoder producing behavior
R(P, contract, seed)       recovery procedure returning a ValueArtifact
```

A policy maps an observed history to an action or action distribution. The supported interfaces include board-game players, controllers, forecasters, token generators and a tool-using agent. For large or continuous output spaces, `C(h)` may be a generated candidate set. An action score keeps the candidate and its history visible. Claims about choices outside that set require evidence of coverage. [Scope by interface](CHECKPOINT_H.md)

A `ValueArtifact` must eventually contain not only a trained network, but also its decoder, normalization, recovery contract, supported domain, provenance, uncertainty/repeated-run information, and evaluation results.

## High-level theses

### PV-H1 — Exact value representations under stated decoders

For broad policy classes, an exact value-like representation exists after fixing a decoder and minimal structure on the action space.

- Finite deterministic policies admit exact action-score representations decoded by tie-broken `argmax`.
- Discrete stochastic policies admit log-score/energy representations decoded by softmax, using extended values for zero-probability actions when needed.
- Deterministic policies on metric action spaces admit distance-based scores such as `-d(a,P(h))`, or energy equal to positive distance.
- A history paired with its candidate action can carry the move score. Using only the resulting board requires compatible comparisons wherever different histories merge.

**Research route:** prove exact scoped theorems, implement executable witnesses, then determine which constructions are useful rather than merely lossless.

### PV-H2 — The recoverable object is a value equivalence class plus a normalization

Behavior usually determines value only up to transformations invisible to the declared decoder or query family. The project should characterize that quotient and then choose transparent canonical representatives rather than treating nonuniqueness as failure.

**Research route:** prove decoder- and query-relative equivalence results; compare anchor, affine, rank, quantile, and temperature-aware normalizations.

### PV-H3 — Independent recoveries have a stable core

Repeated runs of a fixed recovery contract should converge, after appropriate alignment, on at least some combination of:

- induced policy behavior;
- within-state action ordering;
- normalized action gaps;
- local finite-difference geometry;
- counterfactual predictions; and
- return predictions where a return contract exists.

**Research route:** separate variation from data, rollout noise, initialization, architecture, optimization, candidate generation, and normalization. If a single representative does not converge, characterize clusters or an ensemble-valued “value posterior”; stable structure across runs is the candidate interpretable core.

### PV-H4 — Value form provides interpretive leverage beyond the original policy interface

A recovered value artifact should make questions answerable that a bare action choice does not directly answer: runner-up actions, degrees of preference, nearby reachable-state comparisons, indifference surfaces, sensitivity to constraints, and predicted response to policy interventions.

**Research route:** define prospective interpretability tasks and compare value-based explanations with direct policy/logit/saliency baselines.

### PV-H5 — Value supplies a controlled stochastic completion of deterministic behavior

A normalized value function can induce a family of stochastic policies, for example

```text
pi_(T,mu)(a|h) proportional to mu(a|h) * exp(S(h,a)/T),
```

where `S` is the move score, `mu` gives the base weights and `T` is a positive temperature. The finite-action limit as temperature approaches zero should recover a unique highest-scoring move with positive base weight.

**Research route:** prove which changes in scores or temperature preserve the move probabilities. Measure how much the resulting distributions vary across recovered values, how many different moves and states they explore, and how those quantities change with uncertainty in the estimated scores.

### PV-H6 — One recovery contract can span heterogeneous policy classes

The same conceptual interface—history, candidates, policy access, counterfactual query family, decoder, normalization, and evaluation semantics—should apply across discrete games, continuous controllers, forecasting models, autoregressive sequence models, and agents, even when the concrete recovery algorithm differs.

**Evidence:** the checkpoint relates ordinary choices, pair queries, samples, numerical scores, observed consequences and internal access to the meanings each can support. [Capabilities and remaining scope](CHECKPOINT_H.md)

### PV-H7 — External value recovery can become a neural interpretability program

For neural policies, externally recovered value structure may be predictable from, aligned with, or causally mediated by internal activations and gradients. Backpropagated `-loss` gradients are local marginal-value signals relative to the training objective and provide one bridge to test.

**Research route:** quantify variation across independent external recoveries. Measure how well internal activity predicts recovered values, how choices change when that activity is altered, and how both relationships change under a new objective.

## Minimum publishable path and expansion path

The first scientific milestone is the exact tic-tac-toe pilot in Tasks 60–61 below. The source policy supplies choices. The game supplies the transitions and win/draw/loss payoff. Measure how much move choice is recovered from that payoff, then test how much a compact utility inferred from choices can explain.

After the pilot, Tasks 23–59 compare the existing and PyTorch implementations, develop formal results, and build recovery methods. Tasks 62–72 repeat and extend the tic-tac-toe measurements with independently trained players. Tasks 73–81 study Connect Four. Task 81a adds 4×4 Reversi, a disc-flipping game in which the player with more discs at the end wins. Task 81b compares choosing by immediate score with choosing by the average score of complete games across all three games. Task 82 reports the findings before the first publication decision at Checkpoint F. Broader domains and neural-mechanism studies begin at Task 83. Checkpoints can narrow that work in light of the results.

## Formulations to compare in games

Run each applicable comparison for deterministic and stochastic source policies. Cross the **meaning of the score** with **how it selects a legal move**. Use the same boards, opponents, and evaluation budgets within each comparison. Record what each method can observe during recovery and at deployment. An exact encoding that queries the source at decision time is a reference for a learned model that must act independently.

| Where the move score comes from | Greedy choice | Stochastic choice |
| --- | --- | --- |
| Direct behavioral score fitted to source actions or probabilities | Compare the learned legal argmax with an exact indicator-score encoding and a fixed tie rule. | Compare learned scores with the exact log-probability reference and sample the legal distribution. |
| Learned frequency of an observed transition, estimated from normalized visit counts | With the same weights compare the largest immediate score with the largest average learned whole-game utility over sampled continuations. Record both players' continuation rules and time decay. | Compare sampling from immediate scores with sampling from expected whole-game utilities at specified temperatures, with the continuation rule held fixed. |
| Expected return under the supplied game payoff | Compare exact tabular returns, learned successor-state `V`, and direct `Q`. Take the best move for the player to act. | Apply the same temperature sampler to expected returns. Measure the effect of changing the choice rule while holding the returns fixed. |
| Expected utility under one compact utility fitted from choices | Fit a shared utility of declared consequences, compute its expectation for each move, and maximize it. | Compare mixing among expected-utility maximizers, a specified random-utility model, and temperature sampling of the expected utilities. Each makes a different prediction about choice frequencies. |

For a von Neumann–Morgenstern (VNM) expected-utility model, each move induces a lottery over completed games under a declared environment and continuation policy. Take the expectation of the **same** cardinal utility over each lottery. Training targets based on final game payoffs already include an expectation over the source's play. A local visit frequency instead measures how often a move was chosen. A whole-game utility built from those learned scores must be evaluated over continuations. Classical maximization permits mixtures over tied best moves. Probabilities among ties require a mixing rule. Positive probability on a strictly worse move requires an additional choice model, such as variation in utility across decisions or an explicit soft-choice rule. Test these assumptions with observable choices over lotteries where available. [Selection semantics](docs/selection_semantics.md) · [Utility factorization](docs/policy_reconstruction_vs_utility_factorization.md)

For temperature sampling use `p(a|s) ∝ μ(a|s) exp(S(s,a)/T)` on legal moves, with `S = -E` under the energy convention. Record the base measure `μ`, support, score scale, temperature, and tie rule. Distinguish randomness in the source, randomness in the recovered choice, and Monte Carlo error in the score estimate.

## Work and evidence protocol

Keep each measurable question quantitative from design through reporting. Give counts, magnitudes, differences and applicable uncertainty, and define terms before use. Explore several readings of an open thesis. Pair the search for constructions with the search for limitations, and record a self-review of what the evidence establishes. [Mandatory research protocols](AGENTS.md#mandatory-research-protocols) · [How to apply the two adapted protocols](RESEARCH_PROTOCOLS.md)

For each numbered task:

1. Read this file, the files named by the task, and the most recent checkpoint.
2. Complete only that task’s stated scope.
3. Add tests or deterministic fixtures for executable claims.
4. Run `pytest -q`; run any task-specific validation command; record commands and results.
5. Update this TODO entry with completion date, result, files changed, and claim impact.
6. Commit the task as one cohesive commit. Do not automatically push unless explicitly requested.

For empirical claims:

- freeze the population, seeds, metrics, comparison rules, and stopping rule before the final run;
- distinguish exploratory, pilot, and confirmation data;
- plan and run independent randomized holdouts and network initializations for learned comparisons, using pilot variation to budget for precision. Give the individual runs, mean and spread, and the uncertainty and numerical evidence for paired differences under the [mandatory replication procedure](docs/evaluation_contract.md#replication-and-statistical-evidence);
- retain failed hypotheses and implementation defects in the record; and
- never let behavior agreement alone establish return, preference, causal, or human interpretability semantics.

At each checkpoint, audit work since the previous checkpoint, record the decision, revise later tasks when justified, set the next-task pointer, and stop. Keep early decisions in this file until Task 31 creates the claim ledger, then link them from the ledger.

---

# Completed foundation

## Initial policy-to-value pipeline

- [x] **1.** Add on-policy and off-policy tic-tac-toe state-space sampling utilities.
- [x] **2.** Implement a small tic-tac-toe MLP policy and training loop.
- [x] **3.** Freeze trained policies and generate configurable Monte Carlo value targets.
- [x] **4.** Implement and train `V_phi(s)` on rollout labels.
- [x] **5.** Add action agreement, top-k agreement, gameplay, and calibration evaluation.
- [x] **6.** Add `Q_phi(s,a)` recovery and compare it with successor-state `V` recovery.
- [x] **7.** Add tic-tac-toe symmetry augmentation/reduction.
- [x] **8.** Add CLI entry points for generation, training, and evaluation.
- [x] **9.** Port the environment/pipeline structure to Connect Four.
- [x] **10.** Document baseline reproducibility settings.

## Monitoring, checkpoints, and resumability

- [x] **11.** Standardize telemetry across policy, `V`, and `Q` runs.
- [x] **12.** Add append-safe CSV/JSONL telemetry backends.
- [x] **13.** Add training-curve plotting utilities.
- [x] **14.** Add periodic gameplay evaluation during training.
- [x] **15.** Add gameplay/score-over-time reporting.
- [x] **16.** Save human-readable gameplay samples at checkpoints.
- [x] **17.** Save periodic policy, `V`, and `Q` checkpoints.
- [x] **18.** Implement deterministic resume/continuation where feasible.
- [x] **19.** Add CLI support for monitoring/checkpoint workflows.
- [x] **20.** Add monitoring/checkpoint tests and smoke demos.

## PyTorch migration decision

- [x] **21.** Audit manual training and define PyTorch migration boundaries.
- [x] **22.** Record the PyTorch-first decision and compatibility constraints.

---

# First milestone — Exact tic-tac-toe reconstruction on the current backend

- [x] **60. Freeze the source policies, opponents, and pilot protocol.**
  - Define and save five original players. The **priority-rule player** takes an immediate win, blocks one, takes the center, takes a corner, or takes any legal cell, in that order. The **perfect-play player** chooses the best guaranteed outcome assuming the opponent always makes its best reply. The **missed-win player** deliberately takes the first move that does not win immediately when an immediate win is also available, otherwise it follows the priority rule. The **trained neural player** uses a network taught the priority player's choices on 528 boards and plays its highest-scoring legal move. These four players resolve ties by the lowest cell number, counting across rows from 0. The **randomized priority player** independently uses the priority rule with probability 3/4 on each turn and otherwise draws uniformly from legal cells.
  - Save four equally weighted opponent groups. One chooses a legal cell uniformly each turn. The second contains five untrained networks, each with fixed randomly initialized weights, choosing its highest-scoring legal cell with the lowest-numbered one breaking ties. The other groups are the priority-rule and perfect-play players. Reserve independent random seeds (integers that reproduce random choices) for confirmation.
  - Fix the opening, equal weights for playing as X and O, opponent weights, tie rules and numerical comparisons. **Move agreement** is the fraction of boards with the same chosen move. For a randomized source, **total variation distance** is half the sum of the absolute differences in legal-move probabilities, averaged over boards. Report equal weights per reachable board and weights proportional to the probability that the source reaches each board playing both sides. Keep rotations and reflections together when assigning boards to training, validation and test groups. Preserve choices for each orientation and give distinct board and visit counts.
  - Deliver a reproducible pilot manifest that identifies every source, opponent, split, game payoff, and continuation policy. Record how to reproduce both the full-board exact reference and the held-out learned comparison.
  - Completed 2026-11-17. Five sources, eight individual opponents, independent confirmation seeds, and 2,980 training, 760 validation and 780 test decision boards were fixed before the pilot. The reporting rules and measure descriptions were revised after data collection. [Study settings and definitions](experiments/tictactoe_pilot/manifest.json) · [Saved player weights](experiments/tictactoe_pilot/weights.json)
  - Rebuilt the checkpoints with `python scripts/freeze_tictactoe_pilot.py experiments/tictactoe_pilot/weights.json`. The protocol and network helpers are in `pilot_protocol.py` and `policy_mlp.py`, with coverage in `test_pilot_protocol.py`. The demo passed and all 50 tests passed on Windows after correcting the path separator assertion in `test_telemetry_io.py`.

- [x] **61. Measure exact reconstruction and playing strength across the tic-tac-toe graph.**
  - Enumerate every reachable nonterminal board and legal move. Compute exact continuation values for each frozen source, using both players' source policies in self-play and the existing payoff perspective. For stochastic play, integrate over legal moves with their probabilities. Verify successor `V` and direct `Q` agree under this deterministic transition and terminal-payoff convention.
  - On each board retain the source action or distribution, the exact behavioral decoder output, every return-maximizing move for the acting player, and the move selected by the fixed tie rule. Distinguish exact matches, alternative tied moves, and strictly better one-move deviations. For stochastic sources also record source probability mass outside the maximizing set.
  - Run the existing learned policy, `V`, and `Q` comparison on distinct held-out positions against those exact references. Generate each set of rollout labels with the very source being reconstructed, including the frozen learned policy. Report calibration and which actions change when learned values replace exact ones.
  - Play the **original source and each reconstructed policy** for whole games against the same opponents, openings, and seats. Report absolute win, draw, and loss probabilities per opponent and seat, expected game score `P(win) - P(loss)`, and paired differences from the source. Compute exact probabilities where the move distributions are known. For sampled games report counts and paired uncertainty, keeping opponent-network seeds distinct from game seeds. Include separate head-to-head rows against the source.
  - Publish a per-board table and a per-matchup table with source rows and both state weightings for fidelity. Include a worked board where the tie rule matters and a deliberate mistake where exact return maximization changes the move.
  - Completed 2026-11-17. Computing the expected payoff from the board after a move and computing it directly for the board and move gave a difference of zero on all 16,167 legal moves for each source. On the 780 equally weighted test boards, a network trained to copy the trained neural player's moves matched 709 (90.90%). A network trained to predict payoff from the resulting board matched 394 (50.51%). A network trained to predict payoff from the current board and move matched 414 (53.08%). [Pilot findings and worked boards](TICTACTOE_PILOT.md) · [Move comparisons](experiments/tictactoe_pilot/results/fidelity.csv) · [Game outcomes](experiments/tictactoe_pilot/results/matchups.csv)
  - `python scripts/run_tictactoe_pilot.py` generated the six result files. A fresh replay reproduced them byte for byte. The exact, recovery, and reporting code is in `pilot_exact.py`, `pilot_recovery.py`, and `pilot_metrics.py`. The demo passed and all 56 tests passed on Windows and Ubuntu, including `test_pilot_exact.py` and `test_pilot_results.py`. [Published fixture hashes](experiments/tictactoe_pilot/results/run.json)

## Checkpoint before the PyTorch migration

Treat the size of the latest tic-tac-toe training gains as provisional. The frozen player takes the lowest-numbered move that preserves the best outcome against perfect replies. The reconstruction scores each candidate move given the board and takes its highest-scoring move. Increasing its training set from 2,980 to 3,740 boards at the same number of training updates raised its average agreement with the frozen player from 96.92% to 97.78% on the same 780 equally weighted boards withheld from training. The increase was 0.85 percentage points with a standard error of 1.06 points (the sample standard deviation of the three paired differences divided by the square root of three). Each fit's agreement is an exact count on those boards. The uncertainty here concerns variation across training runs with this one player and board split. Task 62 plans independent repetitions. [Training-set comparison](TICTACTOE_CHOICE_TRAINING.md#how-much-does-the-number-of-distinct-training-boards-matter)

The neural follow-up verified the trained player's guaranteed outcome on every reachable decision board. It then sampled complete games under the fixed player and trained networks to predict normalized transition counts. It compared direct move selection with the expected learned utility of sampled plays using the same weights. Keep the empirical counts, coverage, paired decoders, different network inputs and separate payoff-trained reference in Tasks 62, 66 and 71 and in the independent confirmation. [Training procedure and side-by-side results](NEURAL_TICTACTOE_CONTROL.md)

On 2026-11-19 we compared starting-board rules. The frozen neural player takes the lowest-numbered move with the best guaranteed outcome on every decision board. At 8,192 observed source moves, favoring the least visited of 16 random legal starting positions increased direct move agreement for a network scoring a board and candidate move by 3.82 percentage points over ordinary random starts. The standard error of the mean difference across five paired fits on the same 780 test boards was 0.44 points. One start at each enumerated board reproduced the earlier 32-start move frequencies exactly for this player. The report gives the costs, tests on rarely reached positions, results for randomized choices and game outcomes. [Experiment and archived measurements](TICTACTOE_SAMPLING.md)

- [x] **Pilot checkpoint completed 2026-11-17.** On all 4,520 boards, choosing the move with the best exact return matched the perfect-play, missed-win, priority-rule and trained neural players on 100.00%, 37.70%, 75.93% and 56.62% of boards respectively. Weighting boards by visits in the source's own games gave 100.00%, 33.33%, 77.78% and 55.56%. For the randomized priority player the corresponding total variation distances were 0.2764 and 0.5381. The report gives the learned models' results on the same 780 test boards and the number reached by each source. [Move agreement and probability differences](TICTACTOE_PILOT.md#move-agreement-and-probability-differences)
  - For the frozen neural source, 1,094 of 4,520 exact choices differed only by a return tie, and 867 source moves had strictly lower return. Replacing exact scores with learned V restored the source move on 95 test boards and lost it on 145. The exact behavioral decoder matched all five source distributions. The fixed game payoff therefore explains move choice to different degrees across these policies. [Board-level attribution](TICTACTOE_PILOT.md#why-the-moves-differed)
  - The source weights were fixed in revision `eaf79b3`, and the measurements were first recorded in `bc74ccf`. Replaying the revised study preserved all previously measured values in the 240 move-comparison rows and all 900 game-outcome rows. The added payoff comparison measures the average points forgone by each player's chosen move relative to the best legal move, assuming the source plays both sides thereafter. An independent calculation from all 22,600 board records reproduced the two added averages for all 240 rows. All 58 software tests passed on Windows and Ubuntu, and the demo printed three sample boards, their payoffs and the chosen moves. [Reproducing the measurements](TICTACTOE_PILOT.md#reproducing-the-measurements)

---

# Phase 0 — Finish the PyTorch foundation

- [x] **23. Introduce minimal internal interfaces for PyTorch-backed models and training steps.**
  - Add explicit model, optimizer, batch, device, and prediction boundaries shared by policy, `V`, and `Q` without building a large framework.
  - Preserve pure data preparation and evaluation functions.
  - **Done when:** interfaces support the current one-hidden-layer models and are covered by focused shape/type tests.
  - Completed 2026-11-20. The shared model reads the original weight layout, accepts rows of board or board-and-move inputs, and exposes an update step that accepts the optimizer (the rule for changing weights). Tests cover all three input/output shapes, legal moves, scalar targets, CPU placement, 64-bit precision and independent weight snapshots. All 77 tests passed with `python -m pytest -q`, and `python scripts/demo_tictactoe.py` printed the three sample boards, payoffs and moves. [Model and training step](src/policy_value_isomorph/torch_mlp.py) · [Interface tests](tests/test_torch_mlp.py)

- [x] **24. Port policy, value, and Q MLPs to PyTorch with parity fixtures.**
  - Preserve public APIs, legal-action masking, perspective/sign conventions, and telemetry.
  - Keep the first architecture equivalent to the current tanh MLP.
  - Verify forward behavior and small deterministic training fixtures within declared tolerances. Replay the Task 61 frozen inputs and checkpoints to compare legal choices, ties, value signs, and resulting matchup scores across backends.
  - Completed 2026-11-20. The public trainers and prediction functions now use the shared model. For each of the three network types, the highest-scoring legal move for the player to act matched on 22,600/22,600 archived player–board cases. The maximum absolute win, draw or loss probability difference over 900 matchup rows was 2.22 × 10⁻¹⁶. A separate four-example training comparison measured a largest absolute weight change between implementations of 5.55 × 10⁻¹⁷ across 170 weights and biases. All 82 tests passed with `pytest -q`, including saved-weight replay and continuation from old and new checkpoints. The installed training command and `python scripts/demo_tictactoe.py` also ran. [Implementation, definitions and quantitative comparisons](PYTORCH_MIGRATION_AUDIT.md#replaying-the-frozen-tic-tac-toe-networks) · [Saved replay](experiments/tictactoe_pilot/torch_replay.json)

- [x] **25. Add configurable AdamW training through `torch.optim.AdamW`.**
  - Add device selection, dtype, seeding, and deterministic settings where available.
  - Expose optimizer parameters through existing CLI paths.
  - **Done when:** all three training paths run end to end and baseline commands are documented.
  - Completed 2026-11-20. All three trainers accept the same device, precision, seed, repeatability and optimizer settings. Their adaptive updates and losses were checked against PyTorch's own AdamW on three passes for each network. The command-line training example exercised all three paths. All 85 tests and the tic-tac-toe demo ran. [Configuration](src/policy_value_isomorph/training_config.py) · [Numerical tests](tests/test_adamw.py) · [Baseline command](README.md#pytorch-first-migration-decision-task-22)

- [x] **26. Evaluate Muon only after AdamW parity is complete.**
  - Keep this optional and config-gated; do not fork the training stack.
  - Compare maintenance burden, convergence, wall time, and final behavior on a frozen small benchmark.
  - **Done when:** retain or reject Muon with a recorded result; rejection completes the task.
  - Completed 2026-11-20. Compared AdamW with Muon on the hidden matrix in 24 CPU fits. Over four paired initializations, Muon changed average move agreement by +1.57, +2.08 and −2.88 percentage points for the move, board and board-and-move networks on 780 withheld boards. Retained the opt-in comparison. The report gives uncertainty, all losses, times and game outcomes. All 85 tests and the demo ran. [Benchmark, results and repeat command](experiments/optimizer_comparison/README.md)

- [x] **27. Migrate checkpoint/resume to PyTorch model and optimizer state.**
  - Version the artifact schema and provide a clear legacy policy.
  - Preserve latest/specified checkpoint behavior and telemetry continuation.
  - **Done when:** round-trip and interrupted-run tests pass for policy, `V`, and `Q`.
  - Completed 2026-11-20. Version 2 saves native PyTorch model and optimizer state, example order, random state, dataset identity and elapsed time. The interrupted and uninterrupted AdamW fits produced identical final weights, optimizer memory and subsequent losses for each of the three networks using both latest and named files. Historical JSON continuation also ran. All 92 tests and the demo passed. [Checkpoint implementation](src/policy_value_isomorph/checkpointing.py) · [Continuation tests](tests/test_training_resume.py) · [Resume commands](REPRODUCIBILITY.md#continuing-a-training-run)

- [x] **28. Expand tests and smoke demos for the PyTorch stack.**
  - Add CPU end-to-end tests for policy training, rollout labeling, `V`, `Q`, evaluation, and resume.
  - Verify telemetry paths on Windows and POSIX when porting the checkpoint stack.
  - Mark any GPU-only checks separately.
  - **Done when:** `pytest -q` and a documented smoke command pass from a fresh editable install.
  - Completed 2026-11-20. A short end-to-end program freezes a trained player, generates rollout labels with it, fits and resumes both payoff networks, and plays both seats. Tests read all three trainers’ checkpoints and both log formats through native paths. With fresh editable installations, Windows passed 93 tests and skipped the GPU check on its CPU-only PyTorch build. Ubuntu passed all 94, including the separately marked NVIDIA GPU check. The short program and the three-board demo ran on both platforms. [Runnable check](scripts/smoke_torch_training.py) · [Cross-platform tests](tests/test_torch_smoke.py)

- [x] **29. Update dependencies, README, reproducibility docs, and examples for the PyTorch-first stack.**
  - Replace stale “no neural nets/no dependencies” language in `AGENTS.md`, `DESIGN.md`, `REFERENCES.md`, and package metadata.
  - Document optional dependency groups planned for control, sequence, LLM, and visualization work.
  - **Done when:** a new contributor can reproduce the current baseline without relying on historical Task 1 instructions.
  - Completed 2026-11-20. Updated package metadata, contributor instructions, design, references, installation and reproduction examples. The guide identifies installed extras and future dependency groups separately. In a fresh Windows environment the documented editable installation, dependency check, train, evaluation, checkpoint/resume, short workflow and demo commands ran. The suite passed 93 tests with the one GPU-only check skipped. Ubuntu passed all 94 tests, including that check, during Task 28. [Quickstart](README.md#run-the-current-baseline) · [Reproduction guide and planned groups](REPRODUCIBILITY.md#dependencies-and-optional-groups)

## Checkpoint A — Backend and scope readiness

- [x] Audit Tasks 23–29, run the full suite, and freeze the package interfaces that the research phases may rely on. Confirm that the new philosophical stance does not require changing existing value-sign conventions before the formalism is written.
  - Completed 2026-11-20. Later experiments can rely on the documented calls for board representation, generating game-payoff labels, training and freezing players, selecting moves, evaluating games and continuing saved fits. Freezing now copies the player's weights. Connect Four now lets the caller identify whose win has a positive payoff, with X as the default. [Frozen interfaces and regression tests](CHECKPOINT_A.md)
  - Retain +1 for a win, 0 for a draw and −1 for a loss from one named player's viewpoint. For the tic-tac-toe rule that wins immediately, blocks a win, takes the center, takes a corner or takes any legal move, in that order with lowest-cell ties, changing that viewpoint and reversing the direction of selection changed 0 of 4,520 decisions. Playing forward and working backward from terminal boards gave identical payoffs on all 16,167 legal board–move pairs for each viewpoint. A move's observed share of visits measures how often the mover chose it. The checkpoint provides an implementation check for the payoff calculation. [Exact calculation](tests/test_pilot_exact.py)
  - Windows passed 96 software tests and skipped the one graphics-processor test on a central-processor-only installation. Ubuntu passed all 97, including that test. The three-board demo and short training workflow ran. Task 30 is next.

---

# Phase I — Freeze the research constitution and literature boundary

- [x] **30. Create `RESEARCH_STANCE.md`.**
  - State the value-first position, semantic ladder, bounded-interval affine collapse, loss/value duality, exact Boolean/readout recovery from real-valued computation, four levels of value form, and the distinction between existence, usefulness, identifiability, and mechanism.
  - Cross-link the companion `value_logic` project without making it a code dependency.
  - **Done when:** the document makes clear that reward nonuniqueness narrows a claim rather than refuting the base representation thesis.
  - Completed 2026-11-20. Defined the four interpretations of a score, the bounded-interval change of coordinates and the scope of behavioral existence. Adapted exploration and aim preservation for this project and linked the mandatory protocols from the contributor guide and README. [Research stance](RESEARCH_STANCE.md) · [Protocols](RESEARCH_PROTOCOLS.md)

- [x] **31. Create `CLAIM_LEDGER.md`.**
  - Give PV-H1–PV-H7 stable identifiers, scoped statements, dependencies and project impact. For mathematical claims state the proof obligation or counterexample. For empirical claims specify the measurements, their expected direction and magnitude, and how the estimates and their uncertainty bear on the claim.
  - Split broad theses into approximately 20 atomic claims.
  - Track exact behavioral representation, recovery from the supplied payoff, and recovery of a compact utility from choices as separately testable claims. Link each to its population, evidence, and possible negative result.
  - **Done when:** each empirical entry states its planned measurement or gives the measured size, uncertainty and scope of an observed effect.
  - Completed 2026-11-20. Recorded 21 scoped claims in seven families, with assumptions, dependencies, proof obligations and quantitative predictions. Linked the pilot and Checkpoint A and distinguished full-table imitation, supplied payoff and compact learned utility. [Claim ledger](CLAIM_LEDGER.md)

- [x] **32. Define the policy-access and value-semantics taxonomy.**
  - Create `docs/policy_value_taxonomy.md` covering deterministic action access, samples, probabilities/logits, constrained-choice access, rollout access, environment access, and white-box internals.
  - Define decoder, revealed, return, and mechanistic value artifacts.
  - **Done when:** every later adapter can declare capabilities without overloading “value function.”
  - Completed 2026-11-20. Defined seven forms of access and four score meanings. Documented how to declare what each procedure sees during fitting and deployed play, including controls for changed menus and source-assisted continuations. [Access and value taxonomy](docs/policy_value_taxonomy.md)

- [x] **33. Audit the primary literature and expand `REFERENCES.md`.**
  - Cover policy evaluation/improvement, policy distillation, inverse decision/reward modeling, maximum-entropy control, reward invariances, revealed preference/choice, value equivalence, imitation distribution shift, representation similarity, explainable RL, many-valued/fuzzy neural interpretations, and the historical activation/loss story.
  - Use primary papers and record exactly what is imported versus merely analogous.
  - **Done when:** each load-bearing concept in PV-H1–PV-H7 has a verified source or an explicit original-proof obligation.
  - Completed 2026-11-20. Audited primary work on decisions, imitation, reward ambiguity, explanation, neural representations and logic. Each of the seven claim families has a source boundary and a project-specific proof or measurement to pursue. [Annotated literature audit](REFERENCES.md)

- [x] **34. Freeze notation and the recovery contract.**
  - Create `formalism/00_notation.md` defining histories, candidate sets, policies, value forms, decoders, recovery procedures, equivalence, normalization, and `ValueArtifact`.
  - Include discrete, continuous, and sequence examples.
  - **Done when:** later formal files link to one authoritative notation source.
  - Completed 2026-11-20. Fixed terminology for histories, measures, decoders, menu-relative equivalence and utility. Specified the recovery record and worked through discrete, continuous and sequence inputs. Linked the existing formal notes to the authoritative notation. [Notation and recovery contract](formalism/00_notation.md)

- [x] **35. Define numerical comparisons for imitation, playing strength and interpretability.**
  - In `docs/evaluation_contract.md` define three decisions in advance. For **fidelity**, use held-out action agreement for deterministic sources and mean total variation distance between legal action distributions for stochastic sources. Also report ties, action gaps, cross-entropy and support violations where applicable.
  - For **playing strength**, rank by expected game payoff against the predeclared opponent mix. Publish the separate ranking by win probability, plus per-opponent, per-seat and head-to-head results. Deploy each recovered policy for the whole game. One-step return under the source continuation is a separate measurement.
  - For **interpretability**, measure how accurately an explanation predicts new source choices after moves are removed or outcome probabilities change. Compare with the source network's raw move scores, a model trained to copy its moves, and a simple decision rule given the same information. Report prediction error, explanation size, and variation across independent fits for each. Use the measured trade-offs to explain a choice of formulation.
  - Specify the held-out populations, paired differences (measurements made on the same positions or opponents), sampling uncertainty, and how exact ties will be reported for each objective. Relate differences in move order, score magnitude and score patterns across nearby boards to these measurements. Claims about human usefulness or internal mechanism require their own evidence.
  - Completed 2026-11-20. Defined separate prospective rankings for imitation, points per game, win probability and predictions of changed choices. Fixed comparison players, populations, weights, tie handling, matched access and paired uncertainty. [Evaluation contract](docs/evaluation_contract.md)

- [x] **36. Produce a small hand-worked policy/value atlas.**
  - For one tic-tac-toe state, manually show the source action, all legal alternatives, exact/rollout/revealed values, action gaps, normalizations, and one softmax completion.
  - **Done when:** the example exposes every ambiguity the formalism must handle before more code is written.
  - Completed 2026-11-20. Worked through every legal move and complete continuation on one board. The source picks cell 5 before 8 before 2 on that menu. Cells 2 and 5 both win when two copies of the source continue. Under uniformly random legal replies by both seats their win probabilities are 1 and ½. Normalized counts, restricted-menu rankings, sampled choices and VNM complete-play utilities give distinct comparisons. [Hand-worked example](docs/hand_worked_atlas.md) · [Executable verification](tests/test_hand_worked_atlas.py)
  - Phase I verification. For each of Tasks 30–35 the Windows suite ran 96 tests successfully and skipped the graphics-processor test, and the three-board demo ran. With the Task 36 example included, `python -m pytest -q` passed 97 tests on Windows with that one skip and all 98 on Ubuntu, including the graphics-processor test. `python scripts/demo_tictactoe.py` printed all three sample boards, payoffs and moves. The exact atlas calculations cover one illustrative position. Checkpoint B is pending.

## Checkpoint B — Thesis and notation freeze

- [x] Reviewed Tasks 30–36 on 2026-11-20. The proof plan covers exact encoding, limits on sharing board scores, equivalence under declared queries, expected utility, and stability of decoded behavior. Each is a planned obligation with assumptions and limiting examples. [Frozen proof plan](CHECKPOINT_B.md#proofs-to-pursue)
  - The minimum game comparison retains tic-tac-toe, Connect Four and 4×4 Reversi. Compare direct and expected-utility choices from the same fitted networks, with separate measurements for imitation, full-game performance and predicting fresh choices under changed conditions. Separate known game points, utility inferred from choices and claims about internal causes. [Experiment decisions](CHECKPOINT_B.md#minimum-experiments)
  - Corrected an unsupported ranking of fitted methods and a sign error in the definition of energy. Recounting the fixed-rule tic-tac-toe pilot gave 853 disagreements at equal return and 235 at lower return among 4,520 boards for the win/block/center/corner player defined in the review. Task 37 is next. [Findings, evidence and verification](CHECKPOINT_B.md)

---

# Phase II — Prove the value-form and equivalence results

- [x] **37. Prove finite deterministic policy-to-score representation.**
  - For finite feasible action sets and deterministic `P`, construct an exact real action-score representation with fixed tie-breaking.
  - Characterize the encoder image and inverse decoder.
  - **Done when:** theorem, proof, examples, and executable finite tests agree.
  - Completed 2026-11-20. Characterized the canonical indicator tables, their inverse and every score tie that preserves a chosen move. [Statement and checks](formalism/37_finite_choices.md). Verified with the executable examples, the three-board demo and the full Windows suite (97 passed, 1 skipped).

- [x] **38. Prove discrete stochastic policy-to-log-score representation.**
  - Represent a stochastic policy by logits/energies up to state-dependent additive constants; handle zero support with extended reals or a declared approximation.
  - State the role of temperature.
  - **Done when:** softmax recovery and invariance properties are proved and tested.
  - Completed 2026-11-20. Derived the score family for a fixed temperature and base measure, including zero support and a finite-score approximation with explicit probability error. [Statement and checks](formalism/38_random_choices.md). Verified with the executable examples, the three-board demo and the full Windows suite (97 passed, 1 skipped).

- [x] **39. Extend exact representation to deterministic metric-action policies.**
  - Use a score equal to negative distance or an energy equal to positive distance and state assumptions for unique decoding, measurability, and candidate restriction.
  - **Done when:** finite-dimensional continuous-action examples and edge cases are explicit.
  - Completed 2026-11-20. Proved unique distance decoding and quantified the error from restricting the candidate set, including absent maxima and measurability conditions. [Statement and checks](formalism/39_metric_actions.md). Verified with the executable examples, the three-board demo and the full Windows suite (97 passed, 1 skipped).

- [x] **40. Prove action-value to state-value lifting.**
  - Show how `Q(h,a)` can be represented as state value on an action-augmented history or successor object.
  - State when an ordinary `V(h)` plus a transition/action harness is sufficient.
  - Characterize when one score per resulting board can reproduce every source choice under a fixed rule for ties. Give an exact example and a counterexample with conflicting move orders. In the counterexample, give the highest attainable fraction of reproduced moves or bounds on it. Compare with scores that also take the action as input.
  - **Done when:** the theorem covers the current deterministic game convention and a general history-based form.
  - Completed 2026-11-20. Separated exact score lifting from recovering the same choice. Characterized finite successor feasibility with strict and weak comparisons and bounded a conflicting example exactly. [Statement and checks](formalism/40_successor_scores.md). Verified with the executable examples, the three-board demo and the full Windows suite (97 passed, 1 skipped).

- [x] **41. Define decoder-relative value equivalence and prove the quotient result.**
  - Two values are equivalent when every declared decoder/query consumer sees the same result.
  - Prove that exact representations factor through the response quotient and identify common invariant transformations.
  - **Done when:** deterministic argmax, softmax with known temperature, and threshold consumers have separate examples.
  - Completed 2026-11-20. Identified the response quotient and the inverse on its attainable responses. Different consumers preserve different information. [Statement and checks](formalism/41_response_equivalence.md). Verified with the executable examples, the three-board demo and the full Windows suite (97 passed, 1 skipped).

- [x] **42. Prove normalization and scale/temperature lemmas.**
  - Analyze additive anchors, positive affine transforms, rank/quantile normalization, and the equivalence between value scale and softmax temperature.
  - **Done when:** the project has a justified comparison protocol rather than raw-output RMSE between arbitrary gauges.
  - Completed 2026-11-20. Proved the effects of offsets, scale, temperature and rank normalization on choices, probabilities and lotteries. [Statement and checks](formalism/42_score_units.md). Verified with the executable examples, the three-board demo and the full Windows suite (97 passed, 1 skipped).

- [x] **43. Prove revealed ranking recovery from constrained choice sets.**
  - If a deterministic policy chooses the unique maximum of one stable ordering from every offered finite subset, prove that pairwise or elimination queries recover the total order.
  - Record consistency tests and counterexamples when context effects violate the assumption.
  - **Done when:** this yields an implementable black-box preference-probing algorithm.
  - Completed 2026-11-20. Proved pairwise and elimination recovery under a stable strict order, with query counts and explicit tests for context effects. [Statement and checks](formalism/43_menu_queries.md). Verified with the executable examples, the three-board demo and the full Windows suite (97 passed, 1 skipped).

- [x] **44. Prove score-difference recovery for soft/stochastic choice.**
  - Under a declared Luce/softmax model, recover pairwise score differences from probability or repeated-choice ratios.
  - Separate ordinal recovery, cardinal differences, unknown temperature, and finite-sample uncertainty.
  - **Done when:** exact and sampled fixtures reproduce the derivation.
  - Completed 2026-11-20. Derived adjusted log odds and connected-menu identifiability. Checked exact probabilities and finite repeated draws with uncertainty. [Statement and checks](formalism/44_probability_ratios.md). Verified with the executable examples, the three-board demo and the full Windows suite (97 passed, 1 skipped).

- [x] **45. Formalize expected utility over trajectories and its limits for imitation.**
  - Define `Q_U^κ(s,a) = E[U(trajectory) | s,a,environment,κ]` with a declared continuation rule, horizon, information, player perspective and evaluation distribution. Derive the current rollout target as a special case. Compare a supplied game payoff with a single consequence utility inferred from choices.
  - For deterministic sources establish when exact expected-utility maximization reproduces the action under the declared tie rule. For stochastic sources derive the best distributional match possible when choices must stay within the maximizing set. Compare specified tie mixing and random utility with soft choice, whose additional preference over choice distributions gives the objective `E_q[Q] − T KL(q || μ)`.
  - Give finite examples of an exact match, a missed win under the game payoff, and two actions inducing the same consequence lottery. Show how restrictions on the information available to the utility change what the policy can reveal.
  - Completed 2026-11-20. Characterized deterministic and stochastic recovery from shared utilities. Derived the unavoidable probability discrepancy and the temperature-sampling objective. [Statement and checks](formalism/45_expected_utility.md). Verified with the executable examples, the three-board demo and the full Windows suite (97 passed, 1 skipped).

- [x] **46. Prove stability bounds linking value error, action gaps, and policy agreement.**
  - For a unique best legal move, show why an action gap larger than twice the largest per-action score error on the board preserves that move. Give examples where the same mean squared error preserves or reverses a ranking. Treat ties explicitly.
  - Bound or exhibit the sensitivity of soft-choice probabilities to score error at fixed temperature and base measure. State which bounds concern agreement with the exact decoder and when that decoder also matches the source. Test the finite examples against the diagnostics planned in Task 67.
  - Completed 2026-11-20. Proved deterministic margin and probability-shift bounds, including exact ties. Compared equal squared errors with different move effects. [Statement and checks](formalism/46_stability.md). Verified with the executable examples, the three-board demo and the full Windows suite (97 passed, 1 skipped).

- [x] **47. Build the constructive non-identifiability suite.**
  - Include equivalent argmax scores, unknown softmax temperature, unqueried alternatives, reward shaping/return ambiguity, insufficient state, and off-support behavior.
  - For each case, record the stronger interpretation that fails and the value-form result that survives.
  - **Done when:** future work cannot mistake one counterexample for a refutation of PV-H1.
  - Completed 2026-11-20. Constructed six pairs of indistinguishable explanations and recorded what each preserves, what is hidden and which extra observations can help. [Statement and checks](formalism/47_ambiguities.md). Verified with the executable examples, the three-board demo and the full Windows suite (97 passed, 1 skipped).

- [x] **48. Implement executable formal fixtures.**
  - Add a small exact module and tests for Tasks 37–47, independent of neural training.
  - **Done when:** one command checks every finite theorem example and normalization invariant.
  - Completed 2026-11-20. Unified executable examples and independent enumeration checks in a standard-library verification command. Linked theorem results to the claim ledger. [Statement and checks](formalism/48_finite_checks.md). Verified with the executable examples, the three-board demo and the full Windows suite (107 passed, 1 skipped, 11 subtests passed).

## Checkpoint C — Formal spine audit

- [x] Adversarially check every proof, boundary convention, and use of “isomorphism.” Freeze the exact positive theorem claims and the quotient language before building the generalized recovery API.
  - Completed 2026-11-20. The review fixes the reversible correspondence between groups of scores giving the same observable answers and the answer patterns themselves. It corrects the assumptions for sharing a board payoff and for interpreting repeated random choices. On all 4,520 tic-tac-toe decision boards the archived player chose the lowest-numbered move giving the best guaranteed outcome. Three distinct scores are necessary and enough to copy it with lowest-cell ties, compared with seven when each winner must lead outright. [Decision, counts, assumptions and verification](CHECKPOINT_C.md)

---

# Phase III — Build the generalized recovery and comparison framework

- [x] **49. Define the `PolicyAdapter` protocol.**
  - Support history encoding, feasible/candidate actions, deterministic action, sampled action, optional probabilities/logits, optional constrained choice, optional transition/rollout, and optional internals.
  - **Done when:** tic-tac-toe and Connect Four satisfy the protocol without changing their game logic.
  - Completed 2026-11-20. Both game adapters preserve the existing legal moves and transitions and distinguish observed source queries from derived choices. [Implementation](src/policy_value_isomorph/policy_adapter.py) · [Checks](tests/test_policy_adapter.py). Full Windows suite: 110 passed, 1 skipped, 11 subtests passed. Three-board demo verified.

- [x] **50. Define `RecoveryContract` and `ValueArtifact` dataclasses.**
  - Record semantics level, access mode, query/state distribution, candidate generator, decoder, normalization, provenance, uncertainty, and supported scope.
  - For game artifacts link the frozen source, utility specification, continuation and opponent policies, tie or mixing rule, temperature, split, and opponent-panel manifest to the evaluation rows.
  - **Done when:** artifacts are serializable and reject semantically incomplete combinations.
  - Completed 2026-11-20. Validated provenance, source access, score units, legal support, evaluation links and the rules for complete-play utility. [Implementation](src/policy_value_isomorph/recovery_contract.py) · [Checks](tests/test_recovery_contract.py). Full Windows suite: 111 passed, 1 skipped, 11 subtests passed. Three-board demo verified.

- [x] **51. Implement exact decoder-value encoders.**
  - Add deterministic indicator/gap scores, stochastic log scores, and positive-distance energies minimized over metric actions.
  - **Done when:** round-trip tests recover the source behavior exactly on supported domains.
  - Completed 2026-11-20. Checked deterministic choices, exact zero probability under exponential sampling and minimum-distance actions. [Implementation](src/policy_value_isomorph/score_encoding.py) · [Checks](tests/test_score_encoding.py). Full Windows suite: 112 passed, 1 skipped, 11 subtests passed. Three-board demo verified.

- [x] **52. Implement policy-to-score distillation.**
  - Train value/action-score networks directly from actions, probabilities, logits, or pairwise choices according to access level.
  - **Done when:** each supervision mode is a separate named recovery method with matched evaluation.
  - Completed 2026-11-20. Added four named training objectives with common candidate and evaluation handling and final training losses. [Implementation](src/policy_value_isomorph/distillation.py) · [Checks](tests/test_distillation.py). Full Windows suite: 113 passed, 1 skipped, 11 subtests passed. Three-board demo verified.

- [x] **53. Implement return evaluation and fitting a compact trajectory utility.**
  - Reuse the exact tic-tac-toe reference and compare Monte Carlo and optional bootstrapped estimates under the same payoff and continuation. Expose the induced outcome lotteries so a new utility can be evaluated without summing continuation values along a trajectory.
  - Fit one nonconstant utility shared across boards to training choices under a declared decoder. Start with anchored win/draw/loss utilities and a small prespecified extension such as game length. Restrict inputs to consequences and publish the features, parameter count, scale anchors and policy-independent tie rule. Keep source actions and board identities out of the utility inputs.
  - Verify the implementation on a source with a known utility and on choices the restricted family cannot explain. Retain multiple compatible utilities or bounds when the observations admit them. Task 71 tests predictive value on held-out choices.
  - Completed 2026-11-20. Exposed exact and sampled outcome-and-duration distributions and fitted anchored common utilities with explicit ambiguity. [Implementation](src/policy_value_isomorph/consequence_utility.py) · [Checks](tests/test_consequence_utility.py). Full Windows suite: 116 passed, 1 skipped, 11 subtests passed. Three-board demo verified.

- [x] **54. Implement constrained-choice and active preference probing.**
  - Recover action rankings from masked candidate sets; add deterministic consistency diagnostics and a stochastic pairwise model.
  - **Done when:** the probe budget and query history are part of the artifact.
  - Completed 2026-11-20. Retained the query budget and every response, quantified ordering conflicts and estimated pairwise choice odds. [Implementation](src/policy_value_isomorph/preference_probes.py) · [Checks](tests/test_preference_probes.py). Full Windows suite: 117 passed, 1 skipped, 11 subtests passed. Three-board demo verified.

- [x] **55. Implement candidate and neighborhood generators.**
  - Cover legal discrete actions, nearby reachable states, sampled continuous actions, and generated sequence candidates.
  - **Done when:** candidate-generation bias is measurable and reproducible.
  - Completed 2026-11-20. Added reproducible legal, reachable, continuous and sequence candidates with omitted mass or distance diagnostics. [Implementation](src/policy_value_isomorph/candidate_sets.py) · [Checks](tests/test_candidate_sets.py). Full Windows suite: 118 passed, 1 skipped, 11 subtests passed. Three-board demo verified.

- [x] **56. Implement value alignment and canonicalization.**
  - Support anchor subtraction, standardized/robust scale, affine fit to shared anchors, isotonic/rank alignment, and temperature-aware alignment.
  - **Done when:** comparison refuses raw cardinal metrics across incompatible gauges.
  - Completed 2026-11-20. Implemented shared anchors, scale, monotone and temperature transformations and enforced comparable units for numerical differences. [Implementation](src/policy_value_isomorph/score_alignment.py) · [Checks](tests/test_score_alignment.py). Full Windows suite: 119 passed, 1 skipped, 11 subtests passed. Three-board demo verified.

- [x] **57. Implement the multi-axis value comparison suite.**
  - Implement Task 35's fidelity and strength measures, including a source row, absolute rates and paired differences. For return models recompute residual error at each saved checkpoint on fixed training targets and error on held-out boards with exact targets. Log action disagreement, action gaps and matchup outcomes at the same checkpoint.
  - Retain within-state rank correlations and top-k overlap, aligned cardinal error, local geometry, return calibration, and counterfactual prediction scores. Each metric declares its population, invariances, access requirements, and units.
  - Completed 2026-11-20. Combined source-relative imitation and game outcomes with checkpoint errors, ranking, geometry, calibration and changed-choice measures. [Implementation](src/policy_value_isomorph/comparison_suite.py) · [Checks](tests/test_comparison_suite.py). Full Windows suite: 121 passed, 1 skipped, 11 subtests passed. Three-board demo verified.

- [x] **58. Build the repeated-recovery experiment orchestrator.**
  - Factor seeds for data, rollouts, initialization, optimizer order, architecture, and candidate generation.
  - Store manifests and pairwise/barycenter comparison tables.
  - **Done when:** a small matrix resumes safely and detects accidental seed reuse.
  - Completed 2026-11-20. Stored independently factored seeds, resumable run manifests and pairwise and mean-distribution comparisons. [Implementation](src/policy_value_isomorph/recovery_matrix.py) · [Checks](tests/test_recovery_matrix.py). Full Windows suite: 122 passed, 1 skipped, 11 subtests passed. Three-board demo verified.

- [x] **59. Build the first `ValueAtlas` reporting API.**
  - Emit per-context action tables, value gaps, uncertainty across recoveries, local state/action neighborhoods, and source-policy comparison.
  - **Done when:** a deterministic policy yields more inspectable information than a single chosen action.
  - Completed 2026-11-20. Added per-context move comparisons with gaps, across-fit variation, neighborhoods and probabilities from the original player. [Implementation](src/policy_value_isomorph/value_atlas.py) · [Checks](tests/test_value_atlas.py). Full Windows suite: 123 passed, 1 skipped, 11 subtests passed. Three-board demo verified.

## Checkpoint D — Infrastructure and experiment freeze

- [x] Validate Tasks 49–59 against the saved Task 61 study. Report copying the original player's moves and winning games in the same tables for the original player, the highest immediate score, and the move with the highest average whole-game score.
  - Completed 2026-11-20. Replayed all 240 original move-comparison rows, 900 game rows and 90 payoff comparisons. For networks trained to predict observed move frequencies, replayed another 172 move and 1,290 game rows. Corrected the denominator for reporting a randomized player's forced moves and preserved raw fitted count estimates for diagnosing disagreements. [Review, results and reproduction](CHECKPOINT_D.md)

---

# Phase IV — Exact discrete-domain recovery and convergence experiments

Tasks 60–61 run before the backend migration. Use their graph, manifests, and pilot findings to design independent confirmation runs here.

- [x] **62. Freeze the first confirmation protocol.**
  - Carry forward the [tic-tac-toe starting-position comparison](TICTACTOE_SAMPLING.md). Reserve games starting from the natural opening and games starting from positions generated by legal play at varied depths. Compare uniform draws from those candidates with preference for the least observed among several candidates. Count only source moves. Fix the budget for starting-position generation, source observations, validation and independent repeats per board. Report distinct boards observed, fractions of normal play represented, agreement on common, rare and unreachable positions under the declared opponents, and error in move probabilities for randomized sources. Report uncertainty across independent collections and fits. In a game small enough to enumerate, include one start at each training board as a reference for deterministic players.
  - Extend the pilot with independently initialized source and opponent networks, randomized players with known move probabilities, and players whose choice ordering depends on context. Before collecting confirmation data, specify the quantities and differences to estimate, board and opponent weights, numbers of simulated games and requests for source choices, independent repetitions, and how to estimate uncertainty. Fix the data-collection budget in advance.
  - Lock the three Task 35 selection rules. Match deployable models on available information, training positions, and capacity or compute budget where feasible. Record extra access such as logits or an environment model. Select checkpoints, utility features, temperatures and other settings on validation data. Reserve the test split and held-out interventions for the final comparisons.
  - Specify the common direct and VNM comparisons in Task 81b before collecting the new tic-tac-toe results. Set repetition counts using the precision expected for paired differences in agreement, win rate and points. Record the independent sources, board collections, fits, evaluation positions, opponents and seat pairs needed to reproduce each difference. Tasks 73 and 81a set their game-specific sampling plans before evaluating those games.
  - Deliver a numerical budget for independent random board partitions, original-player initializations and recovery-network initializations per partition. Simulate the planned comparisons over plausible variation, including overlap between partitions. Specify the desired interval half-width in the outcome's units, expected precision and power, the comparison reference, and which tests receive a joint adjustment. The run tasks execute the selected design and report the repeat counts actually obtained.

  - Completed 2026-11-20. Fixed 32 independently trained sources, two random holdouts and two network initializations per holdout. [Frozen design and simulated precision](PHASE_IV_PROTOCOL.md)

- [x] **63. Run exact decoder-score recovery baselines.**
  - Report exact behavioral encoding and learned score distillation side by side, with access to the source at inference identified. Add the frozen source as the reference row for both game strength and fidelity. Report approximation error on unseen boards at matched training budgets.

  - Completed 2026-11-20. Trained 32 optimal sources and 256 behavior imitators across 64 board splits and two source classes. Retained per-run probabilities and both-seat evaluations.

- [x] **64. Run constrained-choice ranking recovery.**
  - Measure query complexity, ordering recovery, inconsistency diagnostics, and active-vs-random probing.
  - **Done when:** the report gives the fraction of alternative move pairs whose order was recovered, the number left undetermined and the number of requests for source choices.

  - Completed 2026-11-20. Queried two menu rules on 32 withheld boards per split, with three query methods and three budgets. Saved every offered menu, response, determined pair, conflict count and comparison against the original full-menu ranking.

- [x] **65. Run stochastic/log-score recovery.**
  - Compare access to true probabilities or logits with repeated action samples at fixed query budgets. Include a mixture with zero support on a legal action and one that gives positive mass to a lower-return move. Check exact log-score recovery with the declared support, base measure, and temperature.
  - Compare full legal distributions using total variation and source-to-recovered KL, reporting infinite KL when source support is missed. Report conditional probabilities and calibration by board. Independent draws can disagree even when distributions match exactly.

  - Completed 2026-11-20. Compared exact log probabilities and two estimates at four budgets, for full and restricted probability support on all withheld boards. Saved counts, infinite log errors and the independent opening-coverage comparisons.

- [x] **66. Compare behavior and gameplay under exact and learned return values.**
  - Compare the raw behavioral decoder with greedy expected game utility on identical boards and matchups. Score exact returns, rollout estimates before fitting, learned successor `V`, and learned direct `Q` on all legal alternatives. Sweep rollout budgets on on-policy and off-policy positions. Include exact best-response game scores against known individual opponents as strength references and record the opponent information they require.
  - Give per-source counts for each Task 61 disagreement category and the average payoff forgone. Measure how often estimated scores restore or lose the source's move. Publish original and recovered win probabilities, paired game-score differences, move agreement or total variation distance, and return errors. Report values and differences for both equal board weights and weights proportional to the source's visits.
  - Run the tic-tac-toe part of Task 81b on the networks fitted to observed move frequencies. Save both selection rules' predictions and their game results on the same cases for later comparison across games. Report the game-payoff fits separately.

  - Completed 2026-11-20. Compared each fitted V and Q under direct choice and six VNM rules, plus exact and sampled game points, game-point networks and opponent-specific best replies. All primary fits and per-board choices, errors, examples and seat results are archived.

- [x] **67. Measure how residual training error affects fidelity and playing strength.**
  - The 2026-11-20 tic-tac-toe investigation compared losses, inputs and tie handling on two board partitions. With the frozen neural player that chooses the earliest cell preserving its best guaranteed outcome, a network using board and move geometry reached 96.45% direct move agreement on 780 withheld boards, up from 83.72%. Extending three fits to 120 passes recovered all 2,980 training moves in each and averaged 96.92% on those withheld boards. Carry forward the separate measurement of same-board fit, withheld-board prediction, moves corrected or lost by VNM expected-utility selection, and game outcomes. Repeat on independently trained sources with other tie conventions. [Training losses, example count predictions and results](TICTACTOE_CHOICE_TRAINING.md)
  - At fixed training data and targets, compare checkpoints and model capacities across independent seeds. In separate paired sweeps vary data coverage or rollout budget while holding evaluation boards and opponents fixed. Plot fidelity and game score against training residual and held-out exact-target error. Break down move disagreements by the exact best-to-runner-up action gap.
  - Include a zero-estimation-error reference. Perturb exact scores at matched error magnitudes with a common offset or a change that crosses an action margin. This isolates the effect of ranking errors from correlations along training. Track probability shifts under soft choice at fixed temperature.
  - Report the size and direction of the change in move agreement or probability distance for each reduction in training error. Include variation in estimated returns, error on unseen boards, and variation across fits in rankings, values on the same scale and score patterns across nearby boards.

  - Completed 2026-11-20. Measured 1, 16 and 256 full-batch weight updates and the limiting solution at two widths, plus paired reductions in training coverage, across-fit rankings and neighboring-board score changes. [Training and held-out curves](experiments/phase_iv/training_curves.png)

- [x] **68. Establish attainable fidelity and explain the gaps for each formulation.**
  - For every score family and decoder in the game comparison, separate best validation-selected performance on held-out data, fidelity with its exact scores, and any certified optimum within that family. Compute a finite optimum or give justified bounds where possible. Label unresolved gaps and record when independent recoveries converge to different aligned solutions.
  - Include exact encoding controls and constructive limits. For a stochastic source `P`, the best deterministic action has total variation error `1 - max_a P(a|s)` on that board. A mixture restricted to expected-utility maximizers must miss at least the source mass outside that set. A fixed tie or temperature rule can impose further error.
  - Measure the reduction and remaining gap as training data, simulated games, network size, or training time increases. Derive bounds from indistinguishable inputs, shared resulting boards, restricted utility features, unobserved moves, conflicting rankings, or restrictions on move probabilities. Quantify the change in fit when each assumption changes and record what extra information the method uses.

  - Completed 2026-11-20. Constructed board scores copying every one of the 4,520 decisions for each of 32 sources. Measured incompatible frequency targets, their irreducible squared error, full-information VNM comparisons and distributional bounds. [Finite counts per player](experiments/phase_iv/finite_bounds.jsonl.gz)

- [x] **69. Produce exhaustive value-atlas visualizations.**
  - Show action values, runner-up gaps, nearby reachable-state values, uncertainty, and disagreement clusters on the exact state graph.
  - **Done when:** examples include both clear and ambiguous “what P likes” cases.

  - Completed 2026-11-20. The [interactive atlas](experiments/phase_iv/atlas.html) opens every reachable decision for one frozen player, with the observed counts, four fits, gaps and legal successors. Verified all 4,520 entries and the search, scoring-rule, gap and successor controls.

- [x] **70. Test value-derived stochastic completions.**
  - Cross deterministic and stochastic sources with greedy and temperature-based decoding of raw scores, fixed-payoff returns, and fitted expected utilities. Sweep temperature with score scale and base measure recorded. Include the low-temperature limit, ties, support masks, and a validation-selected temperature.
  - For a known stochastic source, compare each score with the score predicted by its move probability. In `S(s,a) = T log(P(a|s)/μ(a|s)) + c(s)`, `S` is the score, `P` the source probability, `μ` the reference move weight, `T` a shared positive temperature governing the spread of choices, and `c` an offset common to that board's moves. On moves with positive probabilities and weights report score residuals and the resulting probability differences. Report probability mass assigned or omitted where the sets of possible moves differ. Compare a network that predicts expected utility directly with one that predicts outcome probabilities and averages their utilities.
  - Compare these distributions with classical expected-utility choice under a specified tie mixture and one declared random-utility model that samples a utility then maximizes its expectation. Report distributional fidelity, win probability and game score for each, with uncertainty across independent recoveries.

  - Completed 2026-11-20. Measured highest-score, equal-best and temperature-sampled moves for fixed and randomized original players, including fitted continuations, support restrictions, direct payoff prediction, outcome probabilities and a mixture of complete-game utilities. Saved point estimates by split and initialization.

- [x] **71. Measure how closely a compact utility predicts held-out choices over moves and lotteries.**
  - Compare direct scores, the supplied payoff, and the shared utility fitted in Task 53 at matched access and budgets. Measure the change in held-out fidelity and game performance from requiring scores to factor through expected utility. Report utility complexity and stability up to the allowed normalization.
  - Before querying the source, predict its response to action removal, controlled policy edits, and changed consequence lotteries, such as a sure draw versus a specified win/loss gamble. Define how the source can observe and choose between each offered alternative. Use explicit lottery-choice fixtures when an ordinary board policy lacks that interface. Report which comparisons the original source actually supports.
  - Compare predictions under changed conditions with direct scores and simple decision rules. Include policies generated from a known utility and deliberately incompatible choices. Measure errors in known utility trade-offs after aligning scale and offset. Record equivalent explanations and the change in prediction error when applying each fitted utility in a new setting.

  - Completed 2026-11-20. Recorded predictions before fresh restricted-menu and edited-priority answers. On separate lottery players measured agreement after changed odds, changed presentation order and transfer to the other player. Saved per-case predictions and actual responses.

- [x] **72. Publish the finite-domain result report.**
  - Publish a machine-readable table by source, score, decoder, access, and budget. Link the opponent/seat results, error and action-gap curves, fidelity bounds, counterfactual predictions, representative atlases, and negative results to the claim ledger.
  - For each of the three goals in Task 35, give all methods' measured values, differences on the same cases, and applicable uncertainty. Name the formulation and move rule favored by each objective with the size of its advantage or disadvantage. Include the source, ties, uncertainty in rankings, and trade-offs between goals.

  - Completed 2026-11-20. Published the comparisons for copying, playing strength and predicting changed choices across 32 original players, 64 randomized partitions and two independent fits per partition. The report includes exact representation results, uncertainty on paired changes, training losses, disagreement examples and per-opponent games. [Report](PHASE_IV.md) · [Data and reproduction](experiments/phase_iv/README.md)

## Checkpoint E — First research adjudication

- [x] Answer the original README question for each policy class and state weighting. Record which limits are structural, which shrink with training, and which remain open. Use the three objective-specific results from Task 72 to select methods for Connect Four and 4×4 Reversi, including a direct behavioral control and an expected-utility comparison.
  - Carry the full Task 81b direct and VNM pairs forward. Use the objective rankings to choose additional methods.
  - Completed 2026-11-20. Replayed the frozen choices with equal-board and original self-play weights. The preferred way to copy a player changed with the positions counted. Selected the move imitator, direct board-and-move scores, and discounted whole-game scores for distinct aims, with all paired direct and expected-utility comparisons retained for both games. [Review and method choices](CHECKPOINT_E.md) · [Reproducible differences across 32 original players](experiments/checkpoint_e.json)

---

# Phase V — Interpretive leverage in larger neural game policies

- [x] **73. Establish PyTorch Connect Four policy/value baselines.**
  - Completed 2026-11-22. Froze the sampling plan, trained two Connect Four teacher families and saved each original's game outcomes by opponent and seat before recovery. [Design](PHASE_V_PROTOCOL.md) · [Originals](experiments/phase_v/sources.json)
  - Freeze source networks of different strengths and include both greedy and stochastic sources. Adapt the Task 60 opponent protocol to Connect Four, including uniform random legal play and independently seeded untrained neural opponents. Record each source's absolute W/D/L by seat with uncertainty before evaluating its reconstructions.
  - Set the Connect Four source, opening, opponent and repetition counts for the paired comparisons in Tasks 74 and 81b before evaluating the fits.

- [x] **74. Recover multiple value forms from each neural policy.**
  - Completed 2026-11-22. Fitted board scores, board-and-move scores, imitators, revealed rankings and payoff controls. Saved curves, complete-play comparisons and finite-board bounds. [Methods and losses](PHASE_V.md#fitting-error-and-individual-mistakes) · [Bounds](experiments/phase_v/bounds.json)
  - Repeat the selected direct-score, revealed-value, and supplied or fitted expected-utility comparisons on common positions and against the Task 73 panel. Include achievable fidelity by access and compute budget, residual-error curves, and whole-game outcomes. Identify which tic-tac-toe exact bounds transfer and where only sampled estimates are available.
  - Run the common direct and VNM pairs from Task 81b for Connect Four and retain the paired board and game records, including pairs that ranked lower in tic-tac-toe.

- [x] **75. Measure run-to-run and architecture-to-architecture stability.**
  - Completed 2026-11-22. Measured changes to preferred moves, pairwise rankings and score differences across neighboring boards under fresh weights and two pattern layouts. [Stability measurements](experiments/phase_v/summary.jsonl.gz)
  - Use output-function metrics first; use hidden-representation metrics only as secondary evidence.
  - **Done when:** stable action rankings and local geometry are distinguished from parameter similarity.

- [x] **76. Test off-support and counterfactual state coverage.**
  - Completed 2026-11-22. Evaluated unseen positions, difficult neighbors and visits in games played by the original and reconstruction. [Coverage and populations](PHASE_V.md#copying-winning-and-explaining-changed-moves)
  - Generate legal but rare states, adversarial neighborhoods, and trajectories induced by recovered policies.
  - **Done when:** value-atlas confidence reflects query/data coverage.

- [x] **77. Test active counterfactual probing.**
  - Completed 2026-11-22. Compared answers to 8 or 24 questions chosen by fit disagreement, visits and random selection on disjoint evaluation boards. Also compared selecting both the board and the offered pair of moves. [Pair questions](experiments/phase_v/pair_queries.jsonl.gz) · [Fresh answers and forecasts](experiments/phase_v/README.md)
  - Select states and candidate actions that maximally reduce ensemble disagreement or ordering uncertainty.
  - **Done when:** active probing is compared prospectively with random/query-frequency baselines.

- [x] **78. Test prospective interpretability tasks.**
  - Completed 2026-11-22. Recorded forecasts before fresh answers for move removal and priority edits, and scored sampled consequences under changed opposition. [Results by objective](PHASE_V.md#copying-winning-and-explaining-changed-moves) · [Changed choices](experiments/phase_v/rankings.json)
  - Freeze predictions of runner-up choices, responses to action removal or policy edits, and trajectory trade-offs before observing the source responses. Compare direct probabilities/logits, revealed rankings, and compact expected utilities at matched query budgets. Score held-out predictive accuracy, cross-seed stability, and explanation complexity.
  - Compare prediction errors and their differences for every formulation under each intervention, then name the most predictive formulation given those results, including ties and uncertainty. Use separate blinded human evaluation if claiming improved human understanding. Use the later intervention studies for claims about internal mechanism.

- [x] **79. Build interactive/static neural-policy value atlases.**
  - Completed 2026-11-22. Built the offline board explorer with actual counts, both fits, alternative moves and complete plays. [Explore Connect Four and Reversi](experiments/phase_v/atlas.html) · [Explore tic-tac-toe](experiments/phase_iv/atlas.html)
  - Provide state views, action profiles, gaps, uncertainty, counterfactual masks, and trajectory summaries.
  - **Done when:** reports remain usable without inspecting raw tensors.

- [x] **80. Test value-derived policy sampling in Connect Four.**
  - Completed 2026-11-22. Compared fixed temperatures, validation selection and transfer from other originals for sampled direct and VNM moves, including diversity, seat outcomes and probability error. [Stochastic comparisons](experiments/phase_v/tables.md#randomized-originals) · [Individual records](experiments/phase_v/README.md)
  - Repeat Task 70's stochastic comparisons for direct scores and expected utilities. Compare diversity, distributional fidelity, win probability, expected game score, and cross-recovery stability over temperature on held-out sources and opponents.

- [x] **81. Compare value explanations with direct surrogate explanations.**
  - Completed 2026-11-22. Compared predictors using observed choices alone with restricted-choice queries and privileged original scores. Published errors on changed menus, adjustable weights and rollout costs. [Methods and comparisons](PHASE_V.md#copying-winning-and-explaining-changed-moves)
  - Include behavior cloning, policy distillation/logits, and simple local surrogate baselines.
  - **Done when:** any claimed interpretive advantage is incremental rather than merely a consequence of fitting another network.

- [x] **81a. Measure how well the same methods recover a frozen player's choices in 4×4 Reversi.**
  - Completed 2026-11-22. Enumerated Reversi, trained 24 optimal originals, fitted the frozen design and reported the multiple-placement, one-placement and forced-pass groups. [Exact populations](experiments/phase_v/bounds.json) · [Report](PHASE_V.md)
  - Use the Othello rules on a four-by-four board. Start with White on the northwest and southeast squares of the central four, Black on the other two, and Black to move. A placement must bracket at least one uninterrupted line of opposing discs between the new disc and a friendly disc. Flip all discs bracketed horizontally, vertically or diagonally. A player with no placement must pass if the opponent can play. When neither can play, the player with more discs wins, and equal counts draw. Record the side to move so a pass is an observable transition. [World Othello Federation rules adapted for this board size](https://www.worldothello.org/about/about-othello/othello-rules/official-rules/english)
  - Enumerate positions reachable from that opening and compute the best outcome each side can guarantee against perfect replies. Train a neural player to choose the first placement in row order, left to right, that preserves that outcome. Freeze it and record its actual choices and any guaranteed outcome given up. Sample complete games from the opening and from varied reachable positions. Retain move counts and visits per position. Train both the network scoring the board after a move and the network scoring a board and candidate move on the fraction of visits taking each move.
  - Compare choosing the highest immediate score with **von Neumann–Morgenstern (VNM) selection**, which chooses the move with the highest average learned utility of a completed game. Use the same fitted scores for both rules. Carry forward the methods selected in Task 72 and specify how scores along a game determine its utility, how each side continues play, how later moves are weighted, how ties are resolved and how many continuations are sampled per move. Report exact-move agreement separately for positions with multiple legal placements, one placement, and a forced pass, with a count and denominator for each. Alongside agreement, report win, draw and loss rates for the original and reconstructed players against the same opponents as Black and as White. On positions with multiple moves, also measure how often each method predicts the frozen player's next choice when its favourite is removed. Report uncertainty for sampled quantities and variation across independent fits.
  - Run the same pairs for Reversi and retain the board, game and seat-pair records for Task 81b.

- [x] **81b. Measure how much and how often looking ahead changes move agreement and playing strength across all three games.**
  - Completed 2026-11-22. Paired every common direct and VNM rule with its own fit, including both continuation rules, per-seat games, head-to-head play and equal-weight three-game effects. [Tables](experiments/phase_v/tables.md) · [All three-game differences](experiments/phase_v/three_games.jsonl.gz)
  - **Which rules are paired?** Direct selection takes the highest immediate fitted score. Von Neumann–Morgenstern (VNM) selection takes each legal move, averages one declared utility (a numerical score for the complete play) over continuations, and chooses the best average for the mover. Run both on each frozen fit of the network scoring the resulting board (V) and the network scoring the current board and move (Q). In each game, retain the same primary comparison using the final move's fitted frequency, positive for the first player's moves and negative for the second player's, with both players continuing by the fitted network's direct rule. Also report the same utility with copies of the original player continuing, and the whole-play sums with and without time discount from Checkpoint D. Fix the utility definitions, random sampling rules, tie rules, and budgets before each game's evaluation. Give source calls and simulated moves per decision. Keep every planned pair regardless of its tic-tac-toe ranking. [Pilot definitions and comparison](CHECKPOINT_D.md)
  - **How often does the selected move match?** For each fixed-choice source, count the withheld boards where both match, only direct matches, only VNM matches, or neither matches. Give the denominator, both rates and VNM minus direct in percentage points. Report forced moves and passes separately from positions with a choice. For sources that draw moves at random, compare the full move distributions using the average share of probability that must be reassigned to match the source. Also give the probability of matching an independent source draw, the sum over legal moves of source probability times selected-move probability. Compare like move rules, including direct and VNM scores each sampled at the specified temperature when studying randomized selection.
  - **How much more often does either rule win?** Play both against the same opponents from the same openings in both seats. Publish wins, draws, losses, and mean game points (win +1, draw 0, loss −1), with absolute rates and paired differences for each opponent, each seat and the weighted panel. Also play VNM directly against direct selection with the seats swapped. Give wins for each rule and draws, with counts or exact probabilities. Use matching random draws where the game permits and record which draws were shared. Keep the outcomes of games played during move selection separate from games against the evaluation opponents.
  - **How often does an advantage recur?** A paired repeat compares both rules on the same trained network and evaluation cases. Within each game and network type, publish each paired difference. For move agreement (probability distance for random sources), win rate and mean points separately, give the counts and shares of independent source repeats favoring VNM, tied, or favoring direct, alongside the magnitudes. Average the fits belonging to each source first. For sampled results describe those shares as observed leads and give their uncertainty. Retain unrounded differences and use no minimum advantage or statistical-significance cutoff.
  - Run the budgeted random partitions and network initializations for each game. Publish the per-rule mean and spread and the paired intervals and p-values using the [common replication procedure](docs/evaluation_contract.md#replication-and-statistical-evidence).
  - **How precise is the comparison?** Specify the number of independently frozen sources, independent game collections and fits per source, openings, opponents, and games per seat before evaluation. Justify the budgets using the expected precision of the paired differences. For sampled quantities report 95% uncertainty intervals by repeatedly resampling the independent units together with both rules' records. Preserve shared sources, board symmetries, whole sampled games and swapped-seat pairs wherever applicable. Report exact results on fully enumerated populations and across-fit variation separately. Publish each game's own denominators, weights and estimates, then an average giving each of the three named games one third of the weight for each common comparison. State which variation each interval covers. Three named games support a comparison of those games. [Measurement and uncertainty definitions](docs/evaluation_contract.md)

- [x] **82. Write the neural-game empirical paper/report draft.**
  - Completed 2026-11-22. Wrote the three-game empirical report with objectives, finite constructions, losses, held-out examples, absolute outcomes and paired uncertainty. [Draft](PHASE_V.md) · [Data and reproduction](experiments/phase_v/README.md)
  - For tic-tac-toe, Connect Four and 4×4 Reversi, report how often each method predicts the original player's choices, how its win, draw and loss rates change, and how accurately it predicts responses to removing a move. Give within-game differences between the Task 72 methods, their denominators and the uncertainty on sampled results. Relate the differences to the original player's move rule, the opponent, and each method's access to the original player. Include how the learned scores vary across training runs and network designs. Link every figure and claim to its reproducible artifact.
  - Include the full Task 81b comparison, showing the size and frequency of gains and losses for imitation, win probability and mean game points side by side.
  - For every sampled row show the independent repeat count and spread in the table. Alongside each planned paired difference report its 95% interval, raw and adjusted p-values, and the variation covered across sources, randomized holdouts and network initializations. [Replication and statistical evidence](docs/evaluation_contract.md#replication-and-statistical-evidence)

## Checkpoint F — Minimum publishable program

- [x] Audit the three-game comparison in Task 82, including the Reversi measurements from Task 81a. Review Tasks 73–82 and decide whether to release a first paper/software benchmark before broader adapters. Record the scope and uncertainty of each empirical claim.
  - Completed 2026-11-23. Release the board-game report, software, and measurements together. Replayed the win-selected rule and direct selection on the same fitted networks, positions and opponents, measured the original's wins on that panel, and checked the original's next choice after removing its favorite. [Decision and scope of each result](CHECKPOINT_F.md) · [Paired uncertainty and individual changes](experiments/checkpoint_f/summary.json) · [Archived observations](experiments/checkpoint_f/observations.jsonl.gz)

---

# Phase VI — Continuous controllers and time-series policies

- [x] **83. Generalize adapters to history-based and continuous-action policies.**
  - Completed 2026-12-03. A bounded action adapter keeps the full observation and action history and samples finite menus on demand. The round-trip fixture reconstructs a history-dependent decision and checks distances and bounds. [Adapter](src/policy_value_isomorph/continuous_adapter.py) · [Fixture](tests/test_continuous_adapter.py)
  - Add metric actions, candidate samplers, action bounds, and trajectory histories without forcing finite enumeration.
  - **Done when:** discrete adapters remain unchanged and a continuous toy fixture round-trips.

- [x] **84. Add a lightweight continuous-control environment.**
  - Completed 2026-12-03. Implemented a bounded-torque pendulum and four controllers. A scripted feedback rule and an independently fitted neural copy can each issue a fixed command or sample a bounded random command. [Dynamics and training](src/policy_value_isomorph/pendulum.py) · [Physics and interface checks](tests/test_phase_vi_pendulum.py)
  - Start with a reproducible Gymnasium-class task such as Pendulum; avoid MuJoCo as the first dependency.
  - **Done when:** scripted and trained deterministic/stochastic controllers are available.

- [x] **85. Recover continuous action-energy landscapes.**
  - Completed 2026-12-03. Compared four torque scores on fresh states and complete episodes over 16 independent originals. Tested local slope and curvature against known cases and plotted the action and angle slices. [Protocol](experiments/phase_vi/PROTOCOL.md) · [Measurements](experiments/phase_vi/control/summary.json) · [Slices](experiments/phase_vi/control/slices.png)
  - Compare exact distance-to-action encodings, local policy distillation, sampled candidate rankings, and return critics.
  - **Done when:** 1D/2D slices and local geometry metrics are validated.

- [x] **86. Measure continuous-domain stability and stochastic completion.**
  - Completed 2026-12-03. Sixteen fresh original controllers supplied repeated fits and paired physical episodes. Measured probability and behavior changes with sampling temperature, physical units, cell spacing, and independent fits. Two sampling widths with the same deterministic favorite produced different action distributions. [Design and scope](experiments/phase_vi/PROTOCOL.md) · [Measured effects](experiments/phase_vi/sampling/summary.json)
  - Account for base measures, action scaling, candidate density, and temperature.
  - **Done when:** induced densities and controller behavior are compared across independent recoveries.

- [x] **87. Gate a simulated robot-controller case study.**
  - Completed 2026-12-03. Completed the two-motor joint case. It adds an observable distinction between copying motor commands and controlling motion using the existing simulator. All 270 fixed comparisons with the same net torque had identical joint motion and 12-step reward. Separately charging each motor for its own effort distinguishes some allocations. [Exact population](experiments/phase_vi/robot.json) · [Simulator and enumeration](src/policy_value_isomorph/redundant_joint.py)
  - Select a simple simulator only if Tasks 84–86 show stable value recovery and the added dependency buys a genuinely new test.
  - **Done when:** either complete the scoped case study or document a justified rejection/defer decision.

- [x] **88. Define a time-series model as a policy over predictions or interventions.**
  - Completed 2026-12-03. Defined two-history forecasting with fixed and random sources, explicit restricted-menu replies, a passive transition and a loss for every candidate on the same realized future. The exact expected loss also follows from the known synthetic process. [Forecast contract](experiments/phase_vi/PROTOCOL.md) · [Tape and original](src/policy_value_isomorph/forecast_policy.py) · [Counterfactual fixture](tests/test_forecast_policy.py)
  - Make context/history, output candidates, transition/evaluation semantics, and task loss explicit.
  - **Done when:** the mapping is not merely metaphorical and supports counterfactual candidate scoring.

- [x] **89. Implement a forecasting-policy pilot.**
  - Completed 2026-12-03. Completed the planned 16 independent forecasters with whole series withheld and four reconstructions per original. Measured copying error, distributions over alternative forecasts, and realized prediction loss. [Measured effects](experiments/phase_vi/forecast/summary.json) · [Alternative forecasts and predictive uncertainty](experiments/phase_vi/forecast/alternatives.png)
  - Use a small deterministic and probabilistic forecaster; recover decoder score and negative-loss/return-like value over candidate forecasts.
  - **Done when:** nearby forecast alternatives and uncertainty can be visualized.

- [x] **90. Test cross-domain invariants.**
  - Completed 2026-12-03. Published the domain-by-domain capability matrix, uncertainty for all three aims, and finite checks of common score transformations. The control and forecasting comparisons vary original training, withheld data and fitting. [Interpretations and limits of H6](PHASE_VI.md) · [Paired rankings and exact fixtures](experiments/phase_vi/portability.json) · [Design verification](tests/test_phase_vi_results.py)
  - Compare which stability and interpretability metrics survive games, control, and forecasting.
  - Apply the three selection criteria using the domain's actual return or forecasting loss for task performance. State which counterfactuals can be checked for each source.
  - **Done when:** PV-H6 has a capability matrix rather than a universal claim by assertion.

## Checkpoint G — Non-sequence portability

- [x] Report coverage across discrete games, control, and forecasting. Give the tasks and measurements supported in each domain, errors under the shared assumptions, and the changes required for uncovered cases. Use those results to decide any changes to the interface.
  - Completed 2026-12-03. Kept the shared decision interface and added a restricted-choice query for continuous controllers that supply their own rule. On each of 5,120 frozen pendulum states the query reproduced the benchmark's choices from both the 33-torque grid and five offered torques. The review identifies what additional observations are needed for changed rewards, forecasts that affect their subjects, and separate motor commands. [Decision, paired errors and coverage](CHECKPOINT_G.md) · [Replay command and implementation](scripts/review_checkpoint_g.py)

---

# Phase VII — Autoregressive models, LLMs, and agents

- [x] **91. Formalize autoregressive generation as a policy over histories.**
  - Completed 2026-12-03. Defined next-token scores, complete-output probabilities, outcome values, and tool returns, with explicit stopping, censoring, restriction and omitted mass. [Definitions and counterexample](formalism/sequence_policies.md)
  - Treat tokens, structured outputs, or tool calls as actions and continuations as reachable states.
  - Distinguish token score, sequence score, outcome value, and agent return.
  - **Done when:** the notation handles finite candidate sets and open-ended generation.

- [x] **92. Build a tiny autoregressive sequence-model fixture.**
  - Completed 2026-12-03. Defined a frozen four-color generator. All 160 decision histories of the fixed example recover their exact rational token probabilities, and every complete-output law sums to one. [Source](src/policy_value_isomorph/sequence_policy.py) · [Exact fixtures](tests/test_sequence_policy.py)
  - Train or define a small inspectable model where logits and exact sequence probabilities are available.
  - **Done when:** token-level value-form round trips are exact.

- [x] **93. Recover value from black-box deterministic decoding.**
  - Completed 2026-12-03. Compared favorite-only observation on one or two wordings, all token pairs, repeated draws and native probability targets on withheld requests. Sixteen fresh original rules supplied the planned paired comparison. [Observation channels](experiments/phase_vii/PROTOCOL.md) · [Measurements](experiments/phase_vii/access/summary.json)
  - Use constrained candidate sets, prompt/history perturbations, repeated sampling where available, and distillation.
  - **Done when:** the limits and gains of each access mode are experimentally separated.

- [x] **94. Recover and compare sequence/trajectory values.**
  - Completed 2026-12-03. Compared fitted token products, direct continuation rankings, native sequence probabilities and a declared whole-output reward with explicit continuation. [Observations and uncertainty](experiments/phase_vii/trajectory/summary.json) · [Distinct-choice fixture](tests/test_sequence_outcomes.py)
  - Compare cumulative log score, learned continuation ranking, and declared outcome/return value.
  - **Done when:** token and trajectory semantics are not conflated.

- [x] **95. Run repeated-recovery stability experiments for sequence models.**
  - Completed 2026-12-03. Crossed two candidate menus with two initializations per split. Measured complete-output and token rankings, distribution distances and synonymous-prompt neighborhoods, retaining all cells and their variance decomposition. [Design](experiments/phase_vii/stability/design.json) · [Results](experiments/phase_vii/stability/summary.json)
  - Measure token ordering, sequence ranking, local semantic neighborhoods, and generated-distribution agreement.
  - **Done when:** candidate-generation variance is separated from value-model variance.

- [x] **96. Add an optional small open-weight LLM adapter.**
  - Completed 2026-12-03. Exercised a pinned 134,515,008-parameter text model locally on 32 prompts. Recorded full-vocabulary probabilities of the offered letters, raw scores, ordinary choices and draws, all pairwise choices and fresh replies after removing the favorite. [Adapter](src/policy_value_isomorph/language_adapter.py) · [Per-prompt records](experiments/phase_vii/language.json)
  - Prefer a model small enough for reproducible local experiments; make `transformers` an optional dependency.
  - **Done when:** logits/probabilities, constrained candidates, and black-box-like modes can all be exercised.

- [x] **97. Add a tool-using agent adapter.**
  - Completed 2026-12-03. Enumerated all 48 history-call entries of a two-cell lookup task. The original sees only returned observations. The atlas records exact choice probabilities, tool costs and returns under two rules for finishing. [Calls and transitions](src/policy_value_isomorph/lookup_agent.py) · [Full atlas](experiments/phase_vii/agent_atlas.json)
  - Represent tool calls and structured arguments as actions, with explicit environment transition and outcome contracts.
  - **Done when:** one small agent task yields a value atlas over alternative calls and continuations.

- [x] **98. Test value-derived sampling and intervention on language/agent policies.**
  - Completed 2026-12-03. Measured how temperature, score spacing, removal and wording affected original-move prediction, sampled-output probabilities and task outcomes. Compared two fixed language prompt panels and all four tool requests, alongside independent fits of the synthetic generator. [Fixed panels](experiments/phase_vii/interventions.json) · [Repeated fits](experiments/phase_vii/sampling/summary.json)
  - Compare temperature families, alternative ranking, action removal, prompt perturbation, and downstream outcome effects.
  - **Done when:** value-based stochastic completion is tested outside board games.

- [x] **99. Produce the sequence/agent portability report.**
  - Completed 2026-12-03. Published the sequence and tool-agent report, including the cost of access, an equal-query experiment, held-out choice predictions, examples of fit errors, and a construction with identical deterministic choices and different random outputs. [Plain-language report](PHASE_VII.md) · [Measurements and reproduction](experiments/phase_vii/README.md)
  - Include access requirements, compute costs, failure modes, and a direct comparison with native logits when available.
  - Report distributional fidelity, downstream task score, and held-out interpretive predictions separately. Identify where the game-based choice of formulation transfers.
  - **Done when:** the report gives the measured error, cost and coverage in each policy class and states the resulting scope of PV-H6.

## Checkpoint H — General policy-to-value adjudication

- [x] Evaluate how far a common family of methods turns observations from the tested policy interfaces into scores with a declared meaning. Publish the supported adapter and score meanings and scope claims to their evidence.
  - Completed 2026-12-03. Reviewed the sequence and tool studies against the game, control and forecasting evidence. The full-vocabulary replay quantified the probability excluded by the four-answer menus even when all pairwise replacement predictions matched. Updated the representation claim and left Task 100 unopened. [Decision and capabilities](CHECKPOINT_H.md) · [Replay](scripts/review_checkpoint_h.py)

---

# Phase VIII — Neural value semantics and mechanistic interpretability

The completed study compares networks trained to predict the original's chosen move with networks trained to predict a complete game's discounted score. It measures how activities change scores and decisions and how the results vary across independently trained originals, board collections and network initializations. [Study design](experiments/phase_viii/DESIGN.md) · [Report](PHASE_VIII.md) · [Models and reproduction](experiments/phase_viii/README.md)

- [x] **100. Freeze mechanistic interpretability hypotheses.**
  - Define external value prediction, internal decodability, causal mediation, gradient alignment, and changed-objective transfer as separate claims.
  - **Done when:** no probe accuracy result can be mislabeled causal.

- [x] **101. Probe policy internals for recovered value variables.**
  - Predict aligned values, rankings, and gaps from hidden layers across states and actions.
  - **Done when:** train/test splits prevent trivial state or action leakage.

- [x] **102. Compare internal representations across independently trained policies and values.**
  - Use CKA/related measures only alongside functional alignment and output behavior.
  - **Done when:** representation similarity is interpreted at its actual invariance level.

- [x] **103. Test causal interventions on candidate value features.**
  - Use activation patching, steering, ablation, or controlled latent edits and predict their effect on action values and choices.
  - **Done when:** predicted direction and size are recorded before intervention and observed changes are compared numerically with matched controls.

- [x] **103a. Module 1 — What do individual units and their contributing subnetworks value?**
  - Start with tic-tac-toe. A *hidden unit* produces one internal number for each board. The *readout* combines the last hidden layer into the board score used to choose a move. Train and freeze the original player first. Fit board-scoring networks to its observed move counts divided by visits to the board where the move was available. Keep game results out of this fitting target.
  - Test the proposed X and O interpretation against explicit alternatives. On each legal board, calculate X's and O's separate chances of winning under two rules for finishing the game. Under one, both seats use the frozen original player. Under the other, both choose uniformly among legal moves. Retain draws so that a lower chance of X winning can mean a higher chance of a draw or an O win. Compare how accurately individual units and groups predict each chance, the original player's move frequencies, and simpler features such as occupancy of a particular cell. Examine boards where these explanations predict different rankings. Record meanings suggested by inspecting training boards and test them on withheld boards.
  - Measure how the network *uses* each candidate. Replace its unit or group activity with activity from another legal board while holding the rest fixed. Predict and measure the resulting changes in the output score, the ordering of legal moves and the chosen move. Compare with changes of matched magnitude to randomly chosen units in the same layer. Measure the contribution of the proposed X and O signals separately for moves made by each seat. A final weighted sum has fixed weights, so trace any turn-dependent combination back to where it is computed.
  - Try final hidden layers of 1, 2, 8 and 32 units, and vary the number of hidden layers separately. Include networks trained through all layers and a control that keeps randomly initialized hidden weights fixed and fits only the readout. Keep inputs, counts and board splits paired. Report training loss, move agreement and the distribution of prediction errors and intervention effects across **all** units, by layer, architecture and independent fit.
  - For the recursive question, define a *subnetwork* by its inputs, included units and connections, and designated output. Begin with all paths feeding one candidate unit. Work backward layer by layer, repeating the prediction and replacement tests on its contributors. Include equally sized subnetworks chosen without looking at results and retain examples where contributors encode board features or cancel one another. Report the number examined out of each defined population, which meanings recur, and how the effects change with depth. A claim covering every subnetwork requires an argument over a specified class.

- [x] **103b. Module 2 — Where do the original player and its board-scoring network compute alike or differently?**
  - Use the paired networks and candidate meanings from 103a, including those with small measured effects. A layer's *representation* is the list of its unit activities for each input board. Compare every pair of layers on **identical legal boards**, allowing different depths and widths. For the separate move comparison, give the original player the board before the move, score each legal successor with the board network, and choose the highest score using the recorded tie rule.
  - For each layer, measure the distance between the two activity lists for each pair of boards. Correlate those distances across networks to measure how similarly the layers group boards. Also fit a linear map from one layer's activities to the other's on training boards and measure its prediction error on withheld boards. Include controls using the board cells alone, untrained networks, and independently trained copies solving the same task. Check how the measures respond to reordering units while preserving the network's output.
  - Locate where the computations separate. At each depth measure how accurately the activities predict the seat-specific quantities from 103a and the original player's legal move ordering. Substitute the mapped activities from one network into the other, let the remaining layers run, and measure the change in score and move agreement relative to the unaltered recipient and matched control substitutions. Compare evidence for a shared computation up to the readout, an earlier change, or differences spread over several layers. Report the full layer-by-layer effects.
  - Explain cases of similar play with different internal activity. On the same boards, distinguish a change of internal coordinates recovered by the fitted map, different features that favor the same move, and different moves with the same best guaranteed game result. Use the interventions from 103a to test those explanations. Give board examples and denominators, the fraction of moves copied, and paired win, draw and loss rates against the same named opponents with seats equally weighted.
  - For both modules, reserve whole groups of rotated or reflected boards for evaluation before selecting units or fitting maps. Use pilot variation to plan fresh repetitions of original-player training, game collection, board splits and network initialization. Publish individual repetitions, their mean and spread, paired differences with 95% confidence intervals and numerical p-values adjusted across the planned comparisons. Separate exact results on a fixed set of boards from variation across trained networks. [Replication and statistical evidence](docs/evaluation_contract.md#replication-and-statistical-evidence)

- [x] **104. Test backpropagated marginal-value semantics.**
  - Compare `-dL/dh` or objective gradients with recovered local value differences and policy sensitivity.
  - **Done when:** the result distinguishes training-objective marginal value from deployment return or latent preference.

- [x] **105. Search for interpretable value directions or concepts.**
  - Relate features to stable action/trajectory tradeoffs, not merely labels.
  - **Done when:** the report gives prediction errors for choices under changed conditions, with paired differences from the comparison methods on the same unseen examples.

- [x] **106. Test changed-decoder and changed-objective transfer.**
  - Compare errors in predicting choices from retained values and from direct policy labels when the rule for taking an action, sampling temperature, constraints, costs, or available moves change. Give the magnitude and direction of the difference on the same cases.
  - **Done when:** the experiment directly connects this repo to the value-first thesis.

- [x] **107. Compare value-based interpretability against standard baselines.**
  - Include logits/probabilities, saliency, local linear surrogates, behavior cloning, and mechanistic probes not trained on value.
  - **Done when:** the report gives the size, direction and uncertainty of the differences between methods on the same interpretability tasks.

- [x] **108. Run one preregistered mechanistic confirmation experiment.**
  - Select the most promising policy class and hypothesis only after pilot work, then freeze the final protocol.
  - **Done when:** the confirmation reports measured effects, uncertainty and tested conditions for PV-H7.

- [x] **109. Write the neural value-semantics research report.**
  - Separate behavioral representation, external interpretability, and internal mechanism throughout.
  - **Done when:** every proposed connection to an internal mechanism links to its measured effects, uncertainty and conditions, including estimates near zero.

## Checkpoint I — Interpretability adjudication

- [x] Quantify how accurately recovered values predict behavior under changed conditions and how much altering the proposed internal mechanism changes decisions. Report both effects, their uncertainty and the tested conditions before updating the project title or subtitle.
- [x] Review Tasks 103a and 103b together. Identify which unit or group interpretations recur across architectures, how far they can be traced through contributing subnetworks, and at which layers the two networks share or change the computation that produces their moves. Include alternative explanations that still fit the measured effects.
  - Completed 2026-12-03. Examined the final units of both original policies, including the actual Connect Four pattern detectors, and trained two- and eight-unit policy controls. Replayed policy and value interventions, changed choices and win predictions. The project title remains *Policy-to-Value Reconstruction Demo*. [Decision and evidence](CHECKPOINT_I.md) · [Worked equations and outcome controls](experiments/phase_viii/checkpoint_i/results.md)

---

# Phase IX — Cross-Reward Representation Transfer and Recursive Judgment

Which tic-tac-toe scoring rules teach a player distinctions that other players can use? An **encoder** is the part of a network that converts a board into internal activities. A **readout** learns to choose moves using only those frozen activities. In a third generation, the next player inherits the second player's internal activities. This tests how much useful structure persists across successive purposes. A player's return is its expected payoff over complete games. Its regret is how much payoff it gives up relative to the best player facing the same opponent from the same starting boards. Each repetition uses new training randomness and withholds board groups from fitting to measure performance on unseen positions. The phase uses new task IDs 118–131. [Design, reward definitions, measures and prior work](PHASE_IX_DESIGN.md)

- [x] **118. Specify what counts as transfer and verify the closest prior work.**
  - After Checkpoint I and the whole-layer follow-up, compare source-move agreement, readable board information and earned payoff under a new reward. Which claims would each measurement support?
  - **Done when** the study contract identifies who sees boards, rewards and legal moves at each stage, and a cited evidence table compares the named papers and Value Logic results by method, finding and remaining question.

- [x] **119. Define and partition the reward population.**
  - After 118, compare outcome preferences, game length, square ownership, patterns, mixed features and random terminal scores. How much duplication arises from rescaling, reversing or rotating a rule?
  - **Done when** the versioned reward registry specifies formula, seat, timing, scale, seed, family weight, tie convention and horizon for each rule, with separate development and sealed target lists and worked scoring examples.

- [x] **120. Build the exact game evaluator and audit its information boundaries.**
  - After 119, calculate what each legal move earns against a uniformly random opponent, first under optimal subsequent play and then under each actual learner. Compare backward calculation with independent enumeration.
  - **Done when** fixtures replay ordinary and nine-placement games, both seats, multiple-line endings, reward symmetries and disjoint board groups. Publish the input audit and the exact random and optimal reference returns per reward and start population.

- [x] **121. Train and freeze matched source players.**
  - After 120, how closely does a network predicting returns for all moves learn its assigned reward on common boards? Compare equal training budgets and several checkpoints against the exact values.
  - **Done when** source weights, board partitions, optimization settings, training losses, legal action errors and actual source returns are saved per repeat. Document source underfitting and retain its checkpoints for matched comparisons.

- [x] **122. Build frozen-input learners and comparison encoders.**
  - After 121, compare a weighted sum of frozen activities with a small nonlinear readout at each layer. What can raw cells, a legal-move menu alone, a random network, a board-reconstruction network and a network trained on several rewards supply?
  - **Done when** every row runs on matched target boards and budgets, tests verify that each learned readout sees only the specified input and the encoder stays fixed, and reloadable example weights reproduce choices.

- [x] **123. Pilot the complete source-to-target table.**
  - After 122, which differences depend most on the reward family, the number of target boards, the network layer or the training start? Run the planned 16-reward pilot in five independent blocks, keeping individual repetitions.
  - **Done when** all ordered pairs, including same-reward pairs, have return and error curves on empty and intermediate starts, with a record of runtime, memory, target variation and the cost of the later comparisons.

- [x] **124. Fix the confirmation design from pilot variation.**
  - After 123, compare allocations of fresh reward draws, board partitions, source starts and readout starts for the specified precision of paired effects. Include the later interaction and third-generation comparisons in the budget.
  - **Done when** the dated design fixes populations, estimands, family weights, primary comparisons, uncertainty methods, repeat counts, compute budget, selection rules and untouched evaluation seeds before confirmation begins.

- [x] **125. Measure the confirmation transfer matrix.**
  - After 124, what return does each frozen source support on each target? Compare own-reward, other-reward and other-family transfer against Task 122's controls, at each budget and depth.
  - **Done when** every planned cell has per-repeat results, actual return, regret, learning curves, family-balanced summaries, weakest-family results and paired uncertainty. Keep empty-board and intermediate-start results separately.

- [x] **126. Test how teacher rankings generalize.**
  - After 125, compare the development-selected teachers on fresh target draws, wholly reserved families and altered family weights. Measure the effect of width, limited data and precision of stored activities on usable information.
  - **Done when** the locked ordering, fresh returns, rank uncertainty, board-reconstruction and capacity controls, and changes in advantage relative to raw boards and shared training are published together.

- [x] **127. Compare learning move choices with learning their returns.**
  - After 125, train matched sources to predict only the preferred moves, only action values, or both. How much does the transfer profile depend on the training target and on how well the source itself plays?
  - **Done when** the three source types have matched-board transfer comparisons, independently fitted same-objective controls, source-fit curves and paired estimates on the preselected reward panel.

- [x] **128. Compare fixed examples with learning through play.**
  - After 125 and 127, how much of a teacher's advantage comes from the boards it visits? Compare equal interaction budgets, learning from a common collection of games and exchanging collections across rewards.
  - **Done when** complete game records, coverage by position and action, fit losses, own-task returns and paired transfer differences distinguish exposure to different examples from the use made of shared examples.

- [x] **129. Change what ends the game.**
  - After 120 and 125, compare ordinary stopping at a line with always placing nine marks. How much does the return earned from a conventional-win teacher depend on lines already deciding when play ends?
  - **Done when** both rule sets have separately computed references, matched comparisons on boards legal in both, full-population results and explicit accounting for rewards that become constant.

- [x] **130. Train and evaluate a third generation.**
  - After 124–126, freeze the second learner's hidden layer and fit a third player on fresh final rewards. Compare descendants of strong, middle and weak development sources at the same intermediate reward, final target and capacity.
  - **Done when** each source–intermediate–final chain can be replayed alongside direct, random-intermediate and depth-matched controls, with paired changes in return and in the ordering of the original teachers.

- [x] **131. Interpret transfer and successive judgments.**
  - After 126–130, compare conventional winning, alternative teachers, opposed goals, specialists and shared training. Where do advantages persist, grow, reverse or shrink after another generation?
  - **Done when** a plain-language phase report and claim-ledger entry identify each supported comparison, its uncertainty, population, alternative explanation and limiting case. Link the evidence to Value Logic's question about judging judges.

## Checkpoint J — What makes a reward a useful teacher?

- [x] After 131, independently replay a selection fixed before the review, including a difficult target family, matched controls and a three-generation chain. Trace each headline to individual runs, family weights, denominators and paired uncertainty. Account for every planned comparison and any loss of precision.
- [x] Publish the checkpoint decision, the strongest supported interpretation, a counterexample or limiting condition and open obligations. Record which findings enter the final papers. Completion depends on answering the questions and documenting scope, irrespective of which reward ranks first or how closely the ranks cluster. Set the next task to 110 and stop.

Completed 4 December 2026. The review replayed 3,556 saved players with a forward game calculation and reconstructed the reported comparisons from all 128 fits. [Checkpoint J decision](CHECKPOINT_J.md) · [Review data and fixed selection](experiments/phase_ix/checkpoint_j/SELECTION.md)

---

## Phase IX extension — Which teaching rewards transfer across games?

- [x] Repeat the 16-reward comparison in tic-tac-toe and Connect Four, add 4×4 Reversi, and expand to 32 teachers. Match starts, opponents and later jobs. Measure what the original player earns and calibrate the sampled training labels against exact tic-tac-toe calculations.
- [x] Compare winning, losing and creating two opportunities on reserved scoring rules. Reweight the later jobs by family. Measure how the original advantage changes across three middle purposes and 32, 128 or 512 final training positions. [Findings](PHASE_IX_EXTENSION.md) · [Rules, repetitions and fitted players](experiments/phase_ix_extension/README.md)

# Phase X — Synthesis, release, and future branches

Begin after Checkpoint J. Tasks 110–117 retain their original identities and order. Include Phase IX evidence in the ledger, benchmark, empirical paper and audit.

- [ ] **110. Reconcile the complete claim ledger.**
  - Give every atomic claim a final current disposition, scope, evidence, and next experiment or proof obligation.

- [ ] **111. Package a reproducible policy-to-value benchmark.**
  - Include exact discrete tasks, one continuous task, one sequence task, adapters, recovery contracts, metrics, and artifact schemas.

- [ ] **112. Create end-to-end documentation and tutorials.**
  - Provide one minimal example for decoder value, revealed value, return value, repeated recovery, value atlas, and stochastic completion.

- [ ] **113. Write the formal paper.**
  - Center exact representation, equivalence/normalization, revealed-ranking recovery, stability bounds, and constructive limits.

- [ ] **114. Write the empirical/interpretability paper.**
  - Lead with the original-policy baseline and the three objective-specific choices. Explain attainable fidelity, residual training effects, and fixed versus inferred utility using the confirmed game results. Trace extensions to stochastic choice, other policy classes, and supported mechanistic findings.

- [ ] **115. Conduct an adversarial proof, statistics, and software audit.**
  - Re-run from clean environments, inspect leakage and seed lineage, check theorem/implementation agreement, and remove unsupported language.

- [ ] **116. Publish a versioned release and archival artifacts.**
  - Tag code, freeze reports/configs, archive machine-readable results, and record exact hardware/software environments.

- [ ] **117. Select the next research branch from evidence.**
  - Candidate branches include value-logic integration, active preference interrogation, LLM/agent value atlases, mechanistic value circuits, multi-agent value reconstruction, and value-based policy editing.
  - **Done when:** the selected branch follows from completed evidence rather than the original roadmap alone.
