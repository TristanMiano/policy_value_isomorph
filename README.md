# Policy-to-Value Reconstruction Demo

A small research/demo project exploring the following idea:

> A **policy** gives a move or probabilities for the legal moves in each position. A **value representation** assigns numerical scores to moves or their consequences. How closely can choices made from those scores reproduce the original policy, and how does playing strength change?

This repo is meant to be a concrete, economical implementation of a claim inspired by Thoth-Hermes's post "Condensed response to 'hidden complexity of wishes'", especially the suggestion that there is an approximate correspondence between a policy-like representation and a utility/value-like representation over states, actions, continuations, or trajectories.

The first experiment uses tic-tac-toe. A **rollout** plays a game forward under a specified policy to obtain its outcome. A **decoder** is the rule that uses scores to choose a move. The pilot report defines all five source players and compares their recovered moves and game outcomes. [Tic-tac-toe results](TICTACTOE_PILOT.md)

The repeated tic-tac-toe experiment trained 32 optimal players with different preferences among equally good moves. It measures how closely a move reconstructed from observed frequencies copies each player, how often it wins, and how its predictions change when a move is removed. The checkpoint review shows why the choice of positions changes which method best copies a player and selects methods for Connect Four and 4×4 Reversi. [Phase IV results](PHASE_IV.md) · [Checkpoint E review](CHECKPOINT_E.md) · [Explore all 4,520 decision boards](experiments/phase_iv/atlas.html)

The three-game study fits networks to observed moves, then compares choosing the highest immediate score with choosing the highest expected score of a completed game. It reports how often each rule copies the frozen player and how often it wins in tic-tac-toe, Connect Four and 4×4 Reversi. A separate exact construction reproduces all 56,621 decisions of the prescribed Reversi original with three possible scores for the board after a move. [Phase V research report](PHASE_V.md) · [Comparisons with uncertainty](experiments/phase_v/tables.md) · [Explore the new games](experiments/phase_v/atlas.html)

A follow-up fitted the original choices exactly, then switched only the rule for scoring completed games. In all three games the discounted sum of move frequencies preserved every training choice when the subsequent moves were fully covered. Scoring only the final move often selected a different move. [Diagnosis and repairs](AGREEMENT_DIAGNOSIS.md) · [Perfect training-agreement comparison](experiments/agreement_diagnosis/training_tables.md)

In the benchmark that supplies game outcomes, **von Neumann–Morgenstern (VNM) selection** chooses the move with the greatest expected whole-game score under the frozen win-rate standard. It combines actual outcomes with learned move frequencies and considers four possible opposing players. It won **73.27 ± 2.14%** against external opponents, compared with **42.91 ± 7.20%** for the highest immediate score and **57.03 ± 4.11%** for the original. Each game has equal weight and the spreads describe variation across independent originals (24, 16 and 16). Checkpoint F also measures how often each reconstruction copies the original when its favorite move disappears. [Checkpoint F review and release decision](CHECKPOINT_F.md) · [Standard rule and exact-copy self-play](experiments/win_selection/README.md)

The visit-only VNM follow-up refitted the networks using board occupancy and supplied no game-outcome scores to the planner. Its strongest common rule discounted the signed square root of the final move's fitted frequency. Using the resulting board alone, it won **60.74 ± 3.34%** against external opponents, compared with **65.56 ± 1.32%** when every network score was replaced by a constant and the planner retained only the ending turn and last mover. Each game receives equal weight (24, 16 and 16 confirmation originals). The report measures the learned scores on won and lost games and tests how an unsigned discounted sum rewards longer games. [Visit-only VNM results and reproduction](experiments/visit_utility/README.md)

The cross-reward tic-tac-toe study measures what a second player earns for a new purpose when it can see only a first player’s frozen internal activities. A third player then receives the second player’s activities and learns another purpose. [Checkpoint J and the ranking across all rewards](CHECKPOINT_J.md) · [Phase IX findings](PHASE_IX.md) · [Reward definitions and study design](PHASE_IX_DESIGN.md) · [Roadmap](TODO.md#resume-here)

The Phase IX extension repeats this experiment in tic-tac-toe, Connect Four and 4×4 Reversi with 32 possible teaching rewards. It measures what each original learned, what a later player can reuse, and how much of winning's advantage survives a change of purpose. [Three-game findings](PHASE_IX_EXTENSION.md) · [Scoring rules and reproduction](experiments/phase_ix_extension/README.md) · [Teaching ranks beside similarity to winning](experiments/phase_ix_extension/summary/rank_and_similarity.md) · [Control with 31 random teaching rewards](experiments/phase_ix_random/README.md)

The research protocols keep quantitative questions numerical, require definitions at first use, preserve plausible readings of the thesis and give constructive examples and limitations comparable scrutiny. [Research stance](RESEARCH_STANCE.md) · [Mandatory protocols](AGENTS.md#mandatory-research-protocols)

The continuous-control and forecasting experiments compare scores learned from original decisions with scores learned from their consequences. They measure how closely a reconstruction copies motor commands or forecasts, how well it performs the task, and which choice it predicts when options change. [Phase VI findings](PHASE_VI.md) · [Reproduction and independent measurements](experiments/phase_vi/README.md)

The portability review traces which questions can be asked of each original model. Its replay checks the fixed controller's response when only certain motor commands are available. [Checkpoint G findings and interface decision](CHECKPOINT_G.md)

The sequence experiments ask what can be learned when a model reveals only its favorite. Asking which of two answers it prefers predicted its replacement choice on all 48 prompts of a fixed language-model study. An exactly enumerable example shows how two generators can agree on every such choice and still produce different output frequencies. A tool-using agent illustrates how a score for the consequence of a call depends on the information it reveals and how the agent acts afterward. [Phase VII findings](PHASE_VII.md) · [Experiments and reproduction](experiments/phase_vii/README.md)

Checkpoint H records which questions each original can answer, from board moves and motor commands to text and tool calls. Restricting a text model to four answers can preserve its ordering while excluding most of the probability it assigns to the vocabulary. [Capabilities by domain and full-vocabulary replay](CHECKPOINT_H.md)

A two-game study trained networks to predict a discounted whole-game score directly from a frozen player's observed moves. They can choose a move without simulating future play. An exact tic-tac-toe calculation separates the choice of reward from errors in learning its value. A Connect Four control measures how much playing strength comes from knowing whose move ends the game. [Inverse reinforcement learning detour](experiments/inverse_value/README.md)

In tic-tac-toe and Connect Four, we examined how the internal units of a network combine to score a move. Networks trained to copy the original had units sensitive to its favorite move. Networks trained to estimate a finished game's score carried information about the mover's winning chances. The study gives the actual weights, tests the proposed separate X and O interpretation, and changes earlier units to measure their contribution to play. [Phase VIII findings](PHASE_VIII.md) · [Equations and interpretations for individual units](experiments/phase_viii/unit_atlas.md)

Checkpoint I compares the final hidden layer of each original player with the value networks on exactly the same continuing boards. The policy layers make the original's next choice easier to read. A network trained to score a finished game makes each player's future winning chances easier to read. Changing individual units reveals which signals actually influence a move. [Review in plain language](CHECKPOINT_I.md) · [Equations, measured effects and uncertainty](experiments/phase_viii/checkpoint_i/results.md)

A follow-up compared all four hidden layers of each original player with networks trained on that player's own moves. In both games, a network that scores a board by how a game might finish already groups boards differently in its first layer. Its largest increase in separation from policy copies came between layers 1 and 2. Predicting normalized move probabilities preserved much more of the policy's internal organization. [Layer-by-layer findings](LAYER_DEPTH.md) · [Every pair of layers in both games](experiments/layer_depth/cross_layer.png)

A worked tic-tac-toe board shows how two moves can both win yet imply different conclusions about what the player prefers. The evaluation contract specifies how to rank a reconstruction for copying choices, winning games or predicting choices after the available moves change. [Worked example](docs/hand_worked_atlas.md) · [Evaluation contract](docs/evaluation_contract.md) · [Claim ledger](CLAIM_LEDGER.md)

---

## Run the current baseline

To inspect one player's choices, run `python scripts/demo_value_atlas.py` after installing the package. The example shows the source's counts, each network's predictions, its game outcomes, and what it chooses when its favorite move is removed. [Phase III results and framework](PHASE_III.md)

For the full tic-tac-toe comparison, Checkpoint D puts move agreement alongside wins, draws and losses. It shows how the results change when the original player or copies of the fitted network finish hypothetical games. [Checkpoint D results and reproduction](CHECKPOINT_D.md)

Use Python 3.10 or newer in a virtual environment. From the repository root, install the project and run the following commands. PyTorch trains the networks. The short training check fits a move-selecting policy, freezes it, and plays out games to train networks that score a board or a board and move. It saves and resumes all three fits.

```sh
python -m pip install -e ".[dev]"
python scripts/smoke_torch_training.py
python scripts/demo_tictactoe.py
python -m pytest -q
```

The demo prints three positions, payoffs and selected moves. The short training check reports move counts and two complete games per player. To reproduce the frozen study, use the experiment's own settings, board split and saved weights. [Reproduction commands and package options](REPRODUCIBILITY.md) · [Research roadmap](TODO.md#resume-here)

## Core idea: two nested claims

The primary tic-tac-toe experiment first trains and freezes a neural player and checks its moves against every reachable decision board. It samples games, counts transitions from each board, and trains networks to predict the fraction of visits taking each move. For each fitted network it compares choosing the highest immediate score with choosing by the average learned utility of complete sampled games. [Architecture, training procedure and results](NEURAL_TICTACTOE_CONTROL.md)

A training follow-up separates exact reproduction on observed boards from predicting the player's moves on withheld boards. It compares losses, board geometry and rules for resolving tied move scores, and measures how often expected-utility planning corrects or introduces a disagreement. [Move agreement, game results and exact constructions](TICTACTOE_CHOICE_TRAINING.md)

The project now separates two questions that should not be conflated.

### 1. Behavioral reconstruction

Write `P` for the original policy, `S_P` for scores constructed to represent its choices, and `D` for the decoder that turns those scores into choices. The aim is to recover scores such that

```text
P approximately equals D(S_P).
```

A **deterministic** policy chooses one fixed move per position. Choosing the highest-scoring legal move (`argmax`) with a fixed rule for ties can reproduce it exactly. A **stochastic** policy specifies move probabilities. Taking their logarithms as scores and converting the scores back to probabilities gives an exact representation of the move distribution.

### 2. Expected-utility factorization

Measure how closely an action score that reproduces the policy can be expressed as the average utility of the outcomes of that action. Here `h` is the history, `a` a move, and `U(tau)` the numerical utility assigned to a complete course of play `tau`. The proposed form is

```text
S_P(h,a) approximately equals E[U(tau) | h, a, environment, continuation rule],
```

followed by an `argmax` over actions. The possible courses of play and their probabilities form a **lottery**. Maximizing the probability-weighted utility of its outcomes is the formulation associated with von Neumann–Morgenstern (VNM) expected utility.

The **state value** `V^P` is the expected payoff from a position when play follows `P`. The **action value** `Q^P` is the expected payoff after a specified first move and then following `P`. Either can be estimated from rollouts. Choosing the move with the highest `Q^P` may change the original player's move, even with perfectly estimated payoffs. The experiment measures how often this changes the choice and by how many payoff points.

The resulting conceptual spine is

```text
P  ->  behaviorally faithful score S_P  ->  possible trajectory utility U.
```

The first arrow asks how closely scores can reproduce choices. The second asks how much a shared utility of consequences can explain under a declared continuation. The review fixes the three-game comparison and reports an example where increasing win probability reduced expected points. [Checkpoint B review](CHECKPOINT_B.md)

See [`docs/policy_reconstruction_vs_utility_factorization.md`](docs/policy_reconstruction_vs_utility_factorization.md) for the full argument and [`docs/selection_semantics.md`](docs/selection_semantics.md) for the operational contract governing scores, rollout values, lotteries, and double counting.

---

## Important terminology: state-value vs action-value

This distinction matters.

### State-value

A **state-value** answers:

> "How good is this state, assuming we continue from here according to some policy?"

In reinforcement-learning notation:

`V^pi(s) = E[return | s, then follow pi]`

This is a scalar attached to the state.

### Action-value

An **action-value** answers:

> "How good is it to take this particular action in this state, and then continue according to some policy?"

In notation:

`Q^pi(s, a) = E[return | take action a in s, then follow pi]`

This is a scalar attached to a state-action pair.

### Their relationship

In a standard Markov setting:

`V^pi(s) = E_{a ~ pi(.|s)}[Q^pi(s, a)]`

So the state-value is the policy-weighted average of the action-values.

---

## When do `V` and `Q` coincide?

They do **not** usually coincide as objects.

They coincide only in special cases, for example:

1. **There is only one legal action.** Then there is no real distinction between the value of the state and the value of the action available in that state.
2. **You shift perspective to successor states in a deterministic environment.** If the game is deterministic and action `a` always leads from `s` to `s' = T(s, a)`, then after accounting for reward/perspective bookkeeping, `Q(s, a)` is equivalent to the value of the successor state.
3. **You redefine "state" to already include the action choice.** Then what was formerly an action-value can be represented as a state-value on an expanded state space.

In the simplest deterministic, turn-based game with no intermediate rewards, one often has something like:

`Q^pi(s, a) = V^pi(T(s, a))`

or, in a zero-sum alternating-turn game,

`Q^pi(s, a) = -V^pi(T(s, a))`

depending on whether `V` is defined from the viewpoint of the player to move, or from the viewpoint of a fixed root player.

That sign convention is crucial.

---

## When do they **not** coincide?

They differ whenever the action matters in a way not already folded into the current state value.

Typical reasons:

1. **Multiple legal actions.** Different moves can lead to very different futures.
2. **Stochastic transitions.** The same action can lead to different successor states.
3. **Averaging over policy choices.** `V^pi(s)` averages across the actions selected by the policy, while `Q^pi(s, a)` conditions on one specific action.
4. **History matters but is not fully encoded in the visible board.** In that case the true state is not just the board position.

That last point matters a lot outside tiny toy games. Tic-tac-toe is effectively Markov if the board and side-to-move are included. Chess is more subtle because repetition status, castling rights, en passant rights, and move counters matter, so the true state is richer than "piece placement alone." AlphaZero-style systems therefore encode additional rule-state information rather than just the visible board.

---

## A useful way to think about the "entire trajectory" question

If `V(s)` and `Q(s, a)` do not cleanly line up on a coarse state representation, one remedy is to **lift the state space**.

Instead of defining the state as only the current board, define it as something richer, such as:

- the full game history up to time `t`
- the full legal/rule state
- a belief state over hidden information
- or a complete trajectory prefix `h_t = (s_0, a_0, s_1, a_1, ..., s_t)`

Then a state-value over this enlarged object is often perfectly well-defined:

`V^pi(h_t) = E[return | history h_t, then follow pi]`

and the corresponding action-value is:

`Q^pi(h_t, a) = E[return | history h_t, take a, then follow pi]`

In deterministic settings, these relate cleanly via the next history:

`Q^pi(h_t, a) = r(h_t, a) + gamma * V^pi(h_t appended with a and the next state)`

So there is a real sense in which a "state-value over the whole trajectory-so-far" can absorb distinctions that would otherwise require an action-value.

Put differently:

- On a **too-small** state representation, `V` may blur distinctions that `Q` preserves.
- On a **rich enough** state representation, those distinctions can often be moved back into `V`.

In tic-tac-toe the board and side to move determine the legal moves and game outcomes under fixed future players. A score attached only to the resulting board reproduces a particular player's choices when the rankings required by all its parent boards are compatible. [Exact condition and tic-tac-toe construction](CHECKPOINT_C.md)

---

## Project thesis for this repo

For a finite set of options, scoring the known favorite highest reproduces a fixed choice. Logarithms of known choice probabilities reproduce a random choice when exponentiated, normalized and sampled. With access only to observed decisions, the accuracy of fitted scores on new histories and menus is an empirical question. [Supported constructions and their limits](CHECKPOINT_H.md)

The stronger empirical thesis is:

> Some behaviorally faithful scores can also be recovered or approximated as expected utility over trajectories under a compact, stable return contract.

The primary game experiment uses the frozen player's move frequencies to train a score network. It compares immediate score maximization with maximization of expected learned utility over simulated games. A separate experiment trains on final game payoffs. Both report how closely the resulting moves match the source and how each recovered player performs over whole games.

---

## PyTorch-first migration decision (Task 22)

For the current modernization phase, this project treats **PyTorch as the canonical training backend** for policy, state-value `V(s)`, and action-value `Q(s,a)` models.

An editable install (`pip install -e .`) installs PyTorch. The shared one-hidden-layer network reads the original JSON weights directly. Prediction and the historical training configuration use 64-bit CPU arithmetic, the precision of the original Python weights.

The three trainers and their prediction functions now use that network. Replaying the saved tic-tac-toe weights reproduced the top legal move in all 67,800 comparisons across five original players, 4,520 boards and three reconstruction methods. [Move comparisons, game outcomes and reproduction commands](PYTORCH_MIGRATION_AUDIT.md#replaying-the-frozen-tic-tac-toe-networks)

For the adaptive training baseline, **AdamW** updates each weight using running averages of its gradient and squared gradient, and shrinks weights separately. **Stochastic gradient descent (SGD)** applies each example's gradient times the learning rate and is the default for historical runs. A seed fixes initial weights and the order of examples. The following command trains the move policy, the board-payoff network and the board-and-move payoff network on the central processor (CPU) using 64-bit arithmetic.

```sh
policy-value-cli train --optimizer adamw --learning-rate 0.001 --weight-decay 0.01 --beta1 0.9 --beta2 0.999 --epsilon 1e-8 --device cpu --dtype float64 --deterministic --seed 13 --episodes 4 --policy-epochs 3 --value-epochs 3 --q-epochs 3
```

The two beta settings control how much previous gradient information carries forward. Epsilon stabilizes division by small values. Use `--dtype float32` for 32-bit training or `--device cuda:0` for the first available NVIDIA graphics processor. The public prediction functions read the exported weights on CPU in 64-bit precision. The `eval` command accepts the same optimizer settings. [PyTorch AdamW parameters](https://docs.pytorch.org/docs/2.8/generated/torch.optim.AdamW.html)

Migration constraints:

1. Keep tic-tac-toe rollout/value-recovery APIs and value-sign semantics stable.
2. Keep existing CLI workflows and artifact conventions (checkpoints, telemetry, plots) stable unless explicitly versioned.
3. Limit changes to model/training internals first (forward/backward/optimizer/checkpoint state), not environment/evaluation redesign.
4. Preserve resume semantics and reproducibility hooks (seed plumbing and deterministic settings where feasible).

Detailed migration boundaries and compatibility constraints are documented in `PYTORCH_MIGRATION_AUDIT.md`.

---

## Why start with tic-tac-toe?

Because it is small enough that we can make the experiment crisp instead of hand-wavy.

Advantages:

- tiny state space
- deterministic transitions
- easy legal-move masking
- exact or near-exact enumeration is feasible
- easy to compare against minimax ground truth
- very fast training and rollout generation

Connect Four provides a larger board on which to compare the same measurements.

---

## Recommended staged plan

### Phase 0: exact/tabular sanity check

Before using neural nets, do the simplest possible version.

1. Implement the tic-tac-toe environment.
2. Create a policy `pi`:
   - either minimax (choose the best guaranteed payoff against the opponent's best replies),
   - or a small trained policy,
   - or even a scripted suboptimal policy.
3. Enumerate or sample many reachable states.
4. Build a direct decoder-score baseline that reproduces deterministic actions by `argmax` and stochastic policies by normalized sampling.
5. For each state, run many rollouts under `pi` and estimate:
   - `V^pi(s)` from terminal outcomes, and optionally
   - `Q^pi(s, a)` for each legal action.
6. Construct the return-greedy policy using:
   - `argmax_a V^pi(T(s,a))`, or
   - `argmax_a Q^pi(s,a)`,
   with the appropriate perspective/sign convention.
7. Compare both recovered policies with the source and distinguish decoder approximation, return-estimation error, and genuine one-step policy improvement.

This phase separates the broad representation claim from the stronger expected-return factorization claim.

### Phase 1: policy network

Train or import a small policy net for tic-tac-toe.

Candidate forms:

- small MLP on flattened board state
- tiny CNN with board planes
- small AlphaZero-style network with policy head

The network outputs scores or probabilities for legal moves. For the optimal neural tic-tac-toe comparison, first train on perfect-play move choices, check the guaranteed outcome of the trained move at every reachable decision board, then freeze the weights before collecting reconstruction data.

### Phase 2 — Count observed transitions

Sample games from the frozen network to completion. For each observed board, divide the count of each outgoing transition by the total visits to that board. Record the starting positions, counts, denominators and coverage. In a small game the resulting table can drive move selection directly.

In tic-tac-toe the frozen optimal player reaches nine of the 4,520 decision boards playing against its own copy from empty. Starting one complete game at each training board recovers every training move frequency for this deterministic player in 7,082 source turns. When drawing starts from random legal play, keeping some empty starts and favoring boards with few prior observations increased the fraction of exact move matches on the 780 held-out boards. Count only turns taken by the player being reconstructed. For a player that randomizes its moves, measure both the number of distinct boards reached and error in the estimated move probabilities on those boards. [Sampling rules, game outcomes and uncertainty](TICTACTOE_SAMPLING.md)

### Phase 3 — Fit the visit scores

Use those observed fractions as training labels for a network scoring the current and resulting board, or the current board and candidate move. A network that sees only the resulting board provides a comparison when several moves share a successor. Report prediction error and distinguish fits on all positions from fits evaluated on omitted positions.

### Phase 4 — Compare immediate scores and whole-game utilities

First take the move with the largest immediate score. Then, using the **same weights**, take each candidate move, sample complete continuations under a declared rule for both players, and select the move with greatest average learned utility. Define the utility of the complete play before comparison. Examples use the learned score at the final move or the sum of mover-signed scores, optionally reducing the weight of later moves. Measure move agreement and win, draw and loss rates for both selection rules. [Implemented study](NEURAL_TICTACTOE_CONTROL.md)

### Phase 5: expand to Connect Four

Repeat the measurements on a larger game and report how the results change.

Why Connect Four:

- still discrete and deterministic
- still manageable on consumer hardware
- more interesting than tic-tac-toe
- more plausible place for a small CNN or AlphaZero-style setup

An RTX 5070 should be more than enough for small-scale versions of this experiment.

---

## Metrics to report

1. **Direct decoder fidelity**

   This measures how closely choices made directly from the recovered scores copy the original player. Report the fraction of matching moves for a fixed-move player and the differences between legal-move probabilities for a randomized player.

2. **Action agreement**

   Percentage of states where the return-value-guided policy chooses the same move as the original policy.

3. **Top-k agreement**

   The fraction of positions where the reference move appears among the evaluated model's `k` highest-scoring legal moves. Give `k`, the count, and the denominator.

4. **Move-probability differences**

   Total variation distance is half the sum of absolute differences between the players' legal-move probabilities. Cross-entropy is the mean negative log probability the recovered model assigns to a move drawn from the source. Kullback–Leibler (KL) divergence subtracts the source's cross-entropy with itself to give the excess on that scale.

5. **Win, draw and loss rates**

   Give each player's probabilities of winning, drawing and losing whole games. Evaluate the original and every recovered player against the same opponents as both X and O. Give each rate and its difference from the original player's rate. Also report games against the original player separately.

6. **Calibration of value predictions**

   For positions with similar predicted payoffs, compare the average prediction with the average payoff observed or calculated exactly. Give the number of observations and the difference in payoff points.

7. **Comparison with perfect play**

   The **minimax value** is the payoff a player can guarantee against an opponent that always makes its best reply. In tic-tac-toe this can be calculated exactly. Give the difference between each estimated payoff and this reference when perfect play is the intended target.

8. **Payoff forgone by a move**

   Give the best expected payoff available minus the chosen move's expected payoff, from the acting player's perspective. Specify who plays the remaining turns. Report differences caused by estimation error and differences already present with exact payoffs.

9. **Utility-factorization gap**

   Measure how much behavioral fidelity is lost when a direct policy score is constrained to arise from a declared expected-trajectory model.

---

## Key implementation cautions

### 1. Perspective and sign convention

Be explicit about whose value is being predicted.

Two common choices:

- **root-player perspective:** value is always from the viewpoint of the player whose move we are evaluating at the root
- **side-to-move perspective:** value is from the viewpoint of whoever is about to move in the current state

These lead to different formulas when comparing successor states. If this is not handled carefully, the recovered policy may systematically prefer losing moves.

### 2. Markov state definition

Make sure the state representation includes everything needed for future returns to depend only on the current state.

For tic-tac-toe, board + side-to-move is enough.

### 3. Legal move masking

Never let the policy or recovered argmax choose illegal actions.

### 4. Distribution shift

If value labels are collected only from states visited by the original policy, the value net may behave unpredictably on off-policy states. Keep evaluation focused on the same state distribution at first.

### 5. Symmetry handling

For tic-tac-toe and Connect Four, symmetry reduction or augmentation may improve sample efficiency a lot.

### 6. Value semantics and double counting

Record whether a learned value is a decoder score, instantaneous utility, terminal utility, or expected continuation return. Do not average or sum continuation values as though they were instantaneous rewards when the rollout expectation is already included.

### 7. Reconstruction versus optimization

Do not infer exact policy recovery merely because `Q^pi` is accurately estimated. Greedy expected-return selection can differ from the policy whose rollouts generated the labels.

### 8. Decoder matching

Do not judge reconstruction of a stochastic policy only by the `argmax` action. The decoder must reproduce the policy distribution when distributional behavior is part of the target.

---

## Minimal repo structure

Suggested initial files:

- `README.md` — project overview and plan
- `env.py` — tic-tac-toe environment wrapper and helpers
- `policy.py` — policy network and/or scripted policy
- `generate_rollouts.py` — create value targets from frozen policy
- `train_value.py` — train the value network
- `evaluate.py` — compare original and recovered policies
- `docs/selection_semantics.md` — value meanings and selection mechanisms
- `docs/policy_reconstruction_vs_utility_factorization.md` — full theoretical distinction between imitation and consequential factorization
- `notebooks/` or `plots/` — visualizations and diagnostics

---

## Suggested first milestone

A good first milestone is:

- build tic-tac-toe state encoding
- implement a decent policy
- construct an exact direct decoder-score baseline
- estimate `V^pi(s)` for every reachable state or a very large fraction of them
- train a small value net
- show how often greedy expected-return selection via `V^pi(T(s,a))` matches the original policy
- separate direct reconstruction error, value-estimation error, and genuine greedy-improvement differences

The resulting percentages and payoff differences quantify both forms of recovery on the same boards.

---

## Possible extensions

1. **Compare decoder-score, `V`, and direct `Q` reconstruction.**\
   This separates behavioral imitation from successor-state and action-return recovery.

2. **Use intentionally imperfect policies.**  
   This can show when greedy use of recovered return value reproduces a policy and when it improves or departs from it.

3. **Measure how reconstruction quality changes with rollout budget.**  
   This connects directly to the "sample many trajectories" idea.

4. **Use learned embeddings.**  
   Instead of valuing only raw board states, value a latent representation induced by the policy net.

5. **Move beyond perfect-information games.**  
   This would force the repo to confront the trajectory/history and lottery issues more directly.

6. **Test lottery preferences explicitly.**\
   Compare choices among induced trajectory distributions with the expectations predicted by a recovered cardinal value artifact.

7. **Measure utility-factorization complexity.**\
   Ask how simple, stable, and transferable a trajectory utility can remain while preserving the direct decoder's behavioral fidelity.

---

## What the evidence measures

The mathematical representation question calls for an explicit construction and proof under stated assumptions. For learned scores, report move agreement or move-probability distance, differences in action rankings, and variation across independent recoveries.

For values learned from game outcomes, report prediction error, the frequency and payoff cost of deviations, and the change in win, draw, and loss probabilities. To compare an explanation based on consequences with direct imitation, give its size, prediction error on unseen choices, and the variation across fits. Record the population, weights, and units for each comparison.

---

## Background / inspiration

- Thoth-Hermes, *Condensed response to "hidden complexity of wishes"*  
  https://thothhermes.substack.com/p/condensed-response-to-hidden-complexity

- Silver et al., *Mastering Chess and Shogi by Self-Play with a General Reinforcement Learning Algorithm* (AlphaZero)  
  https://arxiv.org/abs/1712.01815

- McIlroy-Young et al., *Amortized Planning with Large-Scale Transformers: A Case Study on Chess*  
  https://arxiv.org/abs/2402.04494

---

## Continuing the project

Use the current roadmap to resume work. The tic-tac-toe environment, tabular rollout comparisons, PyTorch trainers, checkpoint replay and independent training checks are implemented. The next research phases and their dependencies are recorded in the TODO. [Current work](TODO.md#resume-here) · [Verification and reporting rules](AGENTS.md)
