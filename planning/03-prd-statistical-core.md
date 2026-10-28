# 03 — PRD: Statistical Core (Belief, Answer Model, Selection, Online Learning)

**Workstream:** B (statistical core) · **Priority:** P0
**Depends on:** contracts in 00 §5. Builds on synthetic fixtures (S-01) until 02 delivers `cells_prior`.
**Feeds:** 04 (synthesis uses the same EIG), 05 (eval), 06 (app)

## 1. Goal
Implement the online inference engine and the offline model fitting it needs:

1. **Entity prior** π_0 from popularity.
2. **Answer model**: a Beta posterior on θ[e,q], seeded by `cells_prior`, plus an embedding-based model that fills cold cells.
3. **Emission model** C: how players' 5-level answers depend on the truth.
4. **Bayes update** of the belief over entities.
5. **Question selection**: expected information gain (EIG), with optional Thompson sampling over the answer model.
6. **Guess/stop policy.**
7. **Online learning** from finished games.

Everything is vectorized NumPy over dense `[N, M]` arrays. The performance target is under 100 ms per turn at N = 2,000, M = 1,000.

## 2. Entity prior
```
log π_0(e) = γ · log(1 + sitelinks_e)            (popularity term)
π_0       ← (1 − ε) · softmax(log π_0) + ε / N     (uniform floor for robustness)
```
- γ ∈ [0, 1.5] is tuned in 05 against the target distribution of human games. γ = 0 is uniform. Default γ = 0.7.
- ε = 0.05 keeps obscure entities guessable.
- Stored as `entities.log_prior` and in `model_state.npz`.

## 3. Answer model (Beta posterior per cell)
For each cell, `θ[e,q] ~ Beta(α[e,q], β[e,q])`, initialized from `cells_prior`:
```
α = κ · μ,    β = κ · (1 − μ),    θ̄ = α / (α + β)
```
**Posterior predictive for one answer is exact and linear in θ̄:**
```
P(a | e, q) = E_θ[ θ·C[1,a] + (1−θ)·C[0,a] ] = θ̄·C[1,a] + (1−θ̄)·C[0,a]
```
Within a game each question is asked at most once, so there is no within-game correlation to model. `θ̄` is all the online loop needs. The full Beta (α, β) matters for Thompson sampling (§7.3) and online learning (§9).

## 4. Emission model C
`C[z, a] = P(player answers a | truth z)`, a 2×5 row-stochastic matrix.

- **Initialization:** the pooled AllenAI confusion matrix `Π_allenai` from the Dawid–Skene fit (02 §4). AllenAI annotators are real people answering 20Q-style questions, so their noise is the best available proxy for player noise.
- **Floor:** every entry ≥ 1e-3, then renormalize. This guarantees no single answer can zero out an entity. It's the formal version of "a wrong answer weakens, doesn't eliminate."
- **"Don't know":** if `C[1,2] ≈ C[0,2]`, a "don't know" answer is automatically near-uninformative. No special-casing.
- **v2 (optional):** a C per question group g, with hierarchical shrinkage toward the pooled C:
  `C_g ~ Dirichlet(s · C_pooled + counts_g)`.

## 5. Embedding answer model (cold-cell generalization)

### 5.1 Purpose
Predict `μ_embed[e,q]` for cells with no labels, including newly synthesized questions (04) and new entities. It is used only as a prior component (02 §5), never directly in the update.

### 5.2 Model
- **Frozen features:**
  - `f_e` = sentence-transformer embedding of `"{label}: {description}"`
  - `g_q` = embedding of the question text
  - Start with a 384-d model; try 768-d if the held-out gain justifies it.
- **Low-rank bilinear model with side-information biases:**
  ```
  logit θ̂[e,q] = (Uᵀ f_e) · (Vᵀ g_q) + hᵀ g_q + kᵀ f_e + b_0,     U, V ∈ ℝ^{d×r},  r = 32
  ```
  Every term is a function of features, so the model generalizes to unseen entities **and** unseen questions. No free per-ID parameters in v1.
- **Training targets:** the DS posteriors `r_eq` on labeled cells (soft labels).
- **Loss:** certainty-weighted BCE plus L2:
  ```
  L = Σ_{labeled} w_eq · BCE(σ(logit), r_eq) + λ (‖U‖² + ‖V‖² + ‖h‖² + ‖k‖²),     w_eq = |2 r_eq − 1|
  ```
- **Splits** (both reported):
  - *entity-cold*: 15% of entities fully held out
  - *question-cold*: 10% of questions fully held out
- **Calibration:** temperature scaling on the held-out split.
- **Prior strength:** `κ_embed` is grid-searched over {0.5, 1, 2, 4, 8} to maximize the held-out log predictive under the Beta-Bernoulli model with C.

### 5.3 Training details
PyTorch, Adam (lr 1e-3), batch 4,096 cells, early stopping on held-out log-loss, roughly minutes on CPU. Export U, V, h, k, b_0 into `model_state.npz` so inference is NumPy-only.

## 6. Belief and Bayes update
State is `log_pi: float64[N]`.
```
log π_{t+1}(e) = log π_t(e) + λ_lik · log P(a_t | e, q_t) − logsumexp(·)
```
- λ_lik ∈ (0, 1] is an optional likelihood tempering exponent for robustness to a misspecified C. Default 1; tuned in 05.
- **Rejected guess:** `log π(e_guess) = −∞` (the player told us explicitly), then renormalize.
- **Invariant tests:**
  - π sums to 1 (within 1e-9).
  - An answer with `C[1,a] = C[0,a]` leaves π unchanged.
  - Order of answers doesn't matter (commutativity).
  - An entity's posterior ratio moves in the direction implied by `C[1,a] / C[0,a]` and `θ̄`.

## 7. Question selection

### 7.1 Expected information gain
For question q, with the current belief π:
```
EIG(q) = H( Σ_e π(e) P(·|e,q) ) − Σ_e π(e) H( P(·|e,q) )
```
It lies between 0 and log 5. **Efficient form:** because P is linear in θ̄, the marginal predictive is
```
s_q        = Σ_e π(e) θ̄[e,q]                      (one matrix-vector product: s = θ̄ᵀ π)
m_q[a]     = C[0,a] + s_q (C[1,a] − C[0,a])
H_marg(q)  = H(m_q)
H_cond(q)  = Σ_e π(e) h(θ̄[e,q]),   h(θ) = H(θ C[1] + (1−θ) C[0])
```
`h` is a smooth scalar function. Evaluate it exactly over the `[K, M]` block, or with a 1,024-point lookup table plus linear interpolation (error < 1e-5 nats). Total cost is O(K·M).

### 7.2 Candidate restriction
- After turn 3, restrict to the top-K entities covering 99.9% of the posterior mass (K ≤ 500) and renormalize within that set for the EIG computation only. The update always runs over all N.
- Exclude questions already asked. Exclude questions whose `s_q` is outside [0.02, 0.98], since they are near-certain.
- Synthesized candidates (04) join the candidate set each turn with their own θ̄ column.

### 7.3 Thompson-sampled EIG
- Draw `θ̃[e,q] ~ Beta(α, β)` over the `[K, M]` block, compute EIG with θ̃ in place of θ̄, and ask the argmax.
- The Bayes update still uses θ̄. Thompson sampling only perturbs *which* question gets asked.
- **Why:** cells with few pseudo-counts sometimes look informative, so they get asked and then learned from (§9). Every game becomes active data collection on the model's most uncertain cells.
- **Cost:** about 0.5M Beta draws per turn at K = 500, M = 1,000, which takes tens of ms with `rng.beta`.
- **Config:** `selection: {mode: greedy|thompson|eps_thompson, eps: 0.3}`. `eps_thompson` uses Thompson with probability ε, otherwise greedy, which bounds the cost in turns.
- **Ablation (05):** greedy vs thompson vs eps_thompson on questions-to-success and on learning speed across sequential simulated games.

### 7.4 Out of scope for v1
Multi-step lookahead / MCTS. We implement one-step EIG and measure its gap to an exact dynamic-programming oracle on a small deterministic subset (05 §4.4).

## 8. Guess and stop policy
- **Guess** `argmax π` when any of these hold:
  - `max π ≥ τ_guess` (default 0.85)
  - turn = T_max (20)
  - `max_q EIG(q) < ε_eig` (1e-3 nats: nothing left to learn)
- **Up to G = 3 guesses.** After a rejected guess, apply §6's rejection update and continue, with T_max extended by 5.
- τ_guess is tuned in 05 to maximize success within the turn budget.
- v2 alternative: a decision-theoretic stop that guesses when expected success from guessing now beats the expected success after one more EIG question.

## 9. Online learning from finished games
Applies only to **human** games with a revealed target e\*. **Simulated games never update the model.** That would feed the simulator's table into the model and corrupt evaluation.

For each turn (q_t, a_t) of the game:
```
θ̄       = α[e*,q_t] / (α[e*,q_t] + β[e*,q_t])
r       = θ̄ C[1,a_t] / (θ̄ C[1,a_t] + (1 − θ̄) C[0,a_t])        # P(z = 1 | a_t)
α[e*,q_t] += ω · r
β[e*,q_t] += ω · (1 − r)
C_counts[1, a_t] += ω · r ;   C_counts[0, a_t] += ω · (1 − r)
```
- This is assumed-density filtering: the exact posterior after a mixture likelihood isn't Beta, so we moment-match back into a Beta via soft counts.
- `C = normalize(C_counts + C_prior_pseudocounts)`, then apply the floor (§4).
- ω = 1 for human games. Cap the total per-game influence (Σω ≤ 25) as protection against trolls.
- **Fuzziness parameters** τ_p are re-fit by MAP during `make refit` (04 §4.2).
- **Persistence:** online updates append to `data/processed/online_counts.parquet`, keyed by `(entity qid, question_key)` so they survive index reassignment on refit. `make refit` rebuilds `model_state.npz` from `cells_prior` plus all counts, so the state is always reproducible from logs.
- **Unrevealed games** (player quits) are logged but not learned from in v1.

## 10. Engine API (`aki/model/engine.py`)
```python
class GameEngine:
    def __init__(self, state: ModelState, cfg: EngineConfig, rng: np.random.Generator): ...
    def next_question(self) -> QuestionRef            # selection (§7), includes synth candidates
    def observe(self, question_id: int, answer: int) -> None   # Bayes update (§6)
    def maybe_guess(self) -> int | None               # stop policy (§8)
    def reject_guess(self, entity_id: int) -> None
    def top_k(self, k: int = 5) -> list[tuple[int, float]]
    def transcript(self) -> list[Turn]                # for logging (06)
```
Pure functions in `belief.py`, `eig.py`, `thompson.py`, `emission.py`. The engine only wires state. No I/O inside the engine.

## 11. Tickets

### S-01 Synthetic fixture generator ⭐ start here
- **Purpose:** unblock all of workstream B before real data exists, and provide a planted ground truth.
- **Design:**
  - N entities in 6 latent clusters, each with a binary latent feature vector (D = 120, cluster-specific Bernoulli rates) and 4 numeric latents.
  - Questions: feature questions (θ = 0.95/0.05 by feature, 10% "graded" questions with θ ∈ (0.3, 0.7)) and threshold questions on the numeric latents.
  - A true C (e.g. diagonal-heavy with a "probably" spillover).
  - `cells_prior` = true θ corrupted by simulated labeling noise (flip 8%, blur toward 0.5 with κ ∈ [2, 20]).
- **Outputs:** `aki/sim/fixtures.py` → writes all contract tables to `data/fixtures/`.
- **Acceptance:** deterministic given a seed; documented generative process; the true θ and C are saved for evaluation.

### S-02 Belief + Bayes update
- **Outputs:** `belief.py` (`init_log_pi`, `update`, `reject`, `normalize`).
- **Acceptance:** §6 invariants as hypothesis tests.

### S-03 Emission model
- **Outputs:** `emission.py` (`from_ds_confusion`, `apply_floor`, `update_counts`, `normalize`).
- **Acceptance:** rows sum to 1; floor respected; count updates tested against hand-computed examples.

### S-04 EIG
- **Outputs:** `eig.py` (`eig_all(theta_bar, log_pi, C, mask) -> float[M]`) with the linear-marginal trick and an `h(θ)` lookup table.
- **Acceptance:** matches the brute-force N×M×5 computation within 1e-6 on random inputs; 0 ≤ EIG ≤ log 5; under 30 ms at K = 500, M = 1,000.

### S-05 Thompson selection
- **Outputs:** `thompson.py` (`select(alpha, beta, log_pi, C, rng, mode, eps)`).
- **Acceptance:** with κ → ∞, Thompson equals greedy (test); seeded determinism; benchmark.

### S-06 Engine + stop policy
- **Outputs:** `engine.py`, `EngineConfig` (pydantic).
- **Acceptance:** on S-01 fixtures with true θ and C, greedy EIG identifies the target in about log₂N + small overhead questions with noise-free answers (sanity: ≤ log₂N + 3 on average for N = 1,000).

### S-07 ModelState builder
- **Inputs:** `entities`, `cells_prior`, DS result (for C), optional embedding model.
- **Outputs:** `state.py` (`build_state(...) -> ModelState`, `save`/`load` npz), `make fit`.
- **Acceptance:** shapes validated against the contracts; round-trip save/load is exact.

### S-08 Embedding answer model
- **Outputs:** `embed_model.py` (train, evaluate, calibrate, export), `reports/embed_model.md`.
- **Acceptance:** beats the base-rate prior on held-out log-loss in both entity-cold and question-cold splits; reliability diagram; κ_embed chosen.

### S-09 Online learning + refit
- **Outputs:** `online.py` (`apply_game(state, game_log)`), `make refit`.
- **Acceptance:** simulated games are rejected (assert on `player_type`); per-game influence cap; refit from logs reproduces the online state exactly.

### S-10 Performance pass
- **Acceptance:** `pytest-benchmark` suite; a full turn under 100 ms at N = 2,000, M = 1,000 (+ 200 synth candidates).

## 12. Open questions for the team
1. Per-group C (v2) vs pooled C: decide after seeing the AllenAI spread by question type.
2. Should "probably" answers update α/β at partial strength? The ADF update already handles this through C; revisit only if human-game calibration is off.
3. Is a uniform ε floor in π_0 enough, or do we need a "none of the above" pseudo-entity to detect out-of-set targets? (Useful for the demo: "I don't know who that is.")
