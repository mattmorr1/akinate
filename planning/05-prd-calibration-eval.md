# 05 — PRD: Calibration & Evaluation

**Workstream:** C (shared) · **Priority:** calibration P0 (runs with the labeling pilot), evaluation P1
**Depends on:** 02, 03, 04 · **Feeds:** final report

## 1. Goals
1. **Calibration:** show that the prior table's probabilities mean what they say, especially for cells only the LLM labeled.
2. **Evaluation:** measure guessing performance against baselines and ablations with honest uncertainty, using simulated players that are independent of the model's beliefs plus a human study.
3. **Tuning:** set hyperparameters on a tuning split that is disjoint from test targets.

## 2. Calibration (P0)

### 2.1 Held-out-source calibration (the key test)
Most cells are covered only by the LLM. To estimate how well DS-calibrated LLM-only cells match reality:
1. Randomly hold out 20% of cells that have **both** Wikidata gold and LLM labels.
2. Refit DS with those cells' Wikidata labels removed, so the held-out cells are LLM-only.
3. Compare the resulting `μ` to the held-out gold.

**Metrics:**
- Brier score
- log-loss
- ECE with 15 equal-mass bins
- reliability diagram, per template family and overall

**Comparisons:**
- raw LLM label (code → fixed map: yes = 0.95, probably = 0.75, unknown = 0.5, probably_not = 0.25, no = 0.05)
- DS-calibrated μ
- embedding model μ_embed
- pooled μ

**Exit criterion:** DS-calibrated ECE < raw ECE in ≥ 80% of families.

### 2.2 LLM vs human answer distributions (AllenAI)
Run the selected LLM on ~2,000 sampled AllenAI (subject, question) pairs, using the AllenAI question text as asked, and compare with the human annotator distribution:
- Spearman correlation between the LLM code and the mean human code.
- The 5×5 joint table of LLM code vs human code.
- The share of pairs where the LLM is more extreme than the human median, which measures the expert-vs-player gap.

This tells us whether "answer as a typical player" in the prompt worked, and it validates the initial emission matrix C.

### 2.3 Prior-strength calibration (κ)
Using human-game answers once available (pilot human games early in week 3), compute the predictive log-likelihood of observed answers under the Beta-Bernoulli model with C, as a function of the κ scale η (02 §4.4). Pick η by maximum held-out log-likelihood. Before human data exists, use AllenAI cells as a proxy.

### 2.4 Guess-confidence calibration
At guess time, bin `max π` and compare against the empirical success rate. A well-calibrated engine has `P(correct | max π ≈ p) ≈ p`. Overconfidence here usually means C is too sharp or κ is too large.

## 3. Simulated players

### 3.1 Independence requirement
If the simulator answers from the same table the model believes, every metric is optimistic and every ablation is meaningless. The simulator's truth must come from sources the model did not see, or saw only partially.

### 3.2 Simulator truth tables (report results for each)

| Sim | θ_sim source | Use |
|---|---|---|
| **S-fixture** | planted θ from S-01 | algorithm correctness; exact oracle comparisons |
| **S-cross** | Wikidata/McRae gold where available, otherwise labels from a **second, different LLM** (LLM-B) | main realistic sim; the model never sees LLM-B |
| **S-pessimistic** | LLM-B labels only, everywhere | lower bound |

**Caveat (state in the report):** S-cross shares Wikidata facts with the model's prior on gold cells, so it remains optimistic for Wikidata-heavy questions. The human study is the final arbiter.

### 3.3 Answer generation
For target e\* and question q:
1. Draw `z ~ Bernoulli(θ_sim[e*,q])`. For numeric questions, `θ_sim = σ((x' − t)/τ_true_p)` with τ_true_p ≠ the model's τ0.
2. Draw `a ~ C_sim[z, ·]`, with C_sim taken from the AllenAI annotator spread, **not** from the model's fitted C.
3. With probability ρ, replace a with a uniform random answer (noise injection), ρ ∈ {0, 0.05, 0.10, 0.20}.

### 3.4 Targets
- **Tuning split:** 30% of entities. **Test split:** 70%. Stratify by category.
- Sample targets both uniformly and by popularity (γ_sim = 0.7). Report both.
- Out-of-set targets (only for testing the "I don't know" behavior): 50 entities not in the candidate set, with θ_sim from LLM-B.

## 4. Metrics & statistics

### 4.1 Primary metrics
- **Success@20** (correct within 20 questions and ≤ 3 guesses), with Wilson 95% CI.
- **Questions to success**: mean and median among successes, plus the full **survival curve** P(success by turn t).
- **Robustness curve**: Success@20 vs noise rate ρ.

### 4.2 Secondary metrics
- Posterior entropy H(π_t) per turn (mean ± CI).
- Target rank trajectory.
- Guess-confidence calibration (§2.4).
- Answer-model held-out Brier and log-loss (§2.1).
- Latency per turn (p50, p95).

### 4.3 Statistical procedure
- **Paired design:** every condition plays the same (target, seed) list, so comparisons are paired.
- **Success rates:** McNemar's test. **Questions to success:** paired bootstrap (10,000 resamples) of the mean difference. Report effect sizes with 95% CIs, not only p-values.
- **Multiple comparisons:** Holm–Bonferroni across the ablation family.
- **Simulated n:** 2,000 games per condition per sim, which is cheap and gives CIs of about ±2 points on success rates.

### 4.4 Oracle gap (small deterministic subset)
Sample 64 entities and 40 binary questions with noise-free deterministic answers from S-fixture. Compute the exact dynamic-programming oracle for expected questions to identification, and report greedy EIG's gap to it. This shows how much one-step myopia costs and puts a number on "lookahead is out of scope."

## 5. Baselines and ablations

### 5.1 Baselines
| ID | System |
|---|---|
| B0 | Random question from the static bank; same Bayes update and stop rule |
| B1 | Greedy EIG, static bank, prior = raw LLM label map (no DS, no gold), uniform π_0 |
| B2 | Greedy EIG, static bank, DS prior; no embedding model, no synthesis, no Thompson |
| B3 | LLM-as-guesser: the local LLM plays 20 Questions directly against the sim (free-form questions and guesses; the sim answers its questions with LLM-B; success = fuzzy label match to the target). This is the only place an LLM is in the loop, and it is only a baseline. |
| Full | DS prior + embedding model + synthesis + Thompson (ε) + tuned γ, τ_guess, λ_lik |

### 5.2 Ablations (each removes one thing from Full)
−Thompson (greedy) · −synthesis · −numeric fuzz (τ → 0) · −embedding model · −DS (raw LLM map) · −C floor (allows hard elimination) · −popularity prior (γ = 0)

### 5.3 Learning-speed experiment (Thompson's real claim)
Thompson sampling's benefit is learning, not single-game efficiency. In a **sandboxed copy** of the state (`allow_sim_updates=True`, never persisted), play 2,000 sequential S-cross games with online learning on. Compare greedy vs Thompson vs ε-Thompson on:
- Success@20 over a rolling window of 200 games.
- Mean absolute error between the model's θ̄ and θ_sim on cells touched.

This is the only place simulated games update a model.

## 6. Human study
- **App:** Streamlit (06).
- **Two modes:**
  - *Free*: the player picks anything in the domain; out-of-set targets get logged.
  - *Suggested*: the player picks from 12 random in-set suggestions, which reduces out-of-set noise but introduces selection.
- **Design:** each participant plays both B2 and Full, in randomized order, with different targets.
- **Power:** detecting a 70% → 85% success difference (α = 0.05, power 0.8, two proportions) needs about **120 games per arm**. If we can't reach that, the human study instead serves as a *validation of the simulator*: report human Success@20 with a Wilson CI and check that it falls inside the S-cross vs S-pessimistic range.
- **Data:** anonymous game logs only, with no personal information. Confirm with the course instructor whether any human-subjects review applies to a class project.
- **Learning:** human games feed online learning (03 §9) only *after* the evaluation snapshot is frozen, so evaluation uses a fixed model version.

## 7. Hyperparameter tuning
Parameters: γ, τ_guess, λ_lik, η (κ scale), κ_embed, ε (Thompson).
- Random search over 60 configs on the **tuning split** under S-cross with ρ = 0.10. The objective is Success@20, with mean questions as the tiebreak.
- Freeze the config, record its hash, then run the test split once. Never tune on test targets or human games.

## 8. Tickets

### E-01 Simulated player
- **Outputs:** `aki/sim/player.py` (`SimPlayer(theta_sim, C_sim, tau_true, rho, rng).answer(e*, q)`) for S-fixture, S-cross, and S-pessimistic.
- **Acceptance:**
  - empirical answer frequencies match `C_sim` within sampling error (χ² test)
  - noise injection rate verified
  - LLM-B labels are never loaded by the model side (import-boundary test)

### E-02 Stats utilities
- **Outputs:** `aki/eval/metrics.py` (Wilson CI, paired bootstrap, McNemar, Holm, survival curve, ECE with equal-mass bins).
- **Acceptance:** tests against `statsmodels` / `scipy` reference values.

### E-03 Calibration harness ⭐ P0, runs with the pilot
- **Outputs:** `aki/eval/calibration.py`, `reports/calibration.md` (§2.1, §2.2, reliability diagrams).
- **Acceptance:** runs on pilot labels; the held-out-source procedure leaks no held-out labels into the DS fit (test).

### E-04 Baselines B0–B3
- **Acceptance:** B0–B2 share the engine and differ only by config; B3 is run through the same harness, logging, and metrics.

### E-05 DP oracle
- **Acceptance:** exact recursion with memoization on bitmask candidate sets (N = 64); matches brute force on N = 12.

### E-06 Ablation + baseline runner
- **Outputs:** `make eval` runs every condition × sim × ρ on the paired target list.
- **Acceptance:** parallel across cores; results to `data/processed/eval_runs.parquet`.

### E-07 Tuning harness
- **Acceptance:** split enforcement (assert no test target in tuning); the frozen config hash is written to the report.

### E-08 Human study protocol + analysis
- **Outputs:** `docs/human_study.md` (script, consent text, modes), analysis notebook → `reports/human_study.md`.
- **Acceptance:** randomization of condition order logged per session.

### E-09 Report generator
- **Outputs:** `reports/eval_<date>.md` with all tables, CIs, survival curves, robustness curves, and calibration plots.
- **Acceptance:** fully regenerated from `eval_runs.parquet` and `games.parquet`.
