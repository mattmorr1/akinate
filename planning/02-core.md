# 02 — Core: Labels, θ Table, Engine, Evaluation, App

**Priority:** P0 · **Depends on:** 01 tables · **Notation:** 00 §2

## 1. LLM labeling (L-01, L-02)

**Goal:** one LLM answer per applicable (entity, question) cell, cached and resumable.

- **Model:** a local 7–14B instruct model through Ollama. In L-02, try 2–3 on the pilot and pick by agreement with Wikidata (§2) and throughput. Record the model tag and digest in config.
- **Prompt (`aki/labeling/prompt.txt`):** answer as a *typical player*, not an expert, on the 5-level scale. Disambiguate with the Wikidata description ("Mercury (planet)" vs "Freddie Mercury"). Send B ≈ 40 questions per call under short IDs, and force JSON output with Ollama's `format` schema.
  ```text
  SYSTEM: You are helping build a 20-questions game. Answer each question the way a typical
  well-informed adult would if they were thinking of this {category}. Use one of:
  yes | probably | unknown | probably_not | no. Use common knowledge, not obscure facts.
  USER:   {category}: {label} — {description}
          q017: Is your person a musician?  ...
          Return JSON: {"answers": {"q017": "...", ...}}
  ```
- **Sampling:** k = 1, temperature 0. Only applicable cells (`applies_to` contains the entity's category).
- **Cache:** one JSON file per call in `data/interim/llm/<sha256(model digest, prompt, entity, question keys)>.json`, the same pattern as the Wikidata cache. A rerun makes zero LLM calls.
- **Failures:** retry once with only the missing keys; after that, leave the cells unlabeled and count them. Alert if more than 2% fail to parse.
- **Budget:** N = 2,000 × ~200 applicable / B = 40 ≈ 10k calls. At ~6 s per call with 4-way parallelism that is ~4 h. If the pilot rate is far off: use a GPU node on BU's cluster, or a smaller model if agreement holds, or a larger B.

## 2. θ table and calibration (L-03)

**Wikidata labels.** These are derived from `facts`. Under open world (00 §1), absence never creates a *no*:

| Question kind | `wikidata` label | `wikidata_absent` label |
|---|---|---|
| categorical | yes if any value (after class closure) matches | no, if the entity has other values for the pid but not this one |
| numeric | yes/no from value vs threshold | none |
| derived boolean (01 §6.3) | per its rule | none |

**Calibrating the LLM.** On cells that have both a Wikidata yes/no label (including `wikidata_absent`) and an LLM answer `a`:
```
c[a] = (#{Wikidata yes, LLM said a} + 1) / (#{LLM said a} + 2)          a ∈ A, 5 numbers
```
`c` maps an LLM answer to the probability that it is true. Fit it on 70% of the overlap cells. On the other 30%, report a reliability table and log-loss against two references: the raw map (0.95, 0.75, 0.5, 0.25, 0.05) and a constant base rate. This is the project's calibration result.

**Assembling θ** (first rule that applies):
```
θ[e,q] = θ_wd_yes (0.97) if wikidata says yes;   θ_wd_no (0.03) if wikidata says no (numeric/boolean, or a
                                                   categorical template flagged absent_means_no)
       = P(true | LLM answers of theta.sources)      if the cell has an LLM label and theta.reliability is on
       = mean over theta.sources of raw_map[a_llm]   if the cell has an LLM label and it is off
       = theta_na (0.05)     if q does not apply to e's category
       = 0.5                 otherwise (unlabeled)
```
θ uses the raw map (0.95, 0.75, 0.5, 0.25, 0.05), not `c`: against the article-reading player the raw map wins and
success is monotone in the blend toward it (experiments 2026-11-01, v2 candidates). `c` is fit to Wikidata, whose
positive claims are incomplete, so it flattens θ. The pooled `c` stays as the calibration report and as the
"Calibrated c" eval ablation; the `pooled | per_source | per_kind` rule switch and the blend are deleted. With more
than one source in `theta.sources`, labelers that disagree put the cell near 0.5.
**Per-question reliability.** A two-coin Dawid–Skene fit per question over `theta.reliability.annotators` (qwen,
llama, the player) on the eval's tuning entities gives a base rate p_q and each source's sensitivity and specificity,
shrunk toward the source's pooled rates and clipped to [0.5, 0.99]. An LLM cell's θ is the posterior from θ's own
sources, clipped to [θ_wd_no, θ_wd_yes]. The annotators are correlated 8B models, so the rates are optimistic.
`wikidata_absent` is used only for calibration, except on templates flagged `absent_means_no` (continent: the
property is effectively single-valued, so another value decides no). Elsewhere it is often Wikidata incompleteness
(memberships). Write `theta.npy` plus `reports/calibration.md` (the `c` table, reliability, coverage by source).

## 3. Engine (S-01)

**Prior.** `log π_0 = log((1−ε)·softmax(γ·log1p(sitelinks)) + ε/N)` with γ = 0.7 and ε = 0.05, tuned in §5 (`aki/model/prior.py`, done).

**Emission matrix C.** Fixed in config for serving. The eval also fits one from the dense player answers on the
tuning entities (`engine.fit_emission`: θ as soft truth, so it is the θ → answer channel) and reports
"Full, fitted C". With the config C a perfect 50/50 question is worth at most 0.46 bits (experiments 2026-11-11). Floor every entry at 1e-3 and renormalize, so that no single answer can eliminate an entity. Default rows over (yes, probably, don't know, probably not, no):
`C[1] = (0.70, 0.15, 0.08, 0.04, 0.03)`, `C[0]` = the same row reversed.

**Bayes update.**
```
log π_{t+1}(e) = log π_t(e) + log( θ[e,q]·C[1,a] + (1−θ[e,q])·C[0,a] ) − logsumexp(·)
```
After a rejected guess, set `log π(e) = −∞` and renormalize.

**EIG.** P(a | e,q) is linear in θ, and θ and C are fixed, so per-cell entropies are precomputed once:
```
hθ[e,q] = H( θ[e,q]·C[1] + (1−θ[e,q])·C[0] )           [N,M], computed once at load
s       = θᵀ π                                          [M]
EIG(q)  = H( C[0] + s_q·(C[1] − C[0]) ) − (hθᵀ π)_q      ∈ [0, log 5]
```
Each turn costs two mat-vecs, about 4M flops (under 5 ms at N = 2,000, M = 1,000). Questions already asked are masked out. Ask `argmax EIG`.

**Guess policy.** Guess `argmax π` when any of these hold: `max π ≥ τ_guess` (0.85), turn = T_max (20), or `max EIG < 1e-3`. Allow up to 3 guesses. A rejected guess extends T_max by 5.

**API (`aki/model/engine.py`).** Pure functions over a small state, with no I/O:
```python
@dataclass(slots=True)
class Game: log_pi: NDArray[float64]; asked: NDArray[bool_]; turn: int; t_max: int; guesses_left: int
def new_game(log_prior, n_questions, cfg) -> Game
def observe(g, theta, C, j, a) -> None
def eig(theta, h_theta, C, log_pi, asked) -> NDArray[float64]
def next_question(g, theta, h_theta, C) -> int
def maybe_guess(g, theta, h_theta, C, cfg) -> int | None
def reject(g, i) -> None
```

**Tests.** π sums to 1. An answer with `C[1,a] = C[0,a]` leaves π unchanged. The order of answers doesn't matter. `eig` matches a brute-force N×M×5 computation within 1e-9. On a noise-free toy table with N = 1,024, the target is found in ≤ log₂N + 3 questions on average.

## 4. Reproducibility of a run
Every eval run writes `train/runs/<date>-<slug>/` (config, metrics, notes) and gets an `experiments/` entry when its numbers are cited.

## 5. Evaluation (E-01, E-02, E-03)

**Simulated player (E-01).** Its truth must not be the model's θ (00 §1):
- `θ_sim` = Wikidata labels where they decide. Elsewhere, use labels from a **second LLM of a different model family** (LLM-B, the same runner with a different config), mapped through the raw map. The model never sees LLM-B.
- Answer generation: `z ~ Bernoulli(θ_sim)`, then `a ~ C_sim[z]`, where C_sim is noisier than the model's C. With probability ρ ∈ {0, 0.1, 0.2}, replace the answer with a uniform random one.
- Caveat for the report: the simulator shares Wikidata with the model on decided cells, so it is optimistic there. The human games are the final check.
- **Player sim (E-04, headline):** `make player` has LLM-B read each target's enwiki article and answer every
  applicable cell once, 40 questions per call, into `labels_player.parquet`. `sim: player` evals then read that matrix
  (ρ slip on top, no C_sim), so they need no LLM. The eval refuses a player whose model also labeled θ.

**Eval runner (E-02).**
- Entities are split into tuning (30%) and test (70%), stratified by category. Targets are sampled by popularity and uniformly, and both are reported. Run 1,000 games per condition with paired seeds, so every system faces the same targets and answers.
- **Metrics:**
  - success: a correct guess within the game (3 guesses; 20 questions, +5 per rejected guess), with a Wilson CI
  - questions to success, with a bootstrap CI
  - paired differences between systems, by McNemar test or paired bootstrap
- **Systems:**
  - **B0:** random question, same update and guess rule
  - **B2–B4:** prior only, hard elimination, half-split question
  - **Full:** greedy EIG with raw-map θ
  - **Ablations:** calibrated `c` instead of the raw map; γ = 0; t_max 25 and 30; fitted C (player sim);
    ensemble θ over `eval.ensemble` label profiles (flagged in its name when one is the simulator's own model)
  - **Label quality** (player sim): per-cell agreement and log-likelihood of each θ against the player, no games
- **Tuning:** grid over γ ∈ {0, 0.7} × τ_guess ∈ {0.8, 0.9, 0.95} on the tuning split with ρ = 0.1 (the 4 × 5 grid was flat inside its CIs). Freeze the config, then run the test split once.

**Human study (E-03).** At least 30 anonymous games from classmates through the app. Report success with a Wilson CI and check that it falls inside the simulated ρ range. With this n, the human study validates the simulator rather than comparing systems. Ask the instructor whether human-subjects review applies.

## 6. App (A-01)
- Streamlit. `theta`, `hθ` and the entities are loaded once with `st.cache_resource`. The `Game` lives in `st.session_state`.
- Five answer buttons plus Undo (Undo replays the transcript; the update commutes, so this is exact). A guess screen with Yes/No. On loss: "Who were you thinking of?" with search over labels, or "not in the list".
- **Debug panel:** top-10 posterior bars, the EIG of the chosen question vs the runner-up, and posterior entropy per turn. This is the main demo asset.
- Each game is appended to `data/processed/games/<uuid>.jsonl` (00 §5). There are no LLM calls in the app.

## 7. Stretch (only after week 4; each has a trigger)
| Item | Add when |
|---|---|
| Online learning: per-cell Beta counts from human games with a revealed target, keyed by (qid, question_key) | ≥ 100 human games logged |
| Question mining (`make mine`, `aki/labeling/mine.py`): the LLM proposes questions for clusters of look-alike tuning entities; rank by EIG inside the cluster; a person reviews `data/interim/mine/candidates.yaml` before anything enters `manual_questions.yaml` | chosen EIG falls below ~0.2 bits by turn 20 (it does: experiments 2026-11-11) |
| Learning C from human games or AllenAI 20Q | the human success rate falls well outside the sim range |
| Thompson-sampled EIG | online learning exists (it only pays off through learning) |
| Embedding model for unlabeled cells | > 5% of applicable cells end up unlabeled |
| On-demand numeric thresholds with fuzziness | the debug panel shows numeric questions running out early |

## 8. Tickets

### L-01 Ollama client + labeling runner
- **Outputs:** `aki/labeling/{ollama.py,runner.py,prompt.txt}`, `make label`, rows in `labels.parquet`.
- **Acceptance:** a cached rerun makes zero LLM calls; JSON validated against the question keys; parse-failure rate logged.

### L-02 Pilot labeling + model choice
- **Inputs:** the pilot corpus (01 §8).
- **Outputs:** an `experiments/` entry with per-model agreement with Wikidata per template, calls/hour, and the chosen model.

### L-03 Wikidata labels + calibration → θ
- **Outputs:** `aki/model/theta.py`, `make theta`, `theta.npy`, `reports/calibration.md`.
- **Acceptance:** tests for open-world rules (absence never sets θ); calibrated `c` beats the raw map on held-out log-loss, or the report says it doesn't.

### S-01 Engine
- **Outputs:** `aki/model/engine.py`.
- **Acceptance:** the §3 tests.

### E-01 Simulated player
- **Outputs:** `aki/eval/sim.py` and the LLM-B labeling config.
- **Acceptance:** seeded determinism; asserts that `θ_sim` is not built from the model's LLM labels.

### E-02 Eval runner
- **Outputs:** `aki/eval/run.py`, `make eval`, `reports/eval.md`.
- **Acceptance:** B0, B2–B4, Full and the ablations with CIs on the test split, using the frozen tuned config.

### A-01 App + game logs
- **Outputs:** `aki/app/streamlit_app.py`, `make app`.
- **Acceptance:** a full game is playable including guess, rejection and reveal; a log file is written per game.

### A-02 Serving on GCP
- **Outputs:** `aki/app/{bundle,server}.py`, `aki/app/static/index.html`, `Dockerfile`, `make bundle serve upload deploy`.
- **Design:** the client holds the transcript; each request replays it strictly (every event must be the engine's
  own choice), so logged games are real. Bundles are immutable `gs://<bucket>/<version>/`, mounted read-only;
  a redeploy only changes `AKI_BUNDLE`. One Firestore doc per finished game, keyed by a client `game_id`.
- **Image:** serving closure only (`aki.app.server` -> config, schema, engine); the `train` dependency group
  (httpx, pyarrow) stays out (`uv sync --no-default-groups`). Runs as a non-root user.
- **Cohorts:** `aki-study` (E-03) stays pinned to v1; `aki` (open) gets retrained bundles. Each doc records both.

### A-03 Retrain
- **Outputs:** `make retrain`. Fit C_human from finished games with a known target, then
  `theta' = (k theta + sum r) / (k + n)`, with `r = P(x=1 | a, theta, C_human)`.
- **Gate:** promote only if held-out human log-likelihood improves (20% of open games, split by game) and sim
  success does not regress.

### E-03 Human study
- **Outputs:** `reports/human_study.md`.

## 9. Risks
| Risk | Mitigation |
|---|---|
| LLM throughput | Measured in L-02; levers in §1 |
| Calibration learned on people and places doesn't transfer to things | Report reliability per category; a human spot-check of 100 thing cells |
| Wikidata `no` comes mostly from numeric questions, which biases `c` | Include `wikidata_absent`; report agreement per kind |
| Simulator optimism | LLM-B for undecided cells; human games are the final check |
