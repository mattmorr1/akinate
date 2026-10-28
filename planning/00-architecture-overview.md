# 00 — Architecture Overview & Execution Plan

**Project:** Akinator-style Bayesian guesser for famous people, places, and things
**Team:** Matthew Morris, Andrew Ignatescu
**Status:** Draft v1 (2026-10-27)
**Doc set:**

| Doc | Scope | Priority now |
|---|---|---|
| 00 (this) | Architecture, contracts, notation, workstreams, milestones | — |
| [01-prd-corpus](01-prd-corpus.md) | Entities, Wikidata facts, question templates, McRae, AllenAI ingestion | **P0** |
| [02-prd-labeling](02-prd-labeling.md) | Local-LLM labeling, multi-source label aggregation (Dawid–Skene), prior table | **P0** |
| [03-prd-statistical-core](03-prd-statistical-core.md) | Belief, answer model, noise model, Bayes update, EIG, Thompson sampling, online learning | **P0** |
| [04-prd-question-synthesis](04-prd-question-synthesis.md) | Template-based on-demand questions, thresholds, fuzziness | P1 |
| [05-prd-calibration-eval](05-prd-calibration-eval.md) | Calibration, simulated player, metrics, baselines, ablations, human study | P1 (calibration part P0) |
| [06-prd-app](06-prd-app.md) | Streamlit demo, game logging | P2 |

---

## 1. Design principles

1. **The statistics are the product.** Every component exposes probabilities, not hard labels. No step thresholds a probability unless it is the final guess decision.
2. **LLMs are annotators, not oracles.** The LLM is one noisy labeler among several (Wikidata, McRae, AllenAI, humans). Its labels are aggregated and calibrated, never trusted raw. No LLM in the live game loop.
3. **Provenance on every cell.** Every prior value records which sources produced it and with what weight, so we can audit and ablate.
4. **Open-world data.** A missing Wikidata claim or an unlisted McRae feature means *unknown*, never *false*.
5. **Evaluation independence.** The simulated player must never answer from the same table the model believes (see 05 §3). Otherwise every metric is optimistic.
6. **Vectorized and small.** N ≈ 2,000 entities × M ≈ 500–1,000 questions fits in memory as dense float32 arrays. No databases, no services. Parquet on disk, NumPy in memory.

---

## 2. Shared notation (used in all docs)

| Symbol | Meaning |
|---|---|
| `E`, `N = |E|` | Candidate entities (target N ≈ 1,500–2,000) |
| `Q`, `M = |Q|` | Questions in the bank (static + synthesized) |
| `A = {0,1,2,3,4}` | Answer codes: 0 = yes, 1 = probably, 2 = don't know, 3 = probably not, 4 = no |
| `θ[e,q] ∈ [0,1]` | Latent: probability a typical player considers q true of e |
| `Beta(α[e,q], β[e,q])` | Posterior over θ[e,q] |
| `μ[e,q]`, `κ[e,q]` | Prior mean and prior strength (pseudo-counts): α = κμ, β = κ(1−μ) |
| `C ∈ ℝ^{2×5}` | Emission matrix: `C[z,a] = P(answer a | truth z)`, rows sum to 1, z ∈ {0 = false, 1 = true} |
| `P(a | e,q)` | `θ[e,q]·C[1,a] + (1−θ[e,q])·C[0,a]` |
| `π_t(e)` | Belief over entities after t answers; stored as log-weights |
| `π_0(e)` | Popularity prior |
| `τ_p` | Fuzziness of numeric property p (04) |

Code convention: arrays are `theta: float32[N, M]`, `C: float64[2, 5]`, `log_pi: float64[N]`. Entity index `i`, question index `j`, answer `a`.

---

## 3. System architecture

```
                   OFFLINE (batch, reproducible)                              ONLINE (per game)
┌──────────────────────────────────────────────────────────┐   ┌───────────────────────────────────────────┐
│ 01 Corpus                                                │   │ 03 Game engine                            │
│  Wikidata SPARQL ─► entities, facts                      │   │  log_pi ◄── π_0 (popularity)              │
│  McRae / AllenAI ─► gold labels (things)                 │   │   │                                       │
│  Templates ──────► question bank                         │   │   ▼                                       │
│        │                                                 │   │  select_question (Thompson + EIG) ◄─┐     │
│        ▼                                                 │   │   │      ▲                          │     │
│ 02 Labeling                                              │   │   │      └─ 04 synthesize candidates│     │
│  Ollama (local) ─► labels_llm (5-level, k samples)       │   │   ▼                                 │     │
│  Wikidata-derived ─► labels_gold                         │   │  player answer a ∈ A                │     │
│  Dawid–Skene EM ─► cells_prior (μ, κ, provenance)        │   │   │                                 │     │
│        │                                                 │   │   ▼                                 │     │
│        ▼                                                 │   │  bayes_update(log_pi, θ̄, C) ────────┘     │
│ 03 Answer model fit                                      │   │   │  (guess when max π > τ_guess)          │
│  embeddings (frozen) + low-rank bilinear ─► fill gaps    │   │   ▼                                       │
│  C (emission) from AllenAI + logs                        │   │  game log ─► online update (α, β, C, τ_p) │
│        │                                                 │   └───────────────────────────────────────────┘
│        ▼                                                 │                   ▲
│  model_state.npz (α, β, C, τ, π_0, embeddings, index)   ─┼───────────────────┘
└──────────────────────────────────────────────────────────┘
                   05 Evaluation: simulated players (independent truth table) + human games
```

### Module map

| Package | Responsibility | Primary doc |
|---|---|---|
| `aki.data` | Wikidata client, McRae/AllenAI loaders, templates, entity/question tables | 01 |
| `aki.labeling` | Ollama client, prompts, labeling runner, caching, Dawid–Skene, prior assembly | 02 |
| `aki.model` | Belief, answer model, emission matrix, EIG, Thompson, online updates, engine | 03 |
| `aki.synth` | On-demand question generation | 04 |
| `aki.sim`, `aki.eval` | Simulated players, metrics, baselines, ablations, reports | 05 |
| `aki.app` | Streamlit UI, game logging | 06 |

---

## 4. Repository layout

```
aki/
├── CLAUDE.md
├── pyproject.toml            # uv-managed; Python 3.11+
├── planning/                 # these PRDs
├── experiments/              # dated lab notebook
├── train/                    # model fitting runs
├── reports/                  # generated data cards and eval reports
├── configs/                  # YAML configs (entity selection, labeling, model hyperparams, eval)
├── src/aki/
│   ├── data/                 # wikidata.py, mcrae.py, allenai.py, templates.py, build_corpus.py
│   ├── labeling/             # ollama_client.py, prompts/, runner.py, cache.py, dawid_skene.py, build_prior.py
│   ├── model/                # belief.py, emission.py, answer_model.py, embed_model.py, eig.py,
│   │                         # thompson.py, engine.py, online.py, state.py
│   ├── synth/                # candidates.py, thresholds.py, hierarchy.py
│   ├── sim/                  # player.py
│   ├── eval/                 # metrics.py, baselines.py, run_eval.py, report.py
│   └── app/                  # streamlit_app.py, logging.py
├── data/                     # gitignored
│   ├── raw/                  # downloaded dumps, SPARQL responses (immutable)
│   ├── interim/              # caches (labeling cache sqlite), partial builds
│   └── processed/            # parquet contracts below + model_state.npz
├── notebooks/                # exploration only; nothing imported from here
└── tests/                    # pytest + hypothesis
```

---

## 5. Data contracts (Parquet, `data/processed/`)

These schemas are the interface between workstreams. Changing one requires updating this table and bumping `SCHEMA_VERSION` in `aki/data/schema.py`.

### `entities.parquet`
| col | type | notes |
|---|---|---|
| `entity_id` | int32 | dense index 0..N-1 (row order = array index) |
| `qid` | str | Wikidata QID, or `mcrae:<concept>` if unmapped |
| `label` | str | English label |
| `description` | str | Wikidata description (used for embeddings) |
| `category` | str | `person` \| `place` \| `thing` |
| `classes` | list[str] | P31 QIDs (+ P279 ancestors up to depth 3) |
| `sitelinks` | int32 | Wikidata sitelink count |
| `pageviews_365d` | int64, nullable | optional popularity signal |
| `log_prior` | float64 | log π_0(e), normalized (03 §2) |

### `facts.parquet` (Wikidata claims, long format)
| col | type | notes |
|---|---|---|
| `entity_id` | int32 | |
| `pid` | str | property id, e.g. `P106` |
| `value_qid` | str, nullable | for item-valued claims |
| `value_num` | float64, nullable | numbers (SI-normalized); dates as fractional year, astronomical numbering (0 = 1 BCE); P625 stored as `P625_lat` / `P625_lon` rows |
| `rank` | str | `preferred` \| `normal` (deprecated dropped) |

### `questions.parquet`
| col | type | notes |
|---|---|---|
| `question_id` | int32 | dense index 0..M-1, reassigned on `make refit`; **never persist it in logs** |
| `question_key` | str | stable unique key `template_id\|pid\|value_qid\|threshold` (or `mcrae:<feature>`, `manual:<slug>`); logs and online counts join on this |
| `text` | str | rendered natural-language question |
| `kind` | str | `categorical` \| `numeric` \| `boolean` \| `feature` |
| `template_id` | str | e.g. `occupation_is` |
| `pid` | str, nullable | Wikidata property, if any |
| `value_qid` | str, nullable | categorical value |
| `threshold` | float64, nullable | numeric threshold |
| `applies_to` | list[str] | categories the question is meaningful for |
| `source` | str | `wikidata_template` \| `mcrae` \| `allenai` \| `manual` \| `synth` |
| `created_at` | timestamp | synth questions get runtime timestamps |

### `labels_llm.parquet`
| col | type | notes |
|---|---|---|
| `entity_id`, `question_id` | int32 | |
| `model` | str | Ollama model tag |
| `prompt_version` | str | e.g. `v3` |
| `sample_idx` | int8 | 0..k-1 |
| `answer` | int8 | code in A |
| `chunk_order_seed` | int32 | question-shuffle seed (position-bias audit) |

### `labels_gold.parquet`
| col | type | notes |
|---|---|---|
| `entity_id`, `question_id` | int32 | |
| `source` | str | `wikidata` \| `wikidata_absent` \| `mcrae` \| `allenai` \| `human` |
| `answer` | int8 | code in A (binary sources use 0 or 4) |
| `weight` | float32 | e.g. McRae production frequency |

### `cells_prior.parquet`
| col | type | notes |
|---|---|---|
| `entity_id`, `question_id` | int32 | dense: every (e,q) pair present |
| `mu` | float32 | prior mean of θ |
| `kappa` | float32 | prior strength (pseudo-counts) |
| `provenance` | str | JSON: `{"ds":κ_ds,"base_rate":κ_base,"embed":κ_embed,"sources":[…]}` (02 §5) |

### `games/` (one Parquet file per game, written by the app) → compacted into `games.parquet` (one row per turn) and `games_meta.parquet` (one row per game; fields in 06 §4)
| col | type | notes |
|---|---|---|
| `game_id` | str (uuid) | |
| `turn` | int8 | |
| `question_key` | str | stable key (see `questions`) |
| `answer` | int8 | |
| `top5` | list[struct{entity_id, p}] | posterior snapshot after update |
| `target_entity_id` | int32, nullable | revealed at end of game |
| `player_type` | str | `sim` \| `human` |
| `model_version` | str | hash of `model_state.npz` |
| `config_hash` | str | |

### `model_state.npz`
`alpha[N,M]`, `beta[N,M]`, `C[2,5]`, `tau[P]` (+ `tau_pids`), `log_prior[N]`, `entity_emb[N,d]`, `question_emb[M,d]`, `bilinear_U[d,r]`, `bilinear_V[d,r]`, `bias_h[d]`, `bias_k[d]`, `b0`, `embed_temperature` (03 §5), `meta` (JSON: versions, config hash).

---

## 6. Workstreams & ownership (suggested)

| Workstream | Docs | Suggested owner | Head-start tickets (this week) |
|---|---|---|---|
| **A. Data & labeling** | 01, 02 | Andrew | D-01, D-03, pilot subset (01 §8) → L-01 → **L-02 pilot** → L-03 |
| **B. Statistical core** | 03, 04 | Matt | **S-01 fixtures** → S-02…S-06; **L-05 Dawid–Skene** on synthetic data |
| **C. Calibration & eval** | 05 | Shared (Matt leads stats, Andrew leads sim/human study) | **E-03** on pilot labels, E-02 |
| **D. App** | 06 | Andrew | after week 4 |

**Critical path this week:** S-01 and L-05 need no real data, so start them immediately. L-02 (pilot labeling) gates the full labeling run, so start it as soon as the pilot subset exists. E-03 on the pilot output is the first real result: it tells us whether DS calibration of LLM labels works before we spend a full labeling run on it.

Workstreams A and B are decoupled by the contracts in §5: B builds against **synthetic fixture tables** (S-01) until A delivers real ones.

---

## 7. Milestones

| Week | Milestone | Exit criteria |
|---|---|---|
| **0 (now)** | Pilot | 100 entities × 60 questions labeled; LLM-vs-Wikidata agreement measured; throughput measured; engine runs end to end on fixtures |
| 1 | Corpus v1 | `entities`, `facts`, `questions` for ~1,500 entities, ~500 static questions; McRae + AllenAI ingested |
| 2 | Labels v1 + prior v1 | full LLM labeling pass; Dawid–Skene fitted; `cells_prior` built; emission matrix C v1 |
| 3 | Core loop v1 | greedy-EIG engine vs simulated player; success-rate baseline numbers |
| 4 | Model v2 | embedding answer model, Thompson sampling, question synthesis, fuzziness |
| 5 | Eval v1 | baselines + ablations with CIs; demo app playable |
| 6 | Human study + write-up | ≥ N human games (05 §6), final report |

---

## 8. Configuration & reproducibility

- All randomness flows from `configs/*.yaml` seeds through `numpy.random.Generator`. No global `np.random`.
- Every processed artifact records the config hash and git SHA in its Parquet metadata.
- Labeling is idempotent and resumable through the cache (02 §2.6). Re-running never re-calls the LLM for a cached key.
- `make pilot`, `make corpus`, `make label`, `make prior`, `make fit`, `make eval` are the canonical entry points.

---

## 9. Ticket conventions (for Claude Code)

Ticket IDs: `D-` data, `L-` labeling, `S-` statistics, `Q-` synthesis, `E-` evaluation, `A-` app.
Each ticket in the PRDs lists **inputs**, **outputs**, and **acceptance criteria**. To delegate to Claude Code, paste the ticket block plus "Follow CLAUDE.md and docs/00 §5 contracts." One ticket = one branch = one PR.
