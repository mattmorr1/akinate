# 00 — Architecture Overview & Execution Plan

**Project:** Akinator-style Bayesian guesser for famous people, places, and things
**Team:** Matthew Morris, Andrew Ignatescu
**Status:** v2, simplified (2026-11-01). v1 (Dawid–Skene, embedding model, Thompson, synthesis) is in git history.
**Doc set:**

| Doc | Scope |
|---|---|
| 00 (this) | Principles, notation, pipeline, contracts, milestones, ticket index |
| [01-prd-corpus](01-prd-corpus.md) | Entities, Wikidata facts, question bank |
| [02-core](02-core.md) | LLM labels, θ table, game engine, evaluation, app |

---

## 1. Design principles

1. **The statistics are the product.** The game is a Bayes filter over entities with a noisy answer channel, and questions are chosen by expected information gain. Every step stays probabilistic until the final guess.
2. **LLMs are annotators, not oracles.** LLM labels are calibrated against Wikidata before use. There is no LLM in the live game loop.
3. **Open world.** A missing Wikidata claim means *unknown*, never *false*. A *different* value for a single-valued
   property (continent) is a claim, and decides *no* (02 §2).
4. **Evaluation independence.** The simulated player never answers from the table the model believes (02 §5).
5. **Small and dense.** N ≈ 2,000 × M ≈ 500–1,000 fits in memory as one float32 array. Parquet on disk, NumPy in memory. No services.
6. **Build the core first.** Anything not needed for a playable, evaluated game goes on the stretch list (02 §7).

---

## 2. Notation

| Symbol | Meaning |
|---|---|
| `N`, `M` | Number of entities and of questions |
| `A = {0,1,2,3,4}` | Answers: 0 = yes, 1 = probably, 2 = don't know, 3 = probably not, 4 = no |
| `θ[e,q] ∈ [0,1]` | Probability a typical player considers q true of e |
| `C ∈ ℝ^{2×5}` | Fixed emission matrix, `C[z,a] = P(answer a \| truth z)`, rows sum to 1 |
| `P(a \| e,q)` | `θ[e,q]·C[1,a] + (1−θ[e,q])·C[0,a]` |
| `π_t(e)` | Belief after t answers, stored as log-weights. `π_0` is the popularity prior |

Code: `theta: float32[N, M]`, `C: float64[2, 5]`, `log_pi: float64[N]`.

---

## 3. Pipeline

```
OFFLINE                                                   ONLINE (per game)
01 corpus:  Wikidata ─► entities, facts, questions        log_pi ◄── π_0 (popularity)
02 labels:  Ollama ─► labels (LLM answers per cell)          │
            Wikidata facts ─► labels (where decidable)       ▼
02 theta:   calibrate LLM vs Wikidata ─► theta.npy        next question = argmax EIG
                                                             │  player answer a
                                                             ▼
                                                          Bayes update ─► guess when max π ≥ τ_guess
02 eval:    simulated player (second LLM) + human games from the app
```

| Package | Responsibility |
|---|---|
| `aki.data` | Wikidata client, facts, templates, corpus build (01) |
| `aki.labeling` | Ollama client and labeling runner (02 §1) |
| `aki.model` | Popularity prior, θ table, engine (02 §2–3) |
| `aki.eval` | Simulated player, metrics, baselines (02 §5) |
| `aki.app` | Streamlit game and game logs (02 §6) |

---

## 4. Repository layout

See the table in `CLAUDE.md`. `data/` is gitignored; `configs/` holds every knob and seed.

---

## 5. Data contracts (`data/processed/`)

Parquet schemas live in `src/aki/data/schema.py`. Changing one means updating this table and bumping `SCHEMA_VERSION`.

| Artifact | Columns / shape | Notes |
|---|---|---|
| `entities.parquet` | `entity_id` int32, `qid`, `label`, `description`, `category` (person/place/thing), `classes` list[str], `sitelinks` int32, `pageviews_365d` int64?, `log_prior` float64 | `entity_id` is the dense row index |
| `facts.parquet` | `entity_id`, `pid`, `value_qid`?, `value_num`?, `rank` | Long format. Dates are fractional years; P625 is split into `P625_lat`/`P625_lon` rows |
| `questions.parquet` | `question_id` int32, `question_key`, `text`, `kind`, `template_id`, `pid`?, `value_qid`?, `threshold`?, `applies_to` list[str], `source`, `created_at` | `question_key` is stable; `question_id` is the dense column index and is never persisted in logs |
| `labels_<src>.parquet` | `entity_id` int32, `question_key` str, `source` str (`wikidata` \| `wikidata_absent` \| `llm:<tag>`), `answer` int8 | One file per source: `labels_wikidata` (`make theta`), `labels_llm` (`make label`), `labels_llm_b` (simulator, `make label-b`), `labels_player` (`player:<tag>`, article-reading player, `make player`). Applicable cells only |
| `class_ancestors.parquet` | `qid` str, `ancestor_qid` str, `depth` int32 | P279 closure of P31/P106 values, pruned (01 §5). Full corpus only |
| `theta.npy`, `calibration_c.npy` | float32[N, M]; float64[5] (pooled `c`, report and ablation only) | Rows follow `entities.entity_id`, columns follow `questions.question_id` |
| `games/<uuid>.jsonl` | one line per turn: `question_key`, `answer`, `top5`; final line: `target_qid`, `player_type`, `success` | Written by the app and the simulator |

---

## 6. Ownership

Matt owns all workstreams (corpus, labels, engine, eval, app). Tickets are ordered by dependency in §9.

---

## 7. Milestones

| Week | Milestone | Exit criteria |
|---|---|---|
| 0 | Pilot | Pilot corpus (done). Pilot LLM labels; LLM-vs-Wikidata agreement and throughput measured |
| 1 | Corpus + labels | Full corpus (~1,500–2,000 entities, ~500 questions); full LLM labeling run |
| 2 | Playable core | `theta.npy`, engine, simulated player; first success numbers |
| 3 | Eval + app | Baselines with CIs; γ and τ_guess tuned; Streamlit app playable |
| 4 | Human study | ≥ 30 human games logged |
| 5 | Write-up | Final report; stretch items only if weeks 0–4 landed |

---

## 8. Configuration & reproducibility

- All randomness flows from `configs/*.yaml` seeds through `numpy.random.Generator`. No global `np.random`.
- Every processed Parquet records `schema_version`, `config_hash` and `git_sha` in its metadata (`schema.write`).
- LLM and Wikidata calls are cached by content hash, so a rerun makes no network or LLM calls.
- Entry points: `make pilot`, `make corpus`, `make label`, `make theta`, `make player`, `make eval`, `make mine`, `make bundle`, `make serve`, `make deploy`.

---

## 9. Tickets

One ticket = one branch = one PR. Each ticket's inputs, outputs and acceptance are in its doc.

| ID | Ticket | Doc | Status |
|---|---|---|---|
| D-01 | Wikidata client | 01 | done |
| D-02 | Entity selection (people, places, things) | 01 | done |
| D-04 | Facts extraction | 01 | done |
| D-05 | Class hierarchy closure | 01 | done |
| D-06 | Template engine + question bank | 01 | done |
| D-08 | Corpus build + data card | 01 | done |
| L-01 | Ollama client + labeling runner | 02 | done |
| L-02 | Pilot labeling + model choice | 02 | done (pilot: qwen3:8b, 0% parse failures) |
| L-03 | Wikidata labels + calibration → `theta.npy` | 02 | done |
| S-01 | Engine: update, EIG, guess policy | 02 | done |
| E-01 | Simulated player | 02 | done |
| E-02 | Eval runner: baselines, CIs, tuning | 02 | done |
| A-01 | Streamlit app + game logs | 02 | superseded by A-02 |
| A-02 | Stateless API + static UI on Cloud Run, Firestore logs, versioned bundles | 02 | done |
| A-03 | `make retrain`: C_human + pseudo-count theta from games, gated promote | 02 | |
| E-03 | Human study | 02 | |
| E-06 | Canonical pins (`configs/canonical.yaml`, `aki.eval.pins`) + X0 exact replay of v6 | 05 | done |
| E-07 | Runner safety: family leakage guard, replicate seeds, `full_from`, `--no-report` | 05 | done |
| E-08 | Stats: exact McNemar, TOST, paired/unpaired CI ratio | 05 | done |
| E-09 | LLM-as-asker on keyed answers (bank/free/agree), qwen3 asker vs granite player | 05 | done |
| E-10 | Paper studies + claim registry (`configs/studies/paper-*`, `configs/paper.yaml`) | 05 | done (preregistration) |
| E-11 | BU SCC SGE package (`jobs/scc/`) | 05 | built; A1–A8 unverified |
| E-12 | Paper reduce (`aki.eval.paper` → `paper/generated/`) | 05 | claims/macros/diff done; tables/plots in E-15 |
| E-13 | SCC pilot | 05 | |
| E-14 | SCC full run | 05 | |
| E-15 | Paper rewrite from `paper/generated/` | 05 | |
