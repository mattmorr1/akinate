# Pilot labeling, calibration and simulated eval
**Date:** 2026-11-01 · **Tickets:** L-01..L-03, S-01, E-01, E-02 · **Data:** config_hash `0a4f1abb3e6628ab` / `db0bcae-dirty`

## Question
Does the minimal core (02) work end to end on the pilot: can an 8B local model label cleanly, does calibration
against Wikidata help, and does EIG beat random questions?

## Setup
Pilot corpus (100 entities x 57 questions). Ollama on matt-pc (tunnel to `localhost:11435`), `configs/labeling.yaml`.
LLM = qwen3:8b; simulator LLM-B = llama3.1:8b. `make theta`, `make eval` with `configs/model.yaml` and `configs/eval.yaml`
(1000 paired games per condition). Run dir: `train/runs/2026-11-01-eval-pilot/`.

## Result
- **Labeling:** 100 calls per model, 1960/1960 cells, 0% parse failures, about 3.4 min per model.
- **Calibration:** c = [0.823, 0.375, 0.5, 0.192, 0.04]. Held-out log-loss: calibrated 0.223, raw map 0.228,
  base rate 0.638. LLM agrees with Wikidata on about 90% of overlap cells.
- **Eval** (test split, success = correct guess within the game; Wilson CIs):

  | targets | rho | B0 random | B1 raw map | Full | Full, gamma=0 |
  |---|---|---|---|---|---|
  | popularity | 0 | 0.398 | 0.594 | **0.610** [0.579, 0.640] | 0.584 |
  | popularity | 0.1 | 0.298 | 0.503 | **0.536** [0.505, 0.567] | 0.516 |
  | uniform | 0 | 0.360 | 0.562 | 0.568 [0.537, 0.598] | 0.585 |
  | uniform | 0.1 | 0.314 | 0.494 | 0.500 [0.469, 0.531] | 0.508 |

  EIG beats random by about 20 points (McNemar p < 1e-3). Calibration vs raw map and the prior are not
  significant at n=1000 (p 0.07–0.79). Tuned gamma 0.7, tau_guess 0.8.
- **Ceiling diagnosis:** an oracle simulator (answers straight from theta) reaches only 77%, and qwen/llama
  agree 92%. About 30% of pilot entities are indistinguishable under the 57-question bank (dog/cat/horse/elephant
  share every answer; so do France/Italy/Japan). The limit is the bank, not the engine.

## Decision
- Grow the bank: 90+ manual questions for things/places/people (`configs/manual_questions.yaml`, now 123) and new
  templates (sport, genre, instrument, award, position, country, membership, height/elevation/area/founding).
- Full corpus (`make corpus`): 1585 entities (700 people, 500 places, 385 things) x 335 questions. Fixes found on
  the way: Wikidata's `mul` labels (34 people had no `en` label), closure kept only for ancestors held directly
  by >= 5 entities (dropped "profession", "agent-driven role", "geolocatable entity"), things resolved via their
  English Wikipedia article before search (110 -> 64 renamed picks, all checked; 9 pins for the rest).

## Full corpus (2026-11-02)
- **Labeling:** both models, 5455 calls each, 190,440/190,440 cells, 0% parse failures (about 5 h + 4 h on matt-pc).
  Binary agreement between qwen3:8b and llama3.1:8b: 0.906.
- **Calibration:** c = [0.601, 0.248, 0.05, 0.146, 0.046]; held-out log-loss 0.308 vs raw map 0.432 vs base 0.448.
- **Eval** (`train/runs/2026-11-02-eval-full-nocat/`, `reports/eval.md`): tuned gamma 0.35, tau 0.7. Full at rho 0 is
  0.33 (uniform targets); at rho 0.1 it is 0.23-0.26; B0 random is about 0.03. Things: about 0.08-0.13.
- **Ceiling** (400 popularity games, scratch diagnostics, CIs about +-4.5 pts):

  | condition | success |
  |---|---|
  | oracle (sim answers from theta, hard C) | 1.000; only 44 entities share a binarized row |
  | oracle (sim answers from theta, model C) | 0.743 (things 0.227) |
  | realistic sim (llm_b, C_sim), rho 0 | 0.347 (things 0.133) |

  The bank is separable. The loss is soft theta plus 10% labeler/player disagreement, over a 20-question budget.
- **Variants at rho 0.1** (current calibration = 0.265, things 0.08):
  - calibrate without `wikidata_absent`: 0.207. Hard Wikidata cells are mostly 'yes', so c[no] = 0.41 is biased.
  - absent counts as 'no' only for single-valued templates: 0.233.
  - raw map on manual questions: 0.26 overall, things 0.08 -> 0.17. The template-fitted c does not transfer.
  - t_max 30: 0.335 (+7.5 pts); softer C: no gain.

## Decision (open)
Success is about 1 in 4 at N=1585 with 20 questions. Pending a choice between a bigger question budget,
more discriminative thing questions, and a per-source theta rule.

## Category turn (2026-11-02)
- **Change:** the player names person/place/thing before the first question (`engine.observe_category`). It is soft
  evidence, not a filter (p_cat 0.95; sim answers correctly 90%, plus rho noise), and it does not count toward t_max.
- **Eval** (`train/runs/2026-11-02-eval-full/`; previous run renamed to `-nocat`): tuned gamma 1.0, tau 0.8.

  | targets | rho | Full, no category | Full, with category |
  |---|---|---|---|
  | popularity | 0 | 0.359 | **0.397** [0.367, 0.428] |
  | popularity | 0.1 | 0.261 | **0.301** [0.273, 0.330] |
  | uniform | 0 | 0.332 | **0.369** [0.340, 0.399] |
  | uniform | 0.1 | 0.230 | **0.291** [0.264, 0.320] |

  +3.7 to +6.1 points in every condition, including rho 0.2. The runs are not paired (the category draw shifts the
  rng stream and the tuned values differ), so no McNemar test; only uniform at rho 0.1 has disjoint CIs.
- **Decision:** keep it. This run is the source run for serving bundle v1.

## Theta rule (2026-11-02)
- **Change:** `theta.rule` in configs/model.yaml. `per_source` sends the 123 manual questions (no Wikidata) through
  the raw map; `per_kind` also fits c per template kind. Same holdout split for every rule; pooled = v1 byte-for-byte.
- **Calibration** (held-out log-loss on template cells): pooled and per_source 0.308, per_kind 0.286, raw map 0.432.
- **Eval**, Full system (`train/runs/2026-11-02-eval-full{,-per_source,-per_kind}/`):

  | targets | rho | pooled | per_source | per_kind |
  |---|---|---|---|---|
  | popularity | 0 | **0.397** | 0.371 | 0.391 |
  | popularity | 0.1 | 0.301 | 0.303 | 0.301 |
  | popularity | 0.2 | **0.233** | 0.228 | 0.210 |
  | uniform | 0 | **0.369** | 0.349 | 0.363 |
  | uniform | 0.1 | 0.291 | 0.270 | **0.312** |
  | uniform | 0.2 | **0.211** | 0.191 | 0.203 |

  Every gap is inside the CIs (about ±0.03). per_source is lower in 5 of 6 even though the simulator itself uses the
  raw map, so pooled c on manual questions is a useful shrinkage against an overconfident LLM. The pre-category
  "things 0.08 -> 0.17" result does not survive the category turn. per_kind tuned gamma 0 (others 1.0), a confound.
- **Decision:** keep pooled; no v2 bundle. Better per-kind log-loss does not buy search success. The remaining
  levers are question coverage for things and human games (A-03).

## Baselines (2026-11-03)
- **Setup:** `train/runs/2026-11-03-eval-full-baselines/`, same seeds and paired games as v1 (Full is unchanged).
  B2 = no questions, 3 guesses from the prior after the category turn. B3 = hard elimination (yes-ish drops
  theta < 0.5, no-ish drops theta > 0.5, unlabeled survives) with EIG questions. B4 = Bayes update, but the
  question is the one closest to a 50/50 split.

  | system | pop 0 | pop 0.1 | pop 0.2 | uni 0 | uni 0.1 | uni 0.2 |
  |---|---|---|---|---|---|---|
  | B2 prior only | 0.004 | 0.004 | 0.004 | 0.002 | 0.002 | 0.002 |
  | B0 random question | 0.041 | 0.044 | 0.032 | 0.038 | 0.034 | 0.023 |
  | B3 hard elimination | 0.221 | 0.166 | 0.127 | 0.223 | 0.159 | 0.133 |
  | B4 half-split | 0.301 | 0.226 | 0.173 | 0.272 | 0.213 | 0.134 |
  | B1 raw LLM map | 0.347 | 0.273 | 0.209 | 0.326 | 0.251 | 0.186 |
  | **Full** | **0.397** | **0.301** | **0.233** | **0.369** | **0.291** | **0.211** |

  Every baseline except B1 differs from Full with McNemar p < 1e-3; B1 has p < 0.05 at rho 0 only.
- **Reading:** the questions carry almost everything (prior alone: 0.4%). The soft Bayesian update is worth
  +13 to +18 points over hard elimination, even at rho 0, because the simulated player hedges and the labels disagree.
  EIG beats a 50/50 split by +7 to +10 points: soft answers make "balanced" the wrong criterion.
- **Decision:** keep all three in `make eval`. Still pending: the LLM player sim and the LLM guesser baselines.

## LLM player sim (2026-11-03)
- **Setup:** `train/runs/2026-11-03-eval-full-player/`, `sim: player`. llama3.1:8b on matt-pc reads the first 8000
  chars of the target's enwiki article and answers each question (temperature 0, cached per cell); rho slip on top,
  no C_sim. 200 games per condition (1000 was ~60k games at ~1.6 answers/s), so CIs are about +-0.07.
  Retuned gamma 0.7, tau 0.8 (tuning success 0.29).

  | system | pop 0 | pop 0.1 | pop 0.2 | uni 0 | uni 0.1 | uni 0.2 |
  |---|---|---|---|---|---|---|
  | B2 prior only | 0.005 | 0.005 | 0.005 | 0 | 0 | 0 |
  | B3 hard elimination | 0.175 | 0.175 | 0.090 | 0.150 | 0.140 | 0.115 |
  | B4 half-split | 0.265 | 0.270 | 0.205 | 0.275 | 0.205 | 0.155 |
  | Full | 0.305 | 0.230 | 0.195 | 0.285 | 0.240 | 0.215 |
  | **B1 raw LLM map** | **0.370** | **0.300** | **0.265** | **0.355** | **0.280** | **0.255** |

  B1 beats Full in all 6 conditions, McNemar p < 0.05 in 4 (all pop, uni 0). Under llm_b Full won every one.
- **Reading:** llm_b was built from the same Wikidata + LLM sources the calibration fits, so it rewarded calibration
  by construction. An article-reading player answers like the raw LLM map, and calibrating toward Wikidata moves
  theta away from it. Caveat: player and labeler are both LLMs, so shared LLM bias inflates B1; only human games
  (A-03) settle it.
- **Decision:** treat `sim: player` as the headline eval. Next: a v2 theta that keeps more raw-LLM signal (calibrate
  template questions only, or blend raw and calibrated), measured with the player sim.

## LLM guesser baselines (2026-11-03)
- **Setup:** `train/runs/2026-11-03-guesser-{free,bank}/`. qwen3:8b (matt-pc CPU) plays guesser against the same
  player sim, same rules (20 questions, 3 guesses, +5 per miss), on the first 100 test targets of each set, rho 0,
  paired with Full on the same games. bank = picks from the unasked bank questions of the named category; free =
  writes its own questions.

  | targets | free | bank | Full (same 100) |
  |---|---|---|---|
  | popularity | 0.05 | 0.04 | 0.36 |
  | uniform | 0.05 | 0.01 | 0.30 |

  McNemar p < 1e-5 everywhere. Free mode asks ~13 questions, bank ~22; both spend all 3 guesses in 97%+ of games.
- **Reading:** the 8B guesser asks one-attribute questions ("Is it a book? A movie? A theory?") instead of splitting
  the space, then guesses the most famous member of a coarse class (Einstein, Gauss, Turing for Bill Gates). The
  bank does not help: it picks bank questions without tracking which candidates remain. Transcripts also show player
  noise ("Bill Gates a scientist? Yes", "a car has a screen? Yes") that every system pays for equally.
- **Decision:** the Bayesian engine is far ahead of an unaided 8B LLM; keep as a reported baseline. The LLM's value is
  in labels (B1 above) and possibly as a reranker over the posterior top-k, not as the searcher.

## v2 candidates: theta blend x question masks (2026-11-03)
- **Setup:** `train/runs/2026-11-03-eval-full-v2cand/`, player sim, 200 games/condition, same seeds as the player run
  (Full and B1 reproduce it exactly). theta_a = a * raw-map theta + (1 - a) * calibrated (a = 0 Full, 1 B1). Masks:
  after the category turn, block questions that do not apply to it; after asking j, block j's siblings (|corr| > 0.9
  over a shared category: 13 person, 37 place, 3 thing pairs). Masks change question choice only, never the belief.

  | system | pop 0 | pop 0.1 | pop 0.2 | uni 0 | uni 0.1 | uni 0.2 | mean |
  |---|---|---|---|---|---|---|---|
  | Full | 0.305 | 0.230 | 0.195 | 0.285 | 0.240 | 0.215 | 0.245 |
  | Full + masks | 0.300 | 0.245 | 0.210 | 0.280 | 0.230 | 0.220 | 0.248 |
  | a = 0.5 | 0.330 | 0.270 | 0.220 | 0.300 | 0.285 | 0.225 | 0.272 |
  | a = 0.5 + masks | 0.340 | 0.275 | 0.240 | 0.290 | 0.285 | 0.230 | 0.277 |
  | B1 (a = 1) | 0.370 | 0.300 | 0.265 | 0.355 | 0.280 | 0.255 | 0.304 |
  | **B1 + masks** | **0.375** | **0.310** | **0.270** | **0.350** | **0.295** | **0.275** | **0.312** |

- **Reading:** success is monotone in a (0.245, 0.272, 0.304), so this is not a lucky B1. Mechanism: the pooled c
  maps LLM "yes" to 0.60 and "unknown" to 0.05 because it is fit to agree with Wikidata, whose positive claims are
  incomplete; that flattens theta (better Wikidata log-loss, 0.308 vs 0.432) and throws away signal a player uses.
  Wikidata cells (0.97 / 0.03) are the same in every variant, so a = 1 still uses Wikidata facts. Masks add +0.3 to
  +0.8 points on average: never worse, inside noise. Wasted turns were not what lost games.
- **Decision:** v2 candidate = raw-map theta + masks. Ship only after a 1000-game confirmation and a look at human
  games (A-03), because the player and the labeler are both LLMs.
