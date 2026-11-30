# Phase 1–2: independent `gemma2:9b` labeler, 3-family raw-map ensemble, thing Wikidata facts, bundle v6
**Date:** 2026-11-29 · **Tickets:** L-01, L-03, E-02, A-02
**Runs:**
- `train/runs/2026-11-28-eval-full-phase12/` (`llama3.1:8b` player; un-leaked `[llm, claude]` + 53 pruned + `manual_wikidata`)
- `train/runs/2026-11-29-eval-full-llm-c/` (`granite3.3:8b` player; `[llm, llm_c, claude]` raw map)
- `train/runs/2026-11-29-eval-full-ens3/` (`granite3.3:8b` player; `[llm, llm_b, llm_c, claude]` Dawid–Skene vs raw map)
- `train/runs/2026-11-29-eval-full-v5-cand/` (`granite3.3:8b` player; `[llm, llm_b, llm_c, claude]` raw map -> `data/bundles/v6`)

## Question
1. Does removing `llama3.1:8b` Dawid–Skene leakage, adding positive-only Wikidata facts for `thing`, and pruning 10 remaining duplicate/high-error questions improve un-leaked accuracy?
2. How much does adding a third independent LLM family (`llm_c: gemma2:9b`, 100% VRAM at `num_ctx: 2048` on `matt-pc`) improve accuracy against an independent `player:granite3.3:8b` simulator?
3. With 4 genuinely simulator-independent annotators (`qwen3:8b`, `llama3.1:8b`, `gemma2:9b`, `claude`), does Dawid–Skene beat simple `raw_map` averaging?

## Setup
- **Serving & integrity fixes:** `bundle_version` validation (`409` on mismatch), client `inFlight` lock with commit-after-200-OK, `target_text` logging + unambiguous case-insensitive label-to-QID resolution (`src/aki/app/server.py`, `index.html`); `AKI_OLLAMA_HOST` and per-profile `workers`/`options` overrides (`ollama.py`, `runner.py`).
- **Question bank & thing facts:** Added 17 positive-only `manual_wikidata` (`P279`/`P31`/`P186`) rules for `thing` in `configs/model.yaml` + `theta.py`; excluded 10 remaining exact-duplicate/high-error questions (`has_feathers`, `has_fur`, `photographer`, `historian`, `journalist`, `businessperson`, `entrepreneur`, `visual artist`, `scientist`, `founded_before 1960`), bringing `exclude_questions` to 53.
- **New labeler (`llm_c`):** `gemma2:9b` (`num_ctx: 2048`, `workers: 1`) ran detached on `matt-pc`: `5455 calls, 190440/190440 cells, 0.00% parse failures` -> `labels_llm_c.parquet`.
- **Collision-targeted mining:** `make mine` updated to rank tightest L1 collision clusters over active questions; produced 227 candidates (`data/interim/mine/candidates.yaml`).

## Result

Evaluated on 1,000 paired games per condition against **`player:granite3.3:8b`** (strictly disjoint from all `theta` sources; `shares_sim_model: False` across all arms):

| System (all `t_max = 30`, 53 pruned, `manual_wikidata`) | pop 0.0 | pop 0.1 | pop 0.2 | uni 0.0 | uni 0.1 | uni 0.2 |
|---|---:|---:|---:|---:|---:|---:|
| `v4 bundle` (old `qwen3` + leaked DS, 43 pruned) | 0.724 | 0.644 | 0.558 | 0.712 | 0.638 | 0.555 |
| `llm-c`: `[qwen3, gemma2, claude]` raw map | 0.750 | 0.705 | 0.626 | 0.760 | 0.692 | 0.625 |
| `ens3`: `[qwen3, llama3.1, gemma2, claude]` **Dawid–Skene** | 0.748 | 0.687 | 0.606 | 0.738 | 0.670 | 0.588 |
| `v5-cand` (`v6`): `[qwen3, llama3.1, gemma2, claude]` **raw map** | **0.790** | **0.727** | **0.659** | **0.779** | **0.727** | **0.651** |

- **3-family raw-map ensemble (`v6`) beats `v4 bundle` by +6.6 to +10.1 points in every condition:**
  - `pop rho=0.0`: +6.6 pts (`0.790` vs `0.724`)
  - `pop rho=0.1`: +8.3 pts (`0.727` vs `0.644`)
  - `pop rho=0.2`: +10.1 pts (`0.659` vs `0.558`)
  - `uni rho=0.0 / 0.1 / 0.2`: +6.7 / +8.9 / +9.6 pts
- **Dawid–Skene loses to `raw_map` by -4.0 to -6.3 points** even with 4 simulator-independent annotators (`ens3` run). Two-coin Dawid–Skene binarizes hedged answers and over-sharpens posteriors when models agree, whereas `raw_map` averaging preserves calibrated uncertainty on disagreements.
- **EIG beats half-split (`B4`) cleanly** at `pop rho=0.1`: `0.727` vs `0.699` (+2.8 pts, `p_holm = 0.020`) with `2.7` fewer questions per game.
- **Label quality (`v6`):** `0.919` agreement with `granite3.3:8b` player (`-0.819` loglik); vs Wikidata test cells `logloss = 0.475`, `brier = 0.158`, `AUC = 0.864`.

## Decision
- Keep `theta.reliability.enabled: false` and `theta.sources: [llm, llm_b, llm_c, claude]`.
- Cut immutable serving bundle **`data/bundles/v6`** from `train/runs/2026-11-29-eval-full-v5-cand` (tuned `gamma = 0.7`, `tau_guess = 0.8`).
- Next: upload/deploy `v6` for E-03 human games, and review `data/interim/mine/candidates.yaml` (227 collision-targeted questions) for the next bank refresh.
