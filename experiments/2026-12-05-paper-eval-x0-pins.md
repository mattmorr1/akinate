# Paper eval X0: v6 pinned, exact replay, engine cost
**Date:** 2026-12-05 · **Tickets:** E-06 to E-12 ([planning/05](https://github.com/mattmorr1/akinate/blob/archive/planning/planning/05-eval-plan.md))
**Runs:** replay of `train/runs/2026-11-29-eval-full-v5-cand/` (scratch, not kept); smoke `paper-canonical` n=20 r=1

## Question
1. Does the eval code after the E-07/E-08/E-09 changes (family leakage guard, replicate seeds, `full_from`, references
   with `knobs: full`, oracle flips, guesser rewrite) still reproduce the v6 headline run exactly?
2. What does one engine game cost? The 05 plan assumed about 40 ms when it sized the SCC jobs.

## Setup
- `configs/canonical.yaml` frozen with `python -m aki.eval.pins freeze`: corpus parquet sha256s,
  `theta_sha256 0a886e…` (array-bytes hash, equal to the v6 manifest's; the file bytes differ, so files are not hashed
  for theta), v4/v6 bundle files, the `model_digest` of each label parquet, and the Ollama pins `qwen3:8b = labels_llm`
  and `granite3.3:8b = labels_player_granite`.
- X0: `make eval` with the base configs (no study) on a dirty tree (`AKI_ALLOW_DIRTY=1`), with run dirs in scratch.
- Smoke: `paper-canonical` study at `n_games: 20`, `--rep 1`; all 22 systems built and `pins.json` was written. Then
  `aki.eval.paper` ran on it with the canonical rows of `configs/paper.yaml`: 34 claims plus `macros.tex` and `diff.md`.

## Result
- X0 `metrics.json` against v5-cand: `test` 2,424 fields, `primary` 30, `tuning` 126; **0 mismatches**.
- Wall clock 170 s for about 115k games including tuning: **about 1.5 ms per game**, which is 25x under the plan's
  estimate. A `paper-canonical` replicate (about 139k games) takes minutes on one core. The CPU arrays are cheap, and
  the GPU asker arms (J8/J9) dominate SCC cost.

## Decision
- v6 is the pinned canonical baseline. Pinned runs refuse a dirty tree and any hash drift, and the reduce refuses runs
  whose `pins.json` differ or whose Full is not `data/bundles/v6`.
- CPU arms run 5 replicates everywhere (`jobs/scc/studies.txt`). E-13 sets the asker replicate count from measured s/call.
- Next: tag `paper-eval-v1`, `make scc-stage`, then the E-13 pilot on SCC.
