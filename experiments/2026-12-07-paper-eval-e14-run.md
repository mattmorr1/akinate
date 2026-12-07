# Paper eval E-14: full SCC run and option B arms
**Date:** 2026-12-06 to 2026-12-07 · **Tickets:** E-12, E-14 ([planning/05](https://github.com/mattmorr1/akinate/blob/archive/planning/planning/05-eval-plan.md))
**Runs:** SCC `runs/2026-12-06-*` (one AKI_RUN_DATE for every arm, so the reduce pairs them)
- First submit: code 778776f, logs `logs/2026-12-06-778776f`, jobs 9121145 (cpu), 9121146 (gpu), 9121147 (gpu2),
  9121148 (reduce).
- Resubmit with MISSING=1: code 89a470f (paper-eval-v4), jobs 9136881 to 9136885.
- Option B arms with SUPPL=1: code 89a470f, jobs 9136887 to 9136889. A duplicate of both (9136896 to 9136903) was
  cancelled before any array task started, so no two tasks wrote the same run directory.

## Question
Do all of the [planning/05](https://github.com/mattmorr1/akinate/blob/archive/planning/planning/05-eval-plan.md) §6 arms, and the §6.2 soundness arms (tuning-set, tempering, simulator ladder, live
player), finish at the pinned v6 prototype, so that every number in the paper comes from one pinned reduce?

## Setup
- **First submit:** `jobs/scc/studies.txt` (71 CPU tasks) and `askers.txt` (6 single-GPU tasks, 8 two-GPU free tasks).
- **Resubmit:** only the tasks whose run has no `metrics.json` (`jobs/scc/missing.sh`), at the same AKI_RUN_DATE.
  The reduce requires identical pins across runs but allows different code shas. Runs from 778776f and 89a470f
  therefore pool.
- **Supplementary arms:** `suppl-studies.txt` (20 CPU tasks) and `suppl-askers.txt` (5 live tasks), into the same
  runs directory.

## Result (first submit)
46 of 85 runs wrote `metrics.json`. Four causes:
- **CPU, exit 132 (SIGILL), 39 of 71 tasks.** Every failure ran on an Ivy Bridge node (cb, cc, mb to mh, ne, pe, pi,
  sc; `hf:avx2=0`). Every success ran on Haswell or Broadwell (tb, tc, wb; `avx2=1`). polars 2.1 is built for
  x86-64-v3.
  - Fix: every job script requests `-l avx2`.
  - `cpuok` requeues (exit 99) any node that still cannot import polars.
- **GPU, exit 6, 4 tasks (bank r1, r4, r5; free qwen3:8b r1).** Three nodes in a row offered a GPU that another
  context already held (Exclusive_Process), and the third requeue gave up.
  - Fix: the cap is now 5 tries.
- **free qwen3:32b r3, exit 1.** At temperature 0 the asker looped in its JSON reply for more than 9,000 tokens. It
  hit Ollama's 5-minute timeout three times in a row, and httpx raised ReadTimeout.
  - Fix: guesser `num_predict: 512`. A capped reply fails to parse and counts as a failed move, which is how
    malformed output was already handled.
  - The cap is not binding on the completed runs. Their longest logged question or guess is 311 characters (32b) or
    184 characters (8b), well under 200 tokens.
- **agree, exit 137 after 549 s.** Memory does not explain it: maxvmem was 68 GB, and successful bank tasks show
  71 GB. The likely cause is the process reaper on CPU threads, because GPU tasks did not bound their BLAS threads.
  - First fix: bound the BLAS threads to NSLOTS. That was not the cause.
  - The reaper then killed agree again (9136883.4 on scc-705, 01:25): `llama-server` ran at 831% on 4 slots, 7.7
    processors in all. Ollama's runner spawns about 8 CPU threads whatever the PE, and agree keeps it busiest.
  - Fix (paper-eval-v7): `pin` binds the whole GPU task (ollama, llama-server, python) to NSLOTS of its allowed CPUs
    with taskset. Setting num_thread would change the player's cache key and options, so the bind is outside Ollama.
- **The reduce** failed, as expected, on the missing oracle-t30 runs.

## Result (resubmit and option B, first try at 89a470f)
- The single-GPU and two-GPU tasks started normally; bank r1 and r4 got through the drift check.
- 22 CPU tasks failed in seconds:
  - **20 option B tasks and 2 resubmitted tasks.** `bundle_drift` compared the recomputed log prior with
    `np.array_equal`. On newer nodes (tg1, tg2, tg4, wn2) libm rounds differently. Measured on scc-tg2: 19 of 1,585
    entries differ, by at most 8.9e-16, and the ranking is the same.
    - Fix (26d8ce7): compare with `atol=1e-12`. Any real change to gamma or epsilon moves the log prior by orders of
      magnitude more.
  - **2 tasks exited with code 2.** Concurrent `uv run` calls raced renaming an interpreter entry in the shared NFS
    uv cache.
    - Fix (e0ca23d, paper-eval-v6): tasks run the `.venv/bin/python` that submit.sh syncs.
- **Resubmit at e0ca23d,** CPU only (`ONLY=cpu`, so tasks still running on GPUs are not duplicated):
  - main: jobs 9137109 to 9137111 (4 tasks)
  - option B: jobs 9137112 to 9137113 (20 tasks)

## Result (2026-12-07 10:00, everything except live r2 to r5)
- **Done:** agree (9137466, pinned), free qwen3:32b r3 (`num_predict` cap), and free qwen3:8b r1.
- **Live r2, r4, r5:** reaped again. They were submitted at 89a470f, and qsub spools the task script at submit, so
  the `pin` call added to ollama_task.sh never reached them.
  - Fix (2a1af50, paper-eval-v8): `pin` runs from ollama_up.sh, which tasks read at run time.
  - Live r2 to r5 were resubmitted: jobs 9140596 and 9140597.
- **Live r3:** exhausted its 5 tries at a free GPU (exit 6).
- **Trial reduce** without the live grids: 153 claims under one pins hash (7ad583ec…), code 778776f, 89a470f,
  e0ca23d and 1f152c6. Popularity targets, ρ 0.1, b − a with 95% target-clustered CI, Holm p 0.0005 for P1 to P5:

| claim | draft | now |
|---|---|---|
| P1 Full vs v4 bundle | 0.083 | 0.094 [0.073, 0.115] |
| P2 Full vs B4 half split | 0.028 | 0.040 [0.028, 0.051] |
| P3 Full vs DS (4 sources) | 0.040 | 0.072 [0.054, 0.089] |
| P4 Full vs B3 elimination | 0.193 | 0.198 [0.179, 0.217] |
| P5 qwen-only θ vs LLM asker (bank) | 0.31 (free, pilot) | 0.614 [0.574, 0.654] |

- **Every grid cell has the same sign.**
  - v4 gap: 0.080 to 0.098.
  - DS gap: 0.046 to 0.074.
  - Half-split gap: 0.024 to 0.051.
- **Tuning-set targets** (never used to select θ): Full 0.750; gaps over v4, half split, DS and elimination are 0.092,
  0.045, 0.076 and 0.214. No selection bias is visible.
- **Sibling tempering:** β 0.5 is worse by 0.027 [0.019, 0.036]. β 0.75 is −0.006 [−0.012, 0.000], within noise.
  Under a numeric shift the results are the same.
- **Simulator swap** (llama player), Full minus each source arm:
  - Full 0.088 above the swap baseline.
  - Ensemble 0.113.
  - DS 0.099.
  - The qwen-plus-judge arms are 0.045 to 0.055.
  - Without llama: 0.044.
- **Live vs dense granite agreement:** exact 0.780, polarity on firm answers 0.911.

## Result (final, 2026-12-07 12:30)
- **All 110 tasks wrote `metrics.json`** (85 main, 25 option B; `missing.sh` over every task file prints nothing).
  - Live r2 to r5 ran pinned on job 9140597. Live r4's one log warning was a no-CUDA retry (try 1/5), not a failure.
- **Reduce:** 175 claims, one pins hash (7ad583ec…), code 778776f, 89a470f, e0ca23d, 1f152c6, 2a1af50, written to
  `paper/generated/`. P1 to P5 are unchanged from the trial (Holm p 0.0005 each).
- **Live player, five replicates** (engine replayed on the free games' targets, popularity targets):

| | ρ 0 | ρ 0.1 | ρ 0.2 |
|---|---|---|---|
| Full, live player | 63.2 | 54.3 | 44.4 |
| qwen-only θ, live player | 57.6 | 48.4 | 38.5 |
| live minus dense answers, Full (points) | −16.9 | −20.3 | −21.3 |

- **Against the same live player, at ρ 0.1:**
  - Full leads qwen3:8b free by +49.7 points.
  - qwen-only θ leads qwen3:8b free by +43.8.
  - Full leads qwen3:32b free by +31.0.
- **Retention at ρ 0.2:** the engine answered live keeps 70% of its ρ 0 success; qwen3:32b keeps 44%.
- **Figures** were regenerated from the pooled replicates. Corpus drop per doubling: 2.0 to 7.6 points (it was
  3.3 to 6.7 before every replicate landed).

## Decision
- The paper reports only this reduce. P5 is reported in bank mode, with the move from free mode after the pilot
  disclosed in the protocol.
- The live channel's cost (about 20 points) is stated in RQ1 and the limitations. Every asker comparison holds the
  channel fixed.
- Open, not run: human players, frontier askers.
