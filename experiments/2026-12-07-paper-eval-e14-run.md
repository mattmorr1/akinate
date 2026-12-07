# Paper eval E-14: full SCC run and option B arms
**Date:** 2026-12-06 to 2026-12-07 · **Tickets:** E-12, E-14 (planning/05)
**Runs:** SCC `runs/2026-12-06-*` (one AKI_RUN_DATE for every arm, so the reduce pairs them)
- First submit: code 778776f, logs `logs/2026-12-06-778776f`, jobs 9121145 (cpu), 9121146 (gpu), 9121147 (gpu2),
  9121148 (reduce).
- Resubmit with MISSING=1: code 89a470f (paper-eval-v4), jobs 9136881 to 9136885.
- Option B arms with SUPPL=1: code 89a470f, jobs 9136887 to 9136889. A duplicate of both (9136896 to 9136903) was
  cancelled before any array task started, so no two tasks wrote the same run directory.

## Question
Do all of the planning/05 §6 arms, and the §6.2 soundness arms (tuning-set, tempering, simulator ladder, live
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
  - Fix: they are now bounded to NSLOTS. This is an inference; SCC left no reaper message.
- **The reduce** failed, as expected, on the missing oracle-t30 runs.

## Result (resubmit and option B)
Pending.

## Decision
Pending.
