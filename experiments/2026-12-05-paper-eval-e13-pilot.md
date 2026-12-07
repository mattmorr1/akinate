# Paper eval E-13: SCC pilot
**Date:** 2026-12-05 · **Tickets:** E-11, E-13 ([planning/05](https://github.com/mattmorr1/akinate/blob/archive/planning/planning/05-eval-plan.md))
**Runs:** SCC `pilot-runs/2026-12-05-*` (pins 9116121, cpu 9116122, gpu 9116123 then 9116443 / 9116548); code 33a564e, then 5c2bba4, then e24166b

## Question
Do the SGE jobs run unattended on SCC, what does one replicate cost, and is the paper-asker design (200 games per
condition) affordable?

## Setup
`PILOT=1 make scc-submit`: one `paper-canonical` replicate (CPU), and four GPU tasks (free qwen3:8b, bank qwen3:8b,
free qwen3:32b, agree) at 20 games per condition, ρ ∈ {0, 0.1, 0.2}, popularity and uniform targets.

## Result
- Pins verified on SCC (corpus, theta `0a886e…`, bundles, Ollama manifest blobs).
- CPU `paper-canonical` r1: 3,058 s wall, 9.4 GB peak. That is over the 4 GB request, so tasks now ask for omp 3 (12 GB).
  At popularity ρ 0.1: Full 0.748, v4 bundle 0.634 (−0.114), DS 0.683, B4 0.696, B3 0.555, qwen-only θ 0.662.
- SCC GPUs run in **Exclusive_Process** mode, which caused three failures:
  1. With Vulkan on, Ollama's second CUDA probe zeroes the GPU, and the Vulkan backend then offers the three
     unassigned GPUs. The reaper killed task 3 on SCC-211 GPU 3.
  2. With `OLLAMA_VULKAN=0` alone, Ollama finds no CUDA device and silently falls back to the CPU (test job 9116386).
  3. `OLLAMA_LLM_LIBRARY=cuda_v12` probes one library, and Ollama gets CUDA0 on the assigned device (9116410).
  A GPU already held by another context gives no CUDA at all (scc-502), so that case now requeues (exit 99).
- One CUDA context per GPU means one loaded model. In free mode, which runs a qwen3 asker against a live granite
  player, Ollama reloads the other model on every call. The 32b task did 115 loads for 533 calls in 13 min, with a
  median call of 5.4 s, about 40 s per game. With both models loaded (the Vulkan run), free qwen3:8b took 376 s per
  120 games.
- Agreement of the live and dense granite player: exact 0.810, polarity on firm answers 0.907.
- First LLM-asker numbers, n = 20 per cell (noisy):
  - free qwen3:8b: 0.00–0.05 at every cell
  - free qwen3:32b: 0.45 at popularity ρ 0 (Full 0.70)

- Two GPUs per free task (ce3ace7, replicate 2, uncached, L40S): each GPU loads its model once and never swaps.
  free qwen3:8b took 261 s per 120 games (about 1,900 calls); free qwen3:32b took 1,618 s per 120 games
  (about 5,900 calls). The first try at concurrent server start raced on discovery, so servers now start one at a time.
  r2 asker success, popularity then uniform at ρ 0 / 0.1 / 0.2: 8b 0.05 at every cell (0.00 at uniform ρ 0.2);
  32b 0.40/0.25/0.05 and 0.35/0.10/0.15, against Full 0.90/0.85/0.70 and 0.80/0.75/0.65.

## Decision
Free mode gets two GPUs per task (option A): granite on the first, the asker on the second, one Ollama each.
Bank and agree are unaffected. Ollama confinement is fixed and verified.
