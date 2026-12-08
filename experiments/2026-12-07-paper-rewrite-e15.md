# Paper rewrite E-15: every number from the pinned reduce
**Date:** 2026-12-07 · **Tickets:** E-15 ([planning/05](https://github.com/mattmorr1/akinate/blob/archive/planning/planning/05-eval-plan.md)) · **Runs:** `train/runs/2026-12-06-*` (E-14)
**Commits:** e404fb6, cd6b45b, 3fd8a83, 78aa4c1

## Question
Can every result in the paper be read from `paper/generated/macros.tex` (configs/paper.yaml), so that rerunning
`make paper-reduce` updates the paper and no number survives from the unpinned draft?

## Setup
- main.tex inputs `generated/macros`. Helpers: `\pts{X}` (value plus CI), `\absv` (drops the sign), `\keep{a}{b}`
  (retention %), `\dif{a}{b}` (difference of two rates in points).
- `fmt` units: pct, pts (signed, a rounded zero unsigned), num, int, p, d3 (label scores).
- New registry rows: LQh to LQk (calibrated-map label quality) and the live grids (Live, OursLiveVsLLM,
  QwenLiveVsLLM, OursLiveVsBigLLM, LiveChannel).
- Rewritten on macros: abstract, intro, protocol, results (with a new Robustness subsection), discussion, appendix
  tables (askers, label quality).

## Result
- **Removed** (no registry row and no pinned source): elimination's question counts, the asker's guess habits, the
  forced-guess share, "6.8 questions saved".
- **Checked by hand against pinned artifacts** (no macro, marked in the text):
  - Rank medians, from canonical r1 to r5, popularity, ρ 0.1: Full 259, 33, 8, 2 and Half-split 259, 56, 17, 4. Both
    match the draft.
  - Wikidata share of applicable cells in the v6 bundle: 13.1% (20,876 of 158,970). The draft said 14%, which came
    from the 335-question corpus. Now 13%.
  - qwen3 agreement with Wikidata (63.9% person, 82.8% place): `reports/label_audit.md`. Now cited as the label audit.
  - "Under 0.5 bits per answer" is the method's capacity bound (C41), not a measurement.
- **Replaced** (the draft text came from unpinned runs):
  - Example game (app:game): now canonical r1, Full, popularity ρ 0. The story is unchanged (alive? no, 13 to 194;
    rank 1 at question 16; beard and Golden Globe errors). The details differ: 35 questions, not 34; guesses at
    π 0.653, 0.781, 0.899, not 0.827, 0.840, 0.893; the target leads 14 answers after the error, not 13.
  - Intro anecdote: no pinned transcript has qwen3:8b guessing Einstein, Gauss and Turing for Bill Gates. Now free r1,
    ρ 0: after "a key figure in a major technological advancement? yes" it guessed Turing, Hopper and Berners-Lee and
    lost.
- **Trial build** with the live arm at r1 only (live grids paired against free r1): 175 claims under one pins hash.
  The paper is 12 pages with no undefined references. The live numbers are provisional until r2 to r5 land.

## Decision
- No hand-typed result stays without a pinned source named in the text or here.
- Final reduce (E-14) is in. Live sentences rechecked at five replicates: retention 70% against 44%, LiveChannel
  −20.3 [−24.5, −16.1], Full leads 32b by +31.0. The paper builds to 12 pages with no undefined references.

## Reviewer pass (2026-12-07)
- **New macros** (`configs/paper.yaml`): `BankTurns`, `BigTurns` and `LiveTurns` grids (`questions_all`, popularity). They fill the blank $\bar q$ cells of tab:askers. No existing macro changed in `make paper-reduce`.
- **Checked:** the 31.0-point lead over qwen3:32b is paired on its 3 replicates (`inner: true`), while the table rows pool 5 and 3, so 54.3 - 21.5 = 32.8 is expected. Text and caption now say so.
- **Checked:** LLM labels span 190,440 cells over all 335 questions, 158,970 on the 282 kept. Wikidata decides 20,876 (θ at 0.97 or 0.03 in v6), 13.1%. The 26,212 in the method text was the 335-question count.
- **Checked:** answer-channel capacity with θ in [0.03, 0.97] under C1/C0 is 0.537 bits (0.598 at θ in {0, 1}), so the uniform-target bound is about 20 answers, not 21.
- **Checked:** the qwen3 asker runs with `think: false` (shared Ollama client) and `num_predict: 512`.
- **Scope:** Thompson sampling, embeddings, on-demand synthesis, AllenAI/McRae and human calibration were never implemented. They were cut in the v2 plan (2026-11-01) with add-back triggers, none of which fired. `make mine` produced 227 candidates (2026-11-29) that were never reviewed. Streamlit (a02a377) was replaced by the stateless app (8e39f1d).
- **Correction (2026-12-08):** the 0.537-bit figure above used θ at 0.98 instead of 0.97. With θ in [0.03, 0.97] the capacity is 0.5095 bits, and an even split is optimal (scanned w in [0, 1]). So the bound is log2(1585) / 0.51 ≈ 21 answers. The paper now says 0.51 and 21 in all four places.
- **New macros:** the six tab:tune cells (`TuneUni*`, `TunePop*`, from `tuning.<i>.success`). γ=0.7 ties at 75.0 for τ 0.8 and 0.9, and the lowest threshold wins the tie. `EqNoJudge` (-0.2) is the paired difference. The rounded table rows differ by 0.3.
