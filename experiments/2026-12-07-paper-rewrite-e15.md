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
