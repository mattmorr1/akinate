# Validation infrastructure and the 03 ablation screen
**Date:** 2026-11-25 · **Tickets:** E-02, [planning/03](https://github.com/mattmorr1/akinate/blob/archive/planning/planning/03-validation-and-ablation-studies.md) · **Data:** base run `train/runs/2026-11-25-eval-full-crn`; theta af5ec6be

## Question
[planning/03](https://github.com/mattmorr1/akinate/blob/archive/planning/planning/03-validation-and-ablation-studies.md) asked for decoupled seeds, keyed answer noise, all-game metrics, target-clustered paired statistics with a
declared Holm family, and a first screen of A1-A3, A5 (and A7) at rho 0.1 with frozen knobs. Which ablations move Full?

## Setup
- Runner: noise is keyed by (response seed, attempt, target, question), so arms see the same answer to the same
  question, and so do different rho values. The split seed stays `eval.seed`, because the reliability fit uses it.
  Keying costs one `default_rng` per game, about 5 us, against about 39 us per EIG turn (measured).
- Statistics: paired differences vs Full with a target-clustered bootstrap CI and a sign-flip p. Holm applies only to
  `eval.primary`; everything else is exploratory. The p floor is 1/1001.
- Screen: `make eval STUDY=configs/studies/<arm>.yaml` with knobs fixed at v4 (gamma 0, tau 0.8). 1000 popularity +
  1000 uniform test games per condition. A2 uses `make compare` between runs. Each arm takes 7-19 s; the base run 173 s.
- Every flagged system has `shares_sim_model = True`. Full itself is flagged: its reliability annotators include
  `llm_b` and `player`, which are the simulator's llama3.1:8b.

## Result
Primary contrasts (popularity, rho 0.1; B - A, Holm within each study):

| Study | Contrast | Success B | Diff [95% CI] | p_holm | All-game questions diff |
|---|---|---|---|---|---|
| A1 | Reliability without llm_b - Full | 0.723 | -0.002 [-0.021, 0.015] | 0.92 | -0.4 |
| A1 | Reliability without llm_b and player - Full | 0.641 | **-0.084 [-0.113, -0.058]** | 0.003 | +0.9 |
| A1 | Raw map - Full | 0.697 | -0.028 [-0.055, -0.003] | 0.10 | +0.9 |
| A3 | Full without claude labels - Full | 0.718 | -0.007 [-0.020, 0.005] | 0.33 | +0.2 |
| A3 | Raw map without claude - raw map | 0.684 | -0.013 [-0.031, 0.004] | 0.33 | +0.3 |
| A5 cap 20 | Half-split - EIG | 0.504 | **-0.084 [-0.115, -0.051]** | 0.002 | +0.7 |
| A5 cap 30 | Half-split - EIG | 0.676 | -0.011 [-0.035, 0.012] | 0.45 | +1.6 |
| A5 cap 20/30 | Random - EIG | 0.053 / 0.082 | -0.535 / -0.605 | 0.002 | |
| A7 sim 0.9 | No category evidence (p_cat 1/3) - Full | 0.726 | +0.001 [-0.013, 0.014] | 1.0 | +0.4 |
| A7 sim 0.7 | same | 0.726 | +0.015 [0.001, 0.029] | 0.057 | -0.4 |
| A7 sim 1/3 | same | 0.726 | **+0.021 [0.008, 0.035]** | 0.005 | -1.4 |

A2: Full, same theta and noise keys, comparing the B run against the A run:

| Comparison | Pop rho 0 | Pop rho 0.1 | Uniform rho 0 | Uniform rho 0.1 |
|---|---|---|---|---|
| Hybrid, no numeric slip - hybrid with slip | +0.022 | +0.019 | +0.015 | +0.019 (all p <= 0.006) |
| Article-only - hybrid (both with slip) | -0.280 | -0.272 | -0.233 | -0.231 (all p 0.001) |
| Article-only, no slip - article-only with slip | -0.010 | 0.000 | -0.011 | -0.008 (all p > 0.09) |

Base run (`crn`, tuned gamma 0.7 / tau 0.9; the grid is flat within 0.008):
- Full scores 0.797 / 0.723 / 0.636 for popularity targets at rho 0 / 0.1 / 0.2.
- The v4 bundle replays at 0.792 / 0.725 / 0.633. It matches Full within 0.005 everywhere, which is expected: it is the same theta under different knobs.
- The `Ensemble llm+llm_b` system scores +0.06 to +0.10 over Full. It shares the simulator's model, so it stays a leak diagnostic.
- The new endpoints:
  - p90 questions hits the 40 cap in every system.
  - First-guess success is 0.53.
  - Success by question 10 is 0.04.
  - Wrong confident guesses: 0.15 per game at tau 0.9 vs 0.33 at v4's 0.8.

## Decision
- **A1 is the headline.** The Dawid-Skene gain over the raw map comes from the `player` annotator: llama3.1:8b reading
  the article that the simulator also reads. Without it, reliability falls 5.6 points *below* the raw map (0.641 vs
  0.697). Removing `llm_b` alone changes nothing.
  - Read this way, "reliability adds 6-7 points" (2026-11-12) is at least partly simulator agreement.
  - Do not promote any reliability change on this simulator. A1 needs a second simulator family or human answers first.
- **A2.** The article-only player loses 23-28 points. The hybrid's Wikidata numeric substitution carries the headline,
  as the capability audit found. The numeric slip costs about 2 points and only matters for the hybrid.
- **A3.** The judge labels do not matter in games, with or without reliability.
- **A5.** EIG beats half-split only under the tight cap (8 points at 20 questions). At 30 questions it buys about 1.6
  fewer questions per game, not more wins.
- **A7.** Category evidence is not load-bearing. At p_cat_sim 0.9 dropping it ties, and when the player misnames the
  category it is slightly harmful (+2 points without it). Model p_cat 0.95 is overconfident, but the effect is small.
  This is a candidate for a later retune, not a change now.
- **Next.** Run the census (`eval.census: 5`) on the A1 arms. Get an independent simulator family before any
  promotion. Readme numbers now cite the `crn` run.
