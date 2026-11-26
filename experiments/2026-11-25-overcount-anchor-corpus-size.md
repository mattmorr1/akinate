# Numeric overcount, Wikidata-anchored reliability, corpus size, card mode
**Date:** 2026-11-25 · **Tickets:** V2/R2 (02), A1 (03), E-03, A-02 · **Data:** runs
`train/runs/2026-11-25-eval-full-{numeric-overcount,a1-anchored,corpus-size}`; theta af5ec6be; git c82cce5 + this change

## Question
1. Sibling numeric questions (born before 1900 / 1920 / ...) share one fact but update the posterior as independent
   evidence. What does that cost, and does tempering the siblings (R2) recover it?
2. The A1 screen suggested reliability weighting partly fits the simulator. If the Dawid-Skene latent truth is pinned to
   Wikidata instead of annotator consensus, what happens to label quality and to games?
3. Why ~1.6k entities: how does success change with corpus size?

## Setup
- Correlated sim (`player.numeric_shift`): once per game and numeric family, the yes/no step moves one threshold down or
  up with probability shift/2 each, so every sibling answers from the same misremembered value. The extra independent
  numeric slip is off (`rho_kind.numeric: 0`) in this study; base rho 0.1 still applies.
- R2 (`beta_sibling`): after a family's first answer, its siblings use C^beta (rows renormalized) for both EIG and the
  update. Eval-only, so the server never silently ignores it.
- Anchor (`theta_variants[].anchor`): in the reliability EM, w = Wikidata yes/no on every tuning cell Wikidata decides.
  The fit stays on tuning entities. New report table: LLM-only theta (no Wikidata override) scored on the test cells
  Wikidata decides (18,176 cells), so label quality is measured without any simulator.
- Corpus size (`corpus_n`): the prior is cut to the n most-linked entities (-inf elsewhere). theta and the question bank
  are unchanged. Targets outside the cut count as failures; `success_covered` is paired against Full on the same
  covered games.
- All studies: knobs fixed at v4 (gamma 0, tau 0.8); 1000 popularity + 1000 uniform test games per condition; llama
  player sim. Each run takes 15-20 s.

## Result
**Numeric overcount** (popularity, rho 0.1):

| Sim | Full | beta 0.5 - Full | beta 0.75 - Full |
|---|---|---|---|
| Independent (shift 0) | 0.744 | -0.036 | -0.021 |
| Correlated (shift 0.2) | 0.730 | **-0.031 [-0.049, -0.013]**, p_holm 0.004 | **-0.020 [-0.035, -0.004]**, p_holm 0.013 |

The correlated error costs Full about 1.5 points, and tempering loses about 2-3 points, even on the sim built to reward
it. Sibling thresholds sit near corpus deciles (born_before yes rate 9% to 90% in roughly 10-point steps), so each
sibling still carries information of its own.

**Anchored reliability:**

| theta | Logloss vs Wikidata | AUC | Games: diff vs Full [95% CI] |
|---|---|---|---|
| Full (consensus DS, 4 annotators) | 0.911 | 0.714 | - |
| Anchored, 4 annotators | 0.569 | 0.836 | +0.014 [-0.008, 0.035] |
| Anchored, without llm_b and player | **0.472** | **0.868** | **-0.092 [-0.121, -0.063]** |
| Consensus, without llm_b and player | 0.906 | 0.674 | -0.084 [-0.113, -0.058] (screen) |
| Raw map | 0.758 | 0.764 | -0.028 [-0.055, -0.003] |

The theta with the most accurate labels plays worst against a simulator built from the same model family that it
dropped. That fits leakage. The independent simulator (gemma3:12b) decides between leakage and real signal.

**Corpus size** (popularity, rho 0.1; `train/runs/2026-11-25-eval-full-corpus-size/report.md`):

| n | Target coverage | Success, all targets | Success, covered | Full on the same games | Diff |
|---|---|---|---|---|---|
| 100 | 0.094 | 0.087 | 0.926 | 0.872 | +0.053 |
| 200 | 0.216 | 0.194 | 0.898 | 0.810 | +0.088 |
| 400 | 0.385 | 0.331 | 0.860 | 0.740 | +0.119 |
| 800 | 0.646 | 0.520 | 0.805 | 0.741 | +0.063 |
| 1200 | 0.830 | 0.629 | 0.758 | 0.728 | +0.030 |
| 1585 | 1 | 0.730 | 0.730 | - | - |

Success on covered targets falls about 3-5 points per doubling of n. Part of that is the famous end being easier (see
the Full column); the paired diff is the pure cost of more look-alikes. Coverage here is against the simulator's own
target draw. Real coverage needs human free-play data.

**Card mode (A-02, for E-03):** `/api/deal` deals 3 cards from the bundle run's test split, weighted like the
simulator's popularity targets (`log_prior(sitelinks, 0.7)`). The cards are HMAC-signed to the game id. Finish checks
that the target is a dealt card and that a win's guess equals it; it logs `mode`, `dealt`, `redeals`. Free-mode losses
now log a typed `target_name` when the entity is not listed. A scripted end-to-end game against a local bundle logged
correctly. The bundle now carries `sitelinks` and `deal_pool`, so v4 has no card mode until it is rebuilt.

## Decision
- R2 rejected. Keep independent siblings and name V2 as a measured approximation (about 1.5 points under a one-threshold
  correlated error).
- Anchored reliability is the candidate default: much better labels, no game loss. Adopt it only if it holds on the
  gemma sim.
- The human study uses card mode for the sim-vs-human check: same targets, so the comparison is paired. Free mode
  measures coverage, and expected real success is about coverage(n) x success_covered(n).
- "Keeps learning the more you play" was removed from the readme. Nothing consumes logged games until A-03.
- Open: a gemma3:12b dense player (`make player PLAYER=gemma`) and A1 + anchored rerun with `player.labels:
  player_gemma`.
