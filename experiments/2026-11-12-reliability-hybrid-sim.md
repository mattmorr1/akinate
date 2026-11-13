# Per-question reliability, continent rule, hybrid player sim
**Date:** 2026-11-12 · **Tickets:** L-03, E-04 · **Run:** `train/runs/2026-11-12-eval-full-player-reliability/`

## Question
The disagreement breakdown showed a quarter of theta-vs-player disagreement sits on Wikidata numeric cells where the
8B player misreads years (born before 1980: player yes 0.19, Wikidata 0.90). With the simulator fixed there, does a
per-question reliability model of the LLM labels beat the raw map, and does the continent "other value -> no" rule hold?

## Setup
- **Hybrid sim** (`eval.player.wikidata_numeric`): numeric cells Wikidata decides are answered from the fact; all
  other cells stay the article-reading player. rho still adds uniform noise.
- **Continent rule** (`templates.on_continent.absent_means_no`): an entity with another P30 value gets Wikidata no.
  Before it, those 1009 cells disagreed with the player 21.5% of the time. Not applied to memberships: there the
  player says yes on 98% of other-value cells (Wikidata incompleteness).
- **Reliability** (`theta.reliability`): two-coin Dawid-Skene per question over qwen, llama3.1 and the player, fit on
  the 30% tuning entities only, strength 20, clip [0.5, 0.99]. Theta uses only qwen's answers through the posterior.
- Literature behind it: Kaggle LLM 20 Questions 9th place (question "clarity" filter against an answerer mismatch),
  Jedynak et al. 2012 (greedy entropy is optimal when the noise model is right), Golovin et al. 2010 (it degrades when
  it is wrong).

## Result
Test split, 1000 paired games, tuned gamma 0.7, tau 0.9 (pop = popularity targets, uni = uniform).

| system | pop 0 | pop 0.1 | pop 0.2 | uni 0 | uni 0.1 |
|---|---|---|---|---|---|
| Full (reliability) | 0.792 | 0.719 | 0.632 | 0.765 | 0.674 |
| Raw map (no reliability) | 0.728 | 0.657 | 0.569 | 0.696 | 0.613 |
| Calibrated c | 0.711 | 0.655 | 0.561 | 0.677 | 0.616 |
| v1 bundle | 0.719 | 0.662 | | 0.682 | 0.609 |
| Full, t_max 30 | 0.814 | 0.760 | 0.668 | 0.792 | 0.722 |
| B4 half-split | 0.743 | 0.669 | | 0.714 | 0.624 |
| B3 hard elimination | 0.674 | 0.556 | | | |
| Full, masks on | 0.718 | 0.624 | 0.520 | | |
| Ensemble llm+llm_b (shares sim model) | 0.847 | 0.798 | | | |

- Reliability beats the raw map by 6 to 7 points in every condition (McNemar p < 0.001).
- EIG now beats half-split (0.792 vs 0.743, p < 0.001); it tied when the labels were noisier.
- Label agreement with the (hybrid) player on test cells: reliability 0.929, raw 0.922, calibrated 0.920.
- Least reliable questions for qwen: South America (spec 0.50), born before 1900 to 1940, traveler, area over
  100 / 500 km2, "bigger than a car", "found in an office or school".

## Decision
- Keep reliability on and the hybrid sim as the default player sim; the jump from 0.40 to 0.73 for the raw map is the
  simulator fix, not the engine. Earlier player-sim numbers are not comparable with these.
- **Caveats:** llama and the player are the same model, so Dawid-Skene rates them above qwen (0.95 vs 0.89 balanced
  accuracy) and the latent truth leans toward the simulator; part of the 6 points is fitting the sim. The hybrid sim
  makes numeric questions as reliable as Wikidata, which a human who half-remembers dates is not; rho is the stand-in.
  Human games remain the check.
- Next: the ask-or-guess stop rule (t_max 30 still adds 2 to 4 points), and membership applicability once humans play.
