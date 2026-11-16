# Question audit, blind judge labels for collapsed questions, pruned bank, numeric slip
**Date:** 2026-11-15 · **Tickets:** L-03, E-02, E-04 · **Run:** `train/runs/2026-11-15-eval-full-claude-prune/`

## Question
A manual audit of the 335 questions found three problems:
- questions where θ had collapsed, so no entity could reach yes;
- questions where qwen's labels were plainly wrong (South America);
- about 45 questions that are Wikidata jargon, duplicates of another question, or facts a player cannot know.

Do blind re-labels of the collapsed questions help, and does dropping the bad questions cost anything once the sim
stops answering numeric questions perfectly?

## Setup
- **Audit:** per question, θ yes-rate, agreement between qwen, the player and Wikidata, Dawid-Skene sensitivity and
  specificity, the most correlated sibling, and EIG at the prior per category. Ad hoc scripts, not in the repo.
- **Judge labels:** four Claude subagents labeled 20 questions over every applicable entity (8990 cells). They saw only
  entity label and description, never labels_* or θ. `make adjudicate` writes `labels_claude.parquet`. `claude` is now
  a theta source and a Dawid-Skene annotator.
- **Pruned bank:** `model.yaml exclude_questions` holds 43 questions: 9 of 10 memberships, Wikidata place-type jargon,
  traveler/designer/biographer, duplicate keys, height 1.7/1.75, elevation 20–200 m, area 100/500 km², obscure
  honours, and tourist destination. The eval treats them as already asked; the bundle drops their columns.
- **Numeric slip:** `eval.rho_kind: {numeric: 0.1}`, added to rho on numeric questions in every system. The hybrid sim
  reads these answers off Wikidata, which a human cannot do. **Absolute numbers are not comparable with earlier runs.**
- Each change has its own ablation system: `Full, all questions` and `Full, no claude labels`. 1000 paired games.

## Result
| system | pop 0 | pop 0.1 | pop 0.2 | uni 0 | uni 0.1 | uni 0.2 |
|---|---|---|---|---|---|---|
| Full (judge labels, pruned) | 0.745 | 0.677 | 0.580 | 0.725 | 0.647 | 0.524 |
| Full, all questions | 0.753 | 0.689 | 0.572 | 0.735 | 0.651 | 0.537 |
| Full, no claude labels | 0.737 | 0.667 | 0.578 | 0.723 | 0.642 | 0.529 |
| Raw map (no reliability) | 0.763 | 0.685 | 0.590 | 0.738 | 0.661 | 0.537 |
| Full, fitted C | 0.771 | 0.703 | 0.582 | 0.742 | 0.662 | 0.556 |
| Full, t_max 30 | 0.794 | 0.730 | 0.638 | 0.764 | 0.701 | 0.588 |
| v1 bundle | 0.702 | 0.624 | 0.513 | 0.675 | 0.586 | 0.486 |

- **Pruning costs nothing measurable:** -0.4 to -1.3 points, every p > 0.3. Even with the numeric slip the sim still
  rewards impossible questions a little, so with humans the cut should help.
- **Judge labels:** +0.2 to +1.0 points, every p > 0.2, so a tie leaning positive. 20 of 335 questions is a small share,
  and Dawid-Skene overrides the judge where llama disagrees (next bullet).
- **Llama is counted twice.** `llm_b` and `player` are both llama3.1:8b, and Dawid-Skene treats them as independent
  votes. θ agrees with the judge on 95.6% of firm cells, but it overrides the judge's "no" on 127 container cells and 52
  office cells, overrides 167 beard cells, and drops 12 of the 14 Olympic medallists the judge marked yes.
- **Reliability lost its edge under the numeric slip.** The raw map is now at or above Full in every condition (+0.8 to
  +1.8 points, p > 0.17). In the 2026-11-12 runs, reliability beat the raw map by 6 to 7 points. That supports the
  caveat from the reliability experiment: most of that gain came from numeric questions the hybrid sim answers
  perfectly. Not yet isolated: the raw map now also averages in the judge labels.
- Fitted C beats the config C again at pop 0 (0.771, p 0.019), but ties elsewhere. Across three runs it flips between
  winning and tying, so treat it as noise.
- Side findings: in the corpus, seal, sparrow, cabinet and lock resolve to the stamp, the missile, the government body
  and the canal lock. The `absent_means_no` continent rule gives a hard "no" for Buenos Aires and Chimborazo.

## Follow-up: numeric slip off
**Run:** `train/runs/2026-11-15-eval-full-claude-prune-noslip/`. Same config with `rho_kind: {}`, 1000 paired games.
The p-values are McNemar tests against Full.

| system | pop 0 | pop 0.1 | pop 0.2 | uni 0 | uni 0.1 | uni 0.2 |
|---|---|---|---|---|---|---|
| Full | 0.765 | 0.694 | 0.616 | 0.741 | 0.674 | 0.571 |
| Full, all questions | 0.777 (p 0.18) | 0.706 | 0.624 | 0.751 | 0.687 | 0.572 |
| Full, no claude labels | 0.759 | 0.688 | 0.612 | 0.736 | 0.657 (p 0.08) | 0.576 |
| Raw map | 0.778 (p 0.34) | 0.700 | 0.615 | 0.750 | 0.684 | 0.582 |
| Full, fitted C | 0.790 (p 0.02) | 0.722 (p 0.03) | 0.613 | 0.763 (p 0.03) | 0.693 | 0.597 |
| Full, t_max 30 | 0.813 | 0.740 | 0.671 | 0.778 | 0.726 | 0.621 |
| v1 bundle | 0.719 | 0.662 | 0.544 | 0.682 | 0.609 | 0.532 |

- The numeric slip costs about 2 to 3.5 points across the board. It does not change the ranking.
- **The raw map ties Dawid-Skene even without the slip** (-0.1 to +1.3 points, every p > 0.3). So the numeric slip
  was not what erased the 6 to 7 point reliability gain from 2026-11-12. Two things changed since then. The raw map now
  averages in the judge labels, which fix the collapsed questions where reliability used to help. And `claude` joined
  Dawid-Skene, where llama is still counted twice. Dawid-Skene is no longer earning its complexity.
- Fitted C wins in 3 of 6 conditions here (p ≤ 0.03), which counts against the earlier "noise" reading.

## Decision
- Keep the pruned bank and the judge labels. Neither costs anything in the sim, and both fix things a human would hit.
- Next:
  - replace Dawid-Skene with a supervised stacker fit on gold cells (`make stack`; this also avoids counting llama twice);
  - revisit fitted C;
  - sweep the corpus for entities resolved to the wrong Wikidata item.
