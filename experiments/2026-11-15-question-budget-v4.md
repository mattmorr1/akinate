# Question budget 30, editor notes stripped, bundle v4
**Date:** 2026-11-15 · **Tickets:** E-04, A-02 · **Run:** `train/runs/2026-11-15-eval-full-tmax30/`

## Question
Every run since 2026-11-12 shows that a 30-question budget beats 20 by 4 to 7 points, more than any modelling change.
Should the served game use it? Separately, 4 food descriptions carried Wikidata editor notes ("use Q13189 for the
species") into the labeler prompts.

## Setup
- `model.yaml engine.t_max: 20 -> 30`. The eval's extra systems now price the shorter budgets (`t_max: [20, 25]`).
- `pilot.labels` drops any description clause containing a QID (`EDITOR_NOTE`). It affects lemon, peach, avocado and
  garlic. Corpus rebuilt; labels rerun (only those prompts missed the cache, about 3 min in total); theta refit.
- Config C kept (fitted C rejected, see `2026-11-15-entity-meanings.md`). 1000 paired games, numeric slip on.

## Result
| system | pop 0 | pop 0.1 | pop 0.2 | uni 0 | uni 0.1 | uni 0.2 |
|---|---|---|---|---|---|---|
| Full (t_max 30) | 0.812 | 0.756 | 0.635 | 0.762 | 0.701 | 0.603 |
| Full, t_max 25 | 0.792 | 0.720 | 0.606 | 0.753 | 0.686 | 0.578 |
| Full, t_max 20 | 0.762 | 0.676 | 0.558 | 0.723 | 0.650 | 0.541 |
| Raw map | 0.768 | 0.707 | 0.599 | 0.762 | 0.707 | 0.598 |
| Full, fitted C | 0.816 | 0.754 | 0.646 | 0.780 | 0.724 | 0.609 |
| v1 bundle | 0.667 | 0.602 | 0.517 | 0.669 | 0.581 | 0.465 |

- The budget costs about 4 to 5.5 questions per game: mean questions on successful games rise from 19.4 to 23.4 at
  pop 0, and from 21.5 to 26.9 at pop 0.2. Success rises by 4 to 8 points in every condition.
- Tuning now picks gamma = 0.0 (uniform prior) and tau_guess = 0.8, against 0.7 / 0.9 at 20 questions. With more turns,
  the popularity prior stops paying for itself.
- At 30 questions the raw map trails Dawid-Skene at pop rho 0 to 0.2 (-3.6 to -4.9 points) and ties on uniform targets.
  The gap from 2026-11-12 partly reappears with the longer budget.

## Decision
- Serve 30 questions. `make bundle VERSION=v4 RUN=train/runs/2026-11-15-eval-full-tmax30` built
  `data/bundles/v4`. Smoke test through the server app: seal, lemon, Buenos Aires and lock each guessed with the
  corrected meanings. Not deployed.
- Once v4 is deployed, switch `eval.yaml reference` to it so later runs compare against what is served.
