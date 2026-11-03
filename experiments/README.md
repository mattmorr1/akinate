# experiments/

A dated lab notebook. Each file is one question we tried to answer. File names are `YYYY-MM-DD-<slug>.md`.

Template:

```markdown
# <title>
**Date:** YYYY-MM-DD · **Tickets:** D-xx · **Data:** config_hash / git_sha
## Question
## Setup        (command, config diff, inputs)
## Result       (numbers, tables, links into reports/)
## Decision     (what we change because of this; open follow-ups)
```

| Date | Entry | Outcome |
|---|---|---|
| 2026-10-28 | [Pilot corpus v0](2026-10-28-pilot-corpus.md) | 100 entities x 57 questions built. Search resolution needed a class rule plus 5 pins |
| 2026-11-01 | [Pilot labeling, calibration, eval](2026-11-01-pilot-labeling-eval.md) | Full 0.61 vs random 0.40; ceiling is question-bank separability, so the bank grew to 335 questions. Full corpus: 0.26 at rho 0.1; oracle 0.74, so theta softness + labeler disagreement, not separability |
