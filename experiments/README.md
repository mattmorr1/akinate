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
| 2026-11-11 | [EIG diagnostic](2026-11-11-eig-diagnostic.md) | C caps a question at 0.46 bits; people/places open at that cap, then the bank runs dry after turn 10; things are short throughout. Theta rules deleted, dense player sim, fitted C, question mining added |
| 2026-11-12 | [Dense player eval](2026-11-12-dense-player-eval.md) | Raw map 0.394 vs calibrated 0.348 vs v1 0.363 at 1000 games. Oracle labels win 100% with the current 335 questions, so the limit is label agreement (10% disagreement), not the bank. Masks cost up to 10 points; fitted C and EIG-vs-half-split are flat |
| 2026-11-12 | [Reliability + hybrid sim](2026-11-12-reliability-hybrid-sim.md) | Player sim now answers Wikidata numeric cells from the fact (the 8B player misreads years): raw map 0.40 -> 0.73. Per-question Dawid-Skene reliability adds 6-7 points (0.792 pop rho 0), and EIG now beats half-split. Continent "other value -> no" on; memberships excluded |
| 2026-11-12 | [Stop rule](2026-11-12-stop-rule.md) | At a fixed 30-question budget a decaying guess threshold ties the fixed one (0.786 vs 0.790); the t_max 30 gain was budget, not timing. One-step Bayes-risk stop is myopic: lambda > 0 guesses before any question. Fitted C wins on uniform rho 0.1 |
