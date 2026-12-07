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
| 2026-11-15 | [Question audit + judge labels](2026-11-15-question-audit-judge-labels.md) | Blind Claude labels on 20 collapsed questions and a 43-question prune both tie Full (p > 0.2). Numeric slip costs 2-3.5 points. The raw map now ties Dawid-Skene with or without the slip; fitted C wins 3 of 6 with it off |
| 2026-11-15 | [Supervised theta stack](2026-11-15-supervised-theta-stack.md) | Negative: logistic and LightGBM stackers on gold cells win entity-fold CV but tie Dawid-Skene on the MNAR gate (AUC 0.82-0.83) and lose in the eval. Disabled (`eval.stack: []`) |
| 2026-11-15 | [Functionality and corpus guessability audit](2026-11-15-capability-audit.md) | Census of all 1,109 held-out targets: 73.4% hybrid vs 45.2% article-only; 237 targets fail five hybrid attempts. Meaning errors, exact theta collisions, reference-bundle mapping bug, and prioritized improvements documented; offline diagnostic script included |
| 2026-11-15 | [Entity meanings](2026-11-15-entity-meanings.md) | 35 things re-pinned (seal, sparrow, cabinet, lock, ...), continent overlaps leave cells unknown, labels bound to the QID list. Aggregate within noise; fitted C wins pop rho 0 for the 4th run (0.797, p < 0.01) |
| 2026-11-15 | [Question budget + v4](2026-11-15-question-budget-v4.md) | t_max 30 beats 20 by 4-8 points for 4-5.5 more questions; tuning drops the popularity prior (gamma 0). Editor notes stripped from descriptions. Bundle v4 built, not deployed; fitted C rejected (sim vocabulary) |
| 2026-11-25 | [Validation infra + ablation screen](2026-11-25-ablation-screen.md) | Keyed noise, traces, clustered paired stats, study overlays. A1: dropping the `player` annotator (the simulator's own model) costs 8.4 points and puts reliability below the raw map, so its gain is partly simulator agreement. Article-only player -23 to -28; EIG beats half-split only at a 20-question cap |
| 2026-11-25 | [Numeric overcount, anchored reliability, corpus size](2026-11-25-overcount-anchor-corpus-size.md) | Correlated numeric errors cost ~1.5 points; R2 tempering loses 2-3 (rejected). Wikidata-anchored DS: logloss 0.911 -> 0.569, games +0.014 (ns); anchored without llama annotators has the best labels and loses 9 points, a leak signature. Success on covered targets falls 3-5 points per corpus doubling. Card mode for the human study. Granite (independent) sim: Full 0.644 vs 0.725; dropping llama annotators costs 4.2 not 8.4 points, so about half their gain was leakage; raw map ties Full |
| 2026-11-29 | [Gemma2 labeler + raw-map ensemble, v6](2026-11-29-phase12-ensemble-gemma2.md) | Third independent family (`gemma2:9b`) plus `llama3.1:8b`, now un-leaked against the granite sim: 4-source raw map beats v4 by 6.6-10.1 points; Dawid-Skene loses to the raw map by 4.0-6.3 even with 4 independent annotators. 53 questions pruned, positive-only Wikidata facts for things. Bundle v6 |
| 2026-12-07 | [Paper eval E-14: SCC run](2026-12-07-paper-eval-e14-run.md) | Every §6 and option B arm at pinned v6 under one pins hash. Failures fixed: Ivy Bridge SIGILL (avx2), GPU busy, 32b runaway replies, libm ulp in the drift check, the uv NFS race, the reaper (taskset pin). P1 to P4 hold. P5 (bank) is +61.4 points. Live player costs the engine about 20 points |
| 2026-12-07 | [Paper rewrite E-15](2026-12-07-paper-rewrite-e15.md) | Every result in the paper comes from generated macros. Unsourced numbers were cut; the example game and intro anecdote were replaced from pinned transcripts; Wikidata share corrected from 14% to 13% |
