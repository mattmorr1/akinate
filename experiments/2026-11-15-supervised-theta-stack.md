# Supervised theta: logistic and GBDT stackers fit on gold cells
**Date:** 2026-11-15 · **Tickets:** L-03, E-02 · **Run:** `train/runs/2026-11-15-eval-full-claude-stack/` · **Report:** `reports/stack.md`

## Question
Can a calibrated model over qwen's answers beat Dawid-Skene and the raw map? The model is fit on gold cells: hard
Wikidata, wikidata_absent at weight 0.3, and judge labels. Its features are qwen's answer code, question, template,
kind, category, log sitelinks, log fact count, entity yes and hedge rates, and question yes rate. It never uses
llm_b or player, because they share the simulator's model.

## Setup
- `aki.model.stack`: L2 logistic regression fit by Newton steps (numpy), and LightGBM (300 rounds, 31 leaves,
  categorical question and template). Both are calibrated by isotonic regression on out-of-fold predictions. The
  judge labels and hard Wikidata labels then override the stacked value, as in `assemble`.
- Gate 1: cross-validated log-loss on gold cells, with entity folds and with template folds.
- Gate 2, the honest one: train without the judge, then score only judge cells that have no Wikidata label of any
  kind. That is 8712 cells, 7% yes. They are the only unbiased sample, because the judge labeled every applicable
  entity.
- Eval: 1000 paired games, with the numeric slip on, the same as `2026-11-15-eval-full-claude-prune`.

## Result
Gate 1 favoured GBDT by a wide margin: entity-fold log-loss 0.27, against 0.54 for the raw map and 0.56 for
Dawid-Skene. **The gold is missing not at random.** For `plays_instrument|piano`, a Wikidata label only exists when
the entity has some P1303 claim, which in practice means musicians: 36 of the 97 gold cells are yes. GBDT therefore
puts the 527 persons qwen called "no" at about 0.5. Gate 1 cannot see this, because it only scores gold cells.

Gate 2:

| method | log-loss | AUC | mean θ, judge yes | mean θ, judge no |
|---|---|---|---|---|
| constant 7% | 0.253 | 0.47 | 0.07 | 0.07 |
| raw map | 0.428 | 0.819 | 0.69 | 0.21 |
| Dawid-Skene, no judge | 0.355 | 0.830 | 0.50 | 0.16 |
| logistic (code main effect added) | 0.332 | 0.834 | 0.58 | 0.14 |
| GBDT | 0.228 | 0.825 | 0.38 | 0.09 |

Every method ranks these cells about equally well. GBDT gains on log-loss only by shrinking toward "no". The 20 judged
questions are themselves a biased pick: they were chosen because they looked broken.

Eval, as success rate with McNemar p against Full:

| system | pop 0 | pop 0.1 | pop 0.2 | uni 0 | uni 0.1 | uni 0.2 |
|---|---|---|---|---|---|---|
| Full (Dawid-Skene) | 0.745 | 0.677 | 0.580 | 0.725 | 0.647 | 0.524 |
| Raw map | 0.763 | 0.685 | 0.590 | 0.738 | 0.661 | 0.537 |
| Stack: logistic* | 0.687 (p<0.01) | 0.610 (p<0.01) | 0.469 (p<0.01) | 0.640 (p<0.01) | 0.557 (p<0.01) | 0.473 (p 0.01) |
| Stack: GBDT | 0.723 (p 0.15) | 0.635 (p 0.01) | 0.530 (p 0.01) | 0.700 (p 0.10) | 0.614 (p 0.06) | 0.509 (p 0.44) |
| Full, fitted C | 0.771 (p 0.02) | 0.703 | 0.582 | 0.742 | 0.662 | 0.556 |

\* This run used the logistic stacker before the shared answer-code effect was added. That version drove manual
questions (no gold) to about 0 yes. The fixed version still leaves most manual questions near 0, because Wikidata
gold is dominated by "no" and does not transfer to the 125 manual boolean questions.

## Decision
- Neither stacker ships. `eval.stack: []`. The code and `make stack` stay as tooling, along with this negative result.
- With these features, supervision adds calibration but no information. More information has to come from more labels
  sampled per question at random (judge-style), not from more Wikidata-supervised models.
- Next candidate: the raw map with judge labels plus fitted C. Both beat or tie Dawid-Skene in three runs. That would
  drop Dawid-Skene, and with it the problem of counting llama twice.
