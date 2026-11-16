# Entity meanings, continent negatives, labels bound to QIDs
**Date:** 2026-11-15 · **Tickets:** D-05, L-03 · **Follows:** `2026-11-15-capability-audit.md` (findings 1, 2, 4)

## Question
The resolver picks the first candidate that passes the thing check. That gave seal = document seal, sparrow = missile,
cabinet = government and lock = canal lock, among others. The continent rule gave Buenos Aires and Chimborazo a hard
"no" for South America. Labels are keyed by row number, so a corrected QID would have silently kept the old labels.

## Setup
- **Labels bound to the entity list.** Every `labels_*` Parquet and `theta.json` now carries `entities_sha256`, a hash
  of the ordered QID list. `schema.read_labels` and `schema.load_theta` refuse a mismatch. Writers in the runner,
  player, adjudicate and theta stamp it. The existing files were stamped once against the old corpus. The judge CSV
  is now keyed by QID.
- **Meaning review.** Four blind subagents reviewed all 385 things. Each saw the name, its section of the list, the
  stored item and the resolver's candidates, and could look up QIDs on Wikidata. The sense policy:
  - animals: the common-name group;
  - fruit and vegetables: the food item, not the plant species;
  - objects: the physical object, never the material, practice or organisation.

  Every proposal was re-checked: it exists, its label matches, it passes `pilot.accepts`, and it is not already in
  the corpus. Results: 346 ok, 31 fix, 8 ambiguous. 35 pins went into `configs/corpus.yaml`. Kept as they were:
  corn (maize), water, paper, and robin's earlier hand pin. A pin that fails the thing check now raises instead of
  being dropped.
- **Continent rule.** `templates.yaml on_continent.overlaps` lists the values that overlap a question's continent.
  An entity with Americas, Eurasia or Central America gets no "no" for the continents those overlap. Oceania,
  Australia and Antarctica are disjoint from all five, so they still decide "no".
- **Articles.** 12 of the new food items (lemon, tomato, light bulb, ...) have no enwiki sitelink, because the
  article sits on the species item. `wikipedia.articles` now falls back to the article titled like the entity
  label. All 12 were checked by hand and land on the right page.
- **Judge labels.** 490 cells (the 35 changed things × 14 judged questions) were dropped and re-judged blind, from
  label and description only. They follow the original convention: "found on a farm" is read literally, so crops
  count as yes.

## Result
- The rebuild changed exactly the 35 pinned rows, at the same `entity_id` positions. People, places and all 335
  question keys are unchanged. Two facts changed on unchanged entities, because re-batched Wikidata queries missed
  the cache.
- With the old labels in place, `make theta` now fails with `labels_llm.parquet was built against another entity
  list`. Before this change it would have used them silently.
- Relabel: 21 min in total (qwen 8, llama 6, player 7), 0 parse failures. Only the 35 entities changed: qwen
  changed 352 cells, llama 166, the player 209, and nothing else moved. Seal now reads as a living animal that swims
  and is not man-made (qwen also says it has four legs).
- θ for South America: Buenos Aires 0.03 -> 0.92, Chimborazo 0.03 -> 0.68. Wikidata no longer decides North America
  for these two; the labelers say no, which is correct.
- The eval's reference bundle is now aligned by QID. v1 lacks the 35 new QIDs, so it can never guess them, just as
  the served game cannot.
- Eval: **Run:** `train/runs/2026-11-15-eval-full-meanings/`, 1000 paired games, numeric slip on. In brackets, the
  change from `2026-11-15-eval-full-claude-prune`:

| system | pop 0 | pop 0.1 | pop 0.2 | uni 0 | uni 0.1 | uni 0.2 |
|---|---|---|---|---|---|---|
| Full | 0.761 (+1.6) | 0.680 (+0.3) | 0.566 (-1.4) | 0.726 (+0.1) | 0.665 (+1.8) | 0.542 (+1.8) |
| Raw map | 0.745 (-1.8) | 0.667 (-1.8) | 0.565 (-2.5) | 0.718 (-2.0) | 0.635 (-2.6) | 0.538 (+0.1) |
| Full, fitted C | 0.797 (+2.6) | 0.684 (-1.9) | 0.570 (-1.2) | 0.748 (+0.6) | 0.658 (-0.4) | 0.522 (-3.4) |
| Full, t_max 30 | 0.803 | 0.733 | 0.630 | 0.766 | 0.718 | 0.616 |
| v1 bundle | 0.667 (-3.5) | 0.602 | 0.517 | 0.669 | 0.581 | 0.465 |

- In aggregate, every change is within noise; the 95% intervals are about ±2.7 points. The 35 entities are 2% of
  the corpus, so the fix matters for those targets rather than for the average. The raw map now sits slightly
  below Full (every p ≥ 0.07). Its lead in earlier runs was noise.
- Fitted C beats Full at pop 0 again (0.797, p < 0.01), which makes 4 runs where it wins at pop 0. Elsewhere it ties.

## Decision
- Keep the pins, the continent rule and the QID guard. They are correctness fixes, and the sim shows no cost. Pins are
  now the way to fix a wrong meaning, and the QID guard makes a forgotten relabel fail loudly.
- A pruned or re-pinned v3 bundle must be rebuilt (`make bundle`) before it can serve the corrected meanings.
- Descriptions of some food items carry Wikidata maintenance notes ("use Q500 for the species"), and these reach the
  labeler prompts. They are left in for now. Strip them if the relabeled cells look odd.

## Follow-up: fitted C not promoted
Fitted C on the tuning split: P(probably | yes) = P(probably not | ·) = 0.001 and P(yes | no) = 0.001. The llama
player answers "probably" or "probably not" 0.0% of the time; qwen does so on 13% of cells and the Claude judge on 8.5%.
So the fit learns the simulator's vocabulary: it treats hedged answers as uninformative, and one stray human "yes"
divides the true entity's posterior by about 900. Its four pop rho 0 wins are the simulator agreeing with itself, and
under noise (rho > 0) it ties. **Decision:** keep the config C. Revisit only with human answers, or a simulator that
hedges.
