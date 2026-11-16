# Functionality, capability, and corpus guessability audit

**Date:** 2026-11-15 · **Scope:** local source, processed corpus, saved evaluations, bundles, and available game logs.

## Question

What already works, what prevents the corpus from being guessed reliably, and which improvements should come first?

The largest opportunities are entity meaning, label quality, human answerability, and measurement. There are also
real separability gaps and a bundle evaluation bug to fix before expanding the corpus. A larger question bank or a
more complex label model alone will not address all of these.

## Setup

- Audited the existing working tree without changing application, model, config, or generated report files.
  Other work was appearing in the workspace during the audit, including a supervised stacker; that unfinished work
  is outside the measured baseline below.
- Frozen configuration: `train/runs/2026-11-15-eval-full-claude-prune/config.yaml`.
- Theta SHA-256: `53f26aa7a464f513ba352535df0cb388f79e46bf88de55ecc2e0a5d4d7a322bc`.
- Reproduced its archived popularity-target Full success rate exactly: **0.745** over 1,000 games.
- Added a separate diagnostic script, [2026-11-15-capability-audit.py](2026-11-15-capability-audit.py), and ran
  **five games for each of all 1,109 held-out entities**, per variant: 5,545 games per variant, 33,270 census games.
  Seeds 41000–41004; fixed tuned gamma 0, tau 0.8; category accuracy 0.9; 20 initial questions, three guesses,
  five extra questions per rejected guess. Alternatives reuse these knobs; they are sensitivity checks, not newly
  tuned competitors. The census weights every held-out entity equally.
- Detailed output: `data/interim/capability_audit/summary.json` and `entities.csv`. Source input hashes are in the JSON.
- Existing verification: **58 pytest tests pass**; `ruff check src tests` passes. Pyright on the tracked Python
  files with the repository interpreter reports zero errors. A full-tree check encountered unfinished stacker
  code added concurrently, so this is not a claim that all concurrent work passes type checking.

## Result: existing capabilities

| Area | What is implemented | Practical limit |
|---|---|---|
| Corpus | 1,585 entities: 700 people, 500 places, 385 things; all 385 requested thing names resolve; QIDs are unique | Resolution can choose the wrong meaning despite complete coverage |
| Question bank | 335 questions, 43 excluded, 292 retained; retained applicable counts: person 139, place 71, thing 84 | Text quality, label quality, and distinguishing power vary |
| Data pipeline | Cached Wikidata/article retrieval, fact extraction, class closure, schema metadata | Consumer code does not comprehensively enforce artifact alignment or freshness |
| Labels | Two local model profiles, article-reading player, sparse judge labels, label audit, question mining | Correlated annotators; little independent human evidence |
| Inference | Log-space Bayes updates, EIG selection, soft category evidence, five answers, three guesses | One global answer channel; correlated questions counted as independent evidence |
| Evaluation | Stratified entity split, paired runs, baselines, ablations, Wilson/bootstrap intervals | Simulator assumptions strongly affect scores; saved games lack per-target diagnostic summaries |
| Serving | Frozen bundles, stateless replay API, strict event validation, undo, throttling, idempotent finish logging | Client requests carry indices without a bundle version; no resume after refresh |
| Feedback | Known-target finish logs, cohort/model tags, local or Firestore storage | Free-text misses and incomplete games are lost; retraining is only planned |

## Result: measured guessability

| Census variant | Overall success | People | Places | Things |
|---|---:|---:|---:|---:|
| Current theta; hybrid player; numeric slip 0.1 | **73.4%** | 66.2% | 84.1% | 72.6% |
| Same, numeric slip removed | 75.0% | 68.6% | 85.7% | 72.6% |
| Same theta; article-only player, no added slip | **45.2%** | 29.8% | 45.6% | 72.6% |
| Raw label map; hybrid player; numeric slip 0.1 | 74.4% | 66.2% | 85.1% | 75.2% |
| Reliability refit without `llm_b`; hybrid player; numeric slip 0.1 | 72.2% | 65.8% | 82.4% | 70.4% |
| Current theta; numeric slip 0.1 plus global slip 0.1 | 65.3% | 58.3% | 77.3% | 62.5% |

The hybrid player replaces decidable numeric answers with Wikidata values; the article-only player retains its
original answers. Neither is a human benchmark. The 29.8-point difference measures sensitivity to this substitution,
not a proven human performance gap. Article-only numeric answers are known to contain errors.

In the first row, **237 / 1,109 entities (21.4%) failed all five games**: 126 people, 41 places, 70 things.
717 targets won all five. Five attempts are a triage signal, not proof an entity can never be guessed.
Failures include highly recognizable targets such as India, dog, Isaac Newton, George Washington, and Bill Gates.
The 1,000-game archived target lists cover only 649 unique popularity targets or 661 unique uniform targets, which
is why a census adds useful coverage beyond the existing average score.

## Findings and recommendations, in priority order

### 1. Repair entity meanings and protect their identities during rebuilds — high priority

Confirmed from local entity descriptions:

| Intended name/context | Stored QID | Stored meaning |
|---|---|---|
| seal, in the animal list | Q162919 | Document/authenticity seal |
| sparrow, in the bird list | Q2905466 | Missile |
| cabinet, in the furniture list | Q640506 | Government cabinet |
| lock, next to key | Q105731 | Waterway lock |
| glass, in the tableware list | Q11469 | Glass material |
| football, in sports equipment | Q1081491 | Family of sports |
| painting, among physical objects | Q11629 | Practice of painting |

The first four were already noted in the prior experiment log; this audit verifies them and extends the sense-review
queue. Fruit versus plant entries also need an explicit policy: peach and avocado descriptions identify plant
species and point to separate fruit items. Rocket currently resolves to an engine. These latter cases need a
chosen game meaning, rather than an assumption that any broadly related QID is acceptable.

Cause: [pilot.resolve](../src/aki/data/pilot.py) chooses the first candidate passing a broad thing/class check;
it has no animal/furniture/tableware expectation. English article title matches can themselves be ambiguous.

**Action:** pin reviewed QIDs; store intended sense, expected subtype, display description, and aliases in the
corpus specification; validate subtype compatibility at build time. Review all 385 things once. Keep ambiguity
explicit for terms such as football. Regenerate labels for corrected meanings.

**Companion requirement:** labels use dense `entity_id`, not QID. Reordering or replacing corpus rows can silently
attach old labels to new meanings. Bind every label artifact to an ordered QID/question-key manifest; reject stale
artifacts before fitting. A correct QID fix must invalidate the old labels even if its integer ID stays the same.

**Acceptance:** every requested thing has a reviewed sense; wrong-sense fixtures fail corpus validation; stale
labels fail validation instead of producing a new theta.

### 2. Correct geographic negative inference — high priority

`on_continent.absent_means_no` treats a different P30 value as a decisive negative. Buenos Aires and Chimborazo
have the broader value Q828 in the local facts, so **all five available continent questions receive hard no**,
including South America. The corpus also has five entities with multiple P30 values, including Turkey, Russia,
Kazakhstan, Istanbul, and Mount Elbrus.

Cause: [wikidata_labels](../src/aki/model/theta.py) checks exact QID equality and then applies the exclusive-family
rule. A broader region is not evidence against its subregions.

**Action:** normalize recognized geographic relations, preserve multiple supported continents, and emit negative
labels only for demonstrated disjoint regions. Derive missing geography from reviewed country relationships where
valid; broader or ambiguous evidence should remain unknown. Check numeric facts for ambiguity too: the code takes
medians across surviving values, and 12 entities have multiple birth-year values.

**Acceptance:** explicit regression examples for broad regions, transcontinental entities, and missing claims;
correct yes/unknown behavior for the two named failures.

### 3. Make the evaluation independently credible — high priority

`llm_b` and `player` both use llama3.1:8b and agree on **94.1% of shared firm cells**. Reliability treats them as
separate annotators, and the simulator model guard checks theta's direct sources but not reliability annotators.
The tuning/test entity split is real; this is model-family dependence, not direct use of held-out answer cells.

The deduplicated sensitivity check drops from 73.4% to 72.2% on this same simulator. That does not establish which
version is better for humans. Likewise the raw map's 74.4% is an experimental lead, not a promotion decision.

**Action:** group annotators by model family or give a family one total vote; reserve an independent model/human
set for evaluation. Report separate factual-oracle, article-only, and human conditions. Fit human answerability
and numeric uncertainty from observations instead of treating uniform random slip as the complete model of
not knowing a date or a city's population. Keep an untouched validation set for future model selection.

Only **11 local finished logs** were available, all from v1; five wins, six known targets, five unrevealed targets.
This is insufficient to estimate current-model human performance. Local files may be only an export subset;
no claim is made about the live Firestore collection.

**Acceptance:** simulator independence includes annotator lineage; each report names all oracle substitutions;
an initial 30+ current-bundle human games span the three categories, followed by enough games for useful
per-category conclusions. Thirty games alone will not resolve small model differences.

### 4. Fix frozen-bundle evaluation before using a pruned bundle as a reference — high priority

[eval.run](../src/aki/eval/run.py) loads a reference theta and prior but does not load/map its QIDs or question keys,
and uses the current emission matrix. A newly pruned bundle has 292 columns, while the player answer table still
has 335. **268 of the 292 compressed column positions map to a different original question.** At position 24,
the reference would ask “filmmaker” while the simulator would answer “biographer.”

This is a latent bug for references with a changed bank; existing local v1–v3 bundles retain all 335 questions.
It does not invalidate the frozen Full census in this audit.

**Action:** evaluate each reference using its own C, question-key mapping, entity-QID mapping, and category data;
define common-target coverage explicitly for unequal corpora. Hash and validate ordered entity/question content
in bundles, not only theta. Add a small reference fixture whose questions/entities are reordered and pruned.

All three local bundles still contain the 43 currently excluded questions. Changing model.yaml does not update
those bundles. Build and validate a new immutable bundle after fixes; deployment state was not inspected.

### 5. Turn corpus guessability into a per-entity release metric — high priority

An average success rate conceals persistent failures. The new `entities.csv` provides a starting repair queue.
Track first-guess success, within-three success, mean/p90 turns over all games, false confident guesses, target rank,
and fraction of targets above a chosen win-rate threshold. Report category and subtype breakdowns.

There are **27 entities sharing a binary answer fingerprint** with another entity after pruning. More strongly,
these groups have **exactly equal full soft-theta rows** over all retained questions:

- Lake Superior / Lake Erie / Lake Huron;
- Makalu / Cho Oyu;
- Dniester / Tisza.

Answers cannot change posterior odds within an exact-row group. The game can still enumerate candidates through
rejected guesses; it cannot identify a member from answers alone. Binary collisions are weaker evidence because
different soft probabilities can still distinguish candidates.

**Action:** use a per-target census in release checks, review high-popularity persistent failures first, and require
a reviewed separating feature for exact collision groups. Preserve an independent holdout when designing fixes;
the test set used here is now diagnostic data rather than a fresh benchmark.

### 6. Expand questions around observed confusions and human knowledge — next

The 385 things have **zero `source=wikidata` label cells** feeding theta. Although raw facts include material,
purpose, P31 and P279, no factual question templates currently apply to things. Their 84 applicable retained
questions depend on model/judge labels. Add reviewed positive type/material/use evidence; do not turn missing
properties into negative answers. Animal classification needs a deliberate taxonomy/common-name mapping.

The miner exists, but seeds random nearest-neighbor clusters and applies a global correlation cutoff. It is not
driven by observed lost games, and high global correlation does not preclude a useful rare distinction.

**Action:** mine candidate questions from actual confusion groups and posterior traces. Score marginal gain within
the affected group, human agreement/answerability, frequency of reaching that group, and reading burden. Allow
rare but decisive questions past the current support floors; use subtype eligibility and independent validation.
Deduplicate meanings, not only strings. Review a first batch of 20–40 questions before expanding broadly.

Promising candidate families, requiring label and wording review:

| Target group | Candidate distinctions |
|---|---|
| Clothing | Worn around the neck; covers the legs; typically has sleeves |
| Electronics | Primarily prints on paper; receives broadcast audio; primarily used for calls |
| Lakes | Entirely within one country; borders Canada and the US; common regional identity |
| Mountains | Commonly known as the tallest; country/region; distinctive shape or climbing identity |
| Rivers | Passes through a recognizable city; country; sea into which it flows |
| People | Best-known field, work, team, historical role, or achievement rather than incidental occupations |

“Can you eat it?”, “dangerous”, “soft”, and “found on a farm” need clearer intended meanings. For dog, the stored
player says edible and toy, but not farm animal; theta disagrees on several of these. Repairing theta to mimic every
player answer would encode simulator errors. Use human review to separate bad wording, bad labels, and bad player
answers. Do not let ontology facts such as incidental occupations automatically define typical-player answers.

### 7. Model human response uncertainty and correlated evidence — experiment after data repair

The engine uses one C for every question. It assigns the same unknown probability to true and false, so unknown
leaves the posterior unchanged. It also multiplies evidence from sibling date thresholds and related occupations
as if answers were conditionally independent. Repeated uncertain facts can create false confidence.

**Action:** first compare lightly regularized C by question family/category, keep updates and EIG on the same
channel, and evaluate held-out human likelihood plus game success. Consider a per-session player uncertainty
variable, likelihood tempering, or a latent numeric value shared across threshold questions. Preserve the existing
soft category recovery; the earlier hard category masks have documented losses.

Longer games are an available option, not a substitute for repair: the saved numeric-slip run increases popularity
success from 74.5% to 79.4% at initial t_max 30, with successful-game questions rising from 19.4 to 23.2.
The total possible budget becomes 40 after two rejections. An explicit quick/thorough mode could expose this
tradeoff honestly. Evaluate first-guess success and total effort before selecting its default.

### 8. Preserve missed-target feedback and make the client resilient — next

[index.html](../src/aki/app/static/index.html) converts a reveal to a QID only when it exactly matches the
description-qualified datalist string. Typing an ordinary name or any unsupported target becomes null. The API
rejects unknown QIDs and stores no free-text target, so those losses cannot become a corpus expansion queue.
No aliases or spelling normalization are modeled.

The client also pushes an event before awaiting the server and has no in-flight lock. Double clicks/key repeats
can submit the same question twice; a failed request leaves the mutated transcript in memory. Requests contain
no bundle version, so a new deployment can reinterpret old indices. Refresh discards progress.

**Action:** retain revealed text, normalized matched QID, match confidence, and an explicit unsupported-target flag.
Add fuzzy alias matching and support unambiguous label-only entry. Save the bundle version with the transcript;
detect version changes, persist a session locally, serialize submissions, and offer a retry that reuses the same
pending action. Track abandoned games separately from finished-game success. Add an optional debug view showing
leading candidates, confidence, selected-question value, and contradiction history for development sessions.

### 9. Grow breadth through a measured admission process — later

The current corpus is closed: it cannot guess absent entities. Fictional characters and named works/products are
not deliberate corpus categories. Sitelinks prioritize broad encyclopedia coverage, and `pageviews_365d` is entirely
null; this is not a measured current-audience popularity prior.

**Action:** use preserved misses and audience choices to select expansion batches. Admit each target with aliases,
a reviewed sense, enough reliable discriminating answers, and successful playthroughs against its nearest
neighbors. Evaluate the old corpus after every expansion: adding candidates can make existing targets harder.
Introduce fictional characters or media as explicit modes with their own questions rather than overloading person
or generic thing questions. An optional “my answer may not be listed” result can collect demand; a defensible
open-set detector would need a background model and held-out absent-target evaluation.

## Decision: suggested implementation sequence

1. **Correctness and measurement:** repair meaning/continent errors, enforce artifact identity, fix bundle reference
   mappings, retain the census and failure queue, and preserve revealed target text. Keep production knobs fixed
   while determining whether the repaired labels improve independent play.
2. **Human guessability:** collect a current-bundle human set, review high-impact ambiguous questions and popular
   persistent failures, add targeted separating questions and positive factual thing labels, and compare raw versus
   correlation-aware reliability on evidence independent of the simulator.
3. **Additional capability:** family-specific response models, resilient/resumable client, quick/thorough budgets,
   gated learning from known-target human games, then audience-driven corpus expansion.

Prioritize changes by **affected target coverage × probability the question is reached × evidence of human error**.
Use simulator gains to identify candidates for review, and independent human evidence to decide what to promote.

## Reproduce and limitations

```sh
.venv/bin/python -m pytest -q
.venv/bin/ruff check src tests
.venv/bin/python experiments/2026-11-15-capability-audit.py
```

The diagnostic script checks theta against the archived run and leaves processed/model artifacts untouched.
It requires the local gitignored corpus and label files. All measurements concern that frozen theta/config,
not the concurrently edited supervised stacker. No new model was deployed, external accounts queried, or human
performance improvement claimed. Browser timing issues are source-inspection findings, not browser-driven tests.
