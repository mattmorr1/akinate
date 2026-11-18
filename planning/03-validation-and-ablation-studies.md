# Validation and development studies for akinate

Date: 2026-11-18. Source reviewed: `f92d38dd722c9c426aa1cf9880797cb58a02d0cf`.
Status: proposed experiments, not new measured results. This document changes no runtime behavior.

## Recommendation

Prioritize three questions: does the model generalize beyond its simulator family, can uncertainty-aware questioning reduce effort, and can a small number of reviewed questions repair persistent confusions? Establish credible validation before adding model complexity. Keep the current Bayesian engine as the control.

## What the implementation already establishes

- `src/aki/model/engine.py` implements soft Bayesian updates, expected information gain (EIG), soft category evidence, a global five-answer emission matrix, and rejected-guess extensions.
- `configs/model.yaml` currently uses `llm` and `claude` as theta sources and `llm`, `llm_b`, `player`, and `claude` as reliability annotators. `llm_b` and the player share a model family in the documented setup. Removing a direct source alone does not establish evaluator independence.
- `src/aki/eval/run.py` already compares raw mapping, calibrated mapping, random questions, prior-only guesses, hard elimination, half-split selection, question pruning, fitted emissions, source removal, and question budgets. Reuse these controls.
- The tracked [evaluation](../reports/eval.md) reports Full success of 0.756 for popularity targets and 0.701 for uniform targets at rho 0.1. These are archived simulator results, not human performance or a rerun of this checkout. The report records a dirty source revision.
- [Supervised stackers](../experiments/2026-11-15-supervised-theta-stack.md) improved selected-cell calibration but lost game performance. Missing-not-at-random Wikidata supervision and biased judge-question selection matter; another classifier without new supervision is low priority.
- The [capability audit](../experiments/2026-11-15-capability-audit.md) found a large hybrid/article-only gap and persistent target failures. Its corpus, budgets, and theta differ from the latest report, so do not compare those numbers as a controlled experiment.
- Some historical bugs have been addressed: `eval.run.align` maps reference bundles by QID/question key, and reference loading uses the bundle's C when present. Treat old audit findings as hypotheses to recheck, not current defects.

## Validation protocol before model selection

### Separate development from final evaluation

The existing entity split is 30% tuning and 70% test. The repeatedly inspected test entities now support development diagnostics; relabeling part of that set as a fresh test does not remove prior exposure.

1. Freeze the current corpus, ordered QIDs/question keys, label files, theta, configs, model versions, and source revision. Record hashes and artifact provenance in each run.
2. Use entity-grouped folds within the development pool to fit reliability, response channels, and hyperparameters. Fit transformations and calibration inside each fold. Never fit on the fold being scored.
3. Freeze the shortlist before collecting a new independent evaluation set: new human sessions, and preferably a reserved set of newly admitted entities with a documented acquisition policy. New human sessions on known entities test player generalization; unseen entities test a different claim. Report them separately.
4. For an entity-held-out calibration study, candidates may still have their fixed knowledge-base/label features in the closed-world candidate set; held-out answers cannot fit calibration or choose questions. State this explicitly rather than claiming zero-shot entity learning.
5. Save split manifests. Do not vary `eval.seed` merely to obtain new game randomness: the current code also uses it to create the entity split. Add separate split, target, and response seeds before repeated-seed studies.

### Pair comparisons and measure the right units

Use the same targets, category responses, response model, budget, and guess limit across arms. The existing per-game RNG gives target/game pairing, but divergent policies consume draws differently; it does not guarantee identical noise for a shared question. For stricter comparisons, key response randomness by `(replicate, target QID, question key)` and category randomness separately. Keep a session-level seed for shared numeric uncertainty.

Primary endpoint: correct identification within three guesses under a fixed total question cap. Secondary endpoints:

- First-guess success and success by question 10, 20, and 30.
- Mean and p90 questions across **all** games, plus successful-game questions for continuity with current reports.
- Incorrect high-confidence guesses, target posterior/rank trajectories, and calibration of guess confidence.
- Macro success per entity, per-category success, sitelink strata, and proportion failing all repeated attempts.
- Response negative log-likelihood, Brier score, unknown/hedge frequency, and question answerability.
- Per-turn latency, labeling cost, and human abandonment where available.

The runner currently summarizes success and successful-game question counts; richer metrics require saving traces and identifiers. Do not claim these outputs already exist. Use paired differences with 95% intervals; cluster bootstrap by target for repeated entity games and by participant for human games. Existing McNemar results are useful for paired binary outcomes, but repeated targets/participants are not independent observations. Predeclare a small primary contrast family and apply Holm correction to its significance tests; mark exploratory comparisons as exploratory.

Use 1,000 games per condition for an initial screen, then a uniform census with five attempts per development entity for the finalists. These are workload choices, not a power guarantee. Estimate required final sample size from pilot discordant-pair rates and participant/target clustering for a prespecified meaningful difference (suggested: three percentage points).

## Priority ablations

“Existing” means supported by current code/configuration; “extension” means development is required. For component attribution, hold other knobs fixed. Separately report retuned competitors with the same development tuning budget.

| ID / priority | Controlled comparison | Hypothesis and interpretation | Implementation / availability |
|---|---|---|---|
| A1 / first | Current reliability vs removing `llm_b` vs removing both `llm_b` and `player`; keep direct sources `[llm, claude]` fixed. Add raw-map control. | Duplicate-family reliability evidence may favor the simulator. A result only on that same family is insufficient for promotion. | Existing annotator lists in `configs/model.yaml`; rebuild theta for each arm. Single removals can also use `eval.ablate_sources`; joint removal needs a config/refit. Family-weighted pooling is an extension. |
| A2 / first | Hybrid numeric player vs article-only, crossed with numeric slip 0 vs 0.1; same frozen theta. | Quantify dependence on factual numeric substitutions separately from injected noise. Neither player is ground truth about humans. | Existing `eval.player.wikidata_numeric` and `rho_kind.numeric`; retain identical global rho and targets. Do not refit theta or tune each cell for this sensitivity study. |
| A3 / first | Full vs raw map, crossed with judge labels present/absent. Remove judge from sources and annotators when absent. | Separate reliability gains from judge supervision; test whether simpler mapping is enough. | Current raw system plus source ablation cover much of this; raw-without-judge needs an explicit arm. `assemble` in `model/theta.py`; keep Wikidata rules and question bank fixed. |
| A4 / next | Configured global C vs fitted global C vs shrunk question-kind C. | Response-channel mismatch may explain failures more than theta quality. | Global fit exists through `engine.fit_emission`; kind-specific C requires changing `observe`, `h_theta`, and `info` consistently. Fit only development answers, then evaluate independent player/human answers. |
| A5 / next | EIG vs half-split vs random under identical total caps of 20 and 30; extensions disabled. | Determine whether EIG buys information efficiency rather than extra opportunities. | Existing policies; set `engine.extend: 0`. Current default budget 30 plus rejection extensions can permit 40 questions before the third guess. Report this separately from strict-cap comparisons. |
| A6 / next | Current bank vs audited exclusions restored vs selected new questions; compare equal-sized targeted and randomly selected reviewed additions. | Targeted distinctions should repair confusions more efficiently than indiscriminate bank growth. | All-questions control exists. Candidate labeling and added bank construction require work in `labeling/mine.py`, templates/manual questions, and corpus artifacts. Select targets/questions using development failures only. |
| A7 / next | Soft category evidence vs no category evidence; stress category accuracy 0.9, 0.7, and 1/3. | Test recovery when the player's category differs from the stored category. | Existing `engine.p_cat` and `eval.p_cat_sim`; use model `p_cat: 1/3` for uninformative three-category evidence. Avoid p_cat=1 because the implementation logs zero for other categories. |
| A8 / later | Stack trained on current selected gold vs new randomly sampled reviewed cells; weak-absence weight 0, 0.1, 0.3. | Better supervision sampling, not classifier capacity, may fix the earlier negative result. | Existing stack machinery and `theta.stack.w_absent`; new independently reviewed labels and fold-safe integration required. Report per-source and game metrics, not only aggregate gold-cell loss. |

For A1–A4, add an independent evaluator family and human holdout when available. The existing simulator guard compares direct source identifiers; extend the provenance audit to reliability annotators and model lineage. The `llm+llm_b` ensemble is a useful simulator-overlap diagnostic, not an independent benchmark winner.

## Promising model variations

### V1: Reliability-weighted question selection

Start with the current posterior update and rank questions by `EIG(q) - lambda * cost(q)`, with reading/answer effort measured on development participants. Compare lambda 0, 0.01, 0.05, and 0.1 nats per cost unit after defining one unit as median development answer time. Independently test a learned answerability penalty; do not combine both changes in the first experiment.

Hook: `engine.info/eig` and the selection in `eval.run.play`; propagate the policy to serving only after validation. Measure success at fixed effort, unknown rate, and time per successful identification. Current C already represents unknown responses, so an additional answerability penalty needs a distinct effort rationale rather than double-counting uncertainty. Keep the guess/stop criterion separate from a possibly negative penalized selection score.

### V2: Correlated-question control

Sibling birth-year, height, or area thresholds reuse one underlying fact. First test a simple family cooldown: after asking a question, suppress its siblings for the next two turns. Compare against an equal-size random suppression control to distinguish diversity from merely asking fewer questions. Group by underlying property and semantic family, not by broad kind alone.

Then test normalized likelihood flattening: for each entity and question, replace the five-answer likelihood vector L with `L^beta / sum(L^beta)`, beta in {0.5, 0.75, 1}. Recompute EIG and updates from that same normalized channel. This is an approximation to dependence, not a full joint model. A more principled later model samples a latent numeric estimate once per player/session and answers all sibling thresholds from it.

Hooks: `model/engine.py`, `eval/sim.py`, and `eval/run.py`. Outcomes: false confidence, contradictions among threshold answers, first-guess success, and performance with a fixed cap. Keep a family-cooldown arm separate from flattening before a 2x2 interaction test.

### V3: Small, failure-driven question expansion

Mine 20–40 candidate questions from development confusion pairs and exact soft-theta collisions. Have reviewers check intended entity senses, label correctness, and whether typical players know the answer. Admit an initial 10–20 questions, not a wholesale expansion.

Examples worth reviewing: clothing location/use, electronics' primary function, lake country/border distinctions, recognizable mountain regions, and a person's best-known work or role. These are proposals, not guaranteed separators for the current artifact. Recompute current collision groups first; historical groups may have changed.

Compare targeted additions to an equal number of reviewed generic additions, with matched labeling effort and eligibility rules. Report improvements on the targeted development groups and on independent targets; check regressions elsewhere. Keep missing Wikidata facts unknown. Use positive factual thing labels only where reviewed taxonomy/material/use mappings support them.

### V4: Question-kind response models with shrinkage

Estimate C per numeric/manual/factual kind with shrinkage toward the global matrix. Try pseudo-count strengths 10, 50, and 200; fall back to global C for sparse kinds. Use observed five-option answers rather than hardening probability/unknown responses. Fit on human development sessions if sufficient; simulator-only fits remain simulator-specific.

The existing fitted global C nearly eliminates some hedge-answer columns on the dense player. That can reward simulator vocabulary while worsening human answers. Require held-out human response likelihood and game outcomes before shipping kind-specific or fitted C. Apply the same channel in EIG, posterior updates, bundle serialization, and serving replay.

### V5: Simple model and budget options

Compare raw map + judge with current reliability before adding more learned components. Retune both on development data with equal search budgets. For product modes, assess a strict 20-question quick game and a strict 30-question thorough game; keep three guesses in both. Present success–effort curves rather than claiming the longer mode is a better inference method. Earlier decaying-threshold studies did not isolate a benefit beyond budget, so another stopping heuristic is lower priority.

## Human validation plan

Start with 30–60 pilot games spread across people, places, and things to identify confusing wording and estimate variance. This is a usability pilot, not evidence of a small performance gain. Record intended target/QID, bundle version, question/answer timestamps, rejected guesses, finish/abandon status, and whether a target was outside the corpus.

For the confirmatory comparison, randomly assign participants to baseline or one frozen finalist, stratifying assigned targets by category and popularity. If participants play both systems, counterbalance order and use different targets to reduce recall; analyze participant clustering. Include both assigned-target games for comparability and separately reported freely chosen targets for realistic coverage. An unsupported target is a coverage failure, not a recoverable closed-world inference failure.

Freeze the final comparison before seeing its outcomes. Distinguish factual correctness from what participants know: audit ambiguous responses without silently replacing them with Wikidata. Use a separate random entity/question sample for label quality, with double review and adjudication on a subset; historical judge labels selected from broken questions are not representative ground truth.

## Practical execution sequence

1. **Recover reproducible inputs.** A Git clone does not contain the gitignored corpus, label matrices, theta, or served bundles. Obtain the matching artifacts or rebuild with the documented pipeline/Ollama setup. Do not invent results when those inputs are absent.
2. **Run existing controls.** A1–A3 and strict-cap A5 give the highest-value first batch. Fix a single development split and freeze baseline knobs for ablations. Avoid the entire Cartesian product; screen at rho 0.1, then evaluate finalists at 0, 0.1, and 0.2 under both target distributions.
3. **Improve measurement.** Save target-level/turn-level records, separate RNG seeds, and implement all-game effort metrics. Keep a uniform development census and a documented repair queue.
4. **Build one variation at a time.** Prefer V3 or V1 first; V4 needs independent response data. Follow with V2 if traces confirm correlated-question failures. Revisit V5's simple theta competitor throughout.
5. **Freeze and confirm.** Run the independent human study on the baseline and one finalist. Bundle and deployment work belongs to a later implementation task.

### Existing command pattern and caveats

The current runner reads the repository's `configs/model.yaml` and `configs/eval.yaml`; it does not accept arbitrary config paths. Prepare and record one resolved config pair per experiment before running:

```sh
uv sync
make theta
make eval SLUG=independence-no-simulator-annotators
```

`make theta` is necessary when theta sources, reliability, or its fitting split change; it regenerates processed artifacts and the calibration report. It is not needed for a frozen-theta simulator sensitivity change. Archive each variant's theta before running the next refit. Use a unique slug for every arm because same-date repeated slugs overwrite outputs.

Set `eval.reference: null` if the reference bundle is unavailable, and `eval.ensemble: null` if its label artifacts are unavailable or the overlap diagnostic is out of scope. Set `eval.stack: []` for the initial studies. Keep `Full` in `eval.systems`, since paired comparisons index it. System filtering happens after loading/building several systems, so excluding a name alone does not remove its artifact dependencies. The runner rewrites `reports/eval.md`; preserve per-run results rather than relying on that latest-report file.

### Run record and decision rule

For every executed study save: hypothesis; primary contrast; resolved configs; source SHA and dirty diff if any; ordered entity/question hashes; label/theta hashes; split/seed manifests; simulator and annotator lineage; target-level results; runtime; and limitations. Follow the dated notebook convention in `experiments/` and keep generated reports machine-produced.

Suggested development gate: at least +3 percentage points success with no meaningful category regression, **or** at least two fewer mean questions across all games with success no more than two points worse. These are proposed practical thresholds to agree before testing, not claims of statistical power. On the final independent study, require the relevant paired/clustered uncertainty interval to support the chosen improvement or noninferiority margin; otherwise call the result inconclusive. Review latency, effort, calibration, and coverage before promotion. A simulator-only win stays an experimental candidate.

## Scope of this contribution

This file is an implementation-specific research plan. No new experiments were run, models trained, generated reports edited, or production changes made. Existing results are cited as motivation; all proposed gains require measurement.
