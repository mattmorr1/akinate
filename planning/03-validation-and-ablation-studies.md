# Akinate: Model Variations and Ablation Study Design

## Research Objectives

The study evaluates how annotator independence, response uncertainty, question selection, and supervision affect identification accuracy and interaction cost in Akinate. The existing Bayesian engine serves as the baseline. The experimental design distinguishes component ablations from alternative models and separates simulator validation from human evaluation.

## Implementation and Prior Findings

- `src/aki/model/engine.py` implements soft Bayesian updates, expected information gain (EIG), soft category evidence, a global five-answer emission matrix, and rejected-guess extensions.
- `configs/model.yaml` currently uses `llm` and `claude` as theta sources and `llm`, `llm_b`, `player`, and `claude` as reliability annotators. `llm_b` and the player share a model family in the documented setup. Removing a direct source alone does not establish evaluator independence.
- `src/aki/eval/run.py` already compares raw mapping, calibrated mapping, random questions, prior-only guesses, hard elimination, half-split selection, question pruning, fitted emissions, source removal, and question budgets. These systems provide the experimental controls.
- The tracked [evaluation](../reports/eval.md) reports Full success of 0.756 for popularity targets and 0.701 for uniform targets at rho 0.1. These archived simulator results establish context; comparisons in this study require a common frozen configuration.
- [Supervised stackers](../experiments/2026-11-15-supervised-theta-stack.md) improved selected-cell calibration but lost game performance. This motivates an explicit supervision-sampling ablation.
- The [capability audit](../experiments/2026-11-15-capability-audit.md) found a large hybrid/article-only gap and persistent target failures. Differences in corpus, budgets, and theta prevent direct controlled comparison with the latest report.
- Reference-bundle evaluation uses `eval.run.align` to map QIDs and question keys and loads the bundle’s emission matrix when available.

## Validation Protocol

### Development and Evaluation Partitions

The existing entity split is 30% tuning and 70% test. The repeatedly inspected test entities now support development diagnostics; relabeling part of that set as a fresh test does not remove prior exposure.

1. Freeze the current corpus, ordered QIDs/question keys, label files, theta, configs, model versions, and source revision. Record hashes and artifact provenance in each run.
2. Use entity-grouped folds within the development pool to fit reliability, response channels, and hyperparameters. Fit transformations and calibration inside each fold. Never fit on the fold being scored.
3. Freeze the shortlist before collecting a new independent evaluation set: new human sessions, and preferably a reserved set of newly admitted entities with a documented acquisition policy. New human sessions on known entities test player generalization; unseen entities test a different claim. Report them separately.
4. For an entity-held-out calibration study, candidates may still have their fixed knowledge-base/label features in the closed-world candidate set; held-out answers cannot fit calibration or choose questions. State this explicitly rather than claiming zero-shot entity learning.
5. Save split manifests. Do not vary `eval.seed` merely to obtain new game randomness: the current code also uses it to create the entity split. Add separate split, target, and response seeds before repeated-seed studies.

### Paired Comparisons and Outcome Measures

Use the same targets, category responses, response model, budget, and guess limit across arms. The existing per-game RNG gives target/game pairing, but divergent policies consume draws differently; it does not guarantee identical noise for a shared question. For stricter comparisons, key response randomness by `(replicate, target QID, question key)` and category randomness separately. Keep a session-level seed for shared numeric uncertainty.

Primary endpoint: correct identification within three guesses under a fixed total question cap. Secondary endpoints:

- First-guess success and success by question 10, 20, and 30.
- Mean and p90 questions across **all** games, plus successful-game questions for continuity with current reports.
- Incorrect high-confidence guesses, target posterior/rank trajectories, and calibration of guess confidence.
- Macro success per entity, per-category success, sitelink strata, and proportion failing all repeated attempts.
- Response negative log-likelihood, Brier score, unknown/hedge frequency, and question answerability.
- Per-turn latency, labeling cost, and human abandonment where available.

The runner saves per-game traces (asked questions, answers, target rank per turn, guesses and their confidence) and reports the secondary endpoints above except calibration, response likelihood, latency and the human measures. Use paired differences with 95% intervals; cluster bootstrap by target for repeated entity games and by participant for human games. Existing McNemar results are useful for paired binary outcomes, but repeated targets/participants are not independent observations. Predeclare a small primary contrast family and apply Holm correction to its significance tests; mark exploratory comparisons as exploratory.

Use 1,000 games per condition for an initial screen, then a uniform census with five attempts per development entity for the finalists. These are workload choices, not a power guarantee. Estimate required final sample size from pilot discordant-pair rates and participant/target clustering for a prespecified meaningful difference of three percentage points.

## Ablation Studies

“Existing” means supported by current code/configuration; “extension” means development is required. Component ablations hold all other parameters fixed. Retuned model comparisons use equal development tuning budgets and are reported separately.

| ID | Controlled comparison | Hypothesis and interpretation | Implementation / availability |
|---|---|---|---|
| A1 | Current reliability vs removing `llm_b` vs removing both `llm_b` and `player`; keep direct sources `[llm, claude]` fixed. Add raw-map control. | Duplicate-family reliability evidence may favor the simulator. A result only on that same family is insufficient for promotion. | Existing annotator lists in `configs/model.yaml`; rebuild theta for each arm. Arms are `eval.theta_variants` (`drop_annotators`), refit in memory: `configs/studies/a1-independence.yaml`. Family-weighted pooling is an extension. |
| A2 | Hybrid numeric player vs article-only, crossed with numeric slip 0 vs 0.1; same frozen theta. | Quantify dependence on factual numeric substitutions separately from injected noise. Neither player is ground truth about humans. | Existing `eval.player.wikidata_numeric` and `rho_kind.numeric`; retain identical global rho and targets. Do not refit theta or tune each cell for this sensitivity study. |
| A3 | Full vs raw map, crossed with judge labels present/absent. Remove judge from sources and annotators when absent. | Separate reliability gains from judge supervision; test whether simpler mapping is enough. | Current raw system plus source ablation cover much of this; raw-without-judge needs an explicit arm. `assemble` in `model/theta.py`; keep Wikidata rules and question bank fixed. |
| A4 | Configured global C vs fitted global C vs shrunk question-kind C. | Response-channel mismatch may explain failures more than theta quality. | Global fit exists through `engine.fit_emission`; kind-specific C requires changing `observe`, `h_theta`, and `info` consistently. Fit only development answers, then evaluate independent player/human answers. |
| A5 | EIG vs half-split vs random under identical total caps of 20 and 30; extensions disabled. | Determine whether EIG buys information efficiency rather than extra opportunities. | Existing policies; set `engine.extend: 0`. Current default budget 30 plus rejection extensions can permit 40 questions before the third guess. Report this separately from strict-cap comparisons. |
| A6 | Current bank vs audited exclusions restored vs selected new questions; compare equal-sized targeted and randomly selected reviewed additions. | Targeted distinctions should repair confusions more efficiently than indiscriminate bank growth. | All-questions control exists. Candidate labeling and added bank construction require work in `labeling/mine.py`, templates/manual questions, and corpus artifacts. Select targets/questions using development failures only. |
| A7 | Soft category evidence vs no category evidence; stress category accuracy 0.9, 0.7, and 1/3. | Test recovery when the player's category differs from the stored category. | Existing `engine.p_cat` and `eval.p_cat_sim`; use model `p_cat: 1/3` for uninformative three-category evidence. Avoid p_cat=1 because the implementation logs zero for other categories. |
| A8 | Stack trained on current selected gold vs new randomly sampled reviewed cells; weak-absence weight 0, 0.1, 0.3. | Better supervision sampling, not classifier capacity, may fix the earlier negative result. | Existing stack machinery and `theta.stack.w_absent`; new independently reviewed labels and fold-safe integration required. Report per-source and game metrics, not only aggregate gold-cell loss. |

For A1–A4, add an independent evaluator family and human holdout when available. The existing simulator guard compares direct source identifiers; extend the provenance audit to reliability annotators and model lineage. The `llm+llm_b` ensemble is a useful simulator-overlap diagnostic, not an independent benchmark winner.

## Model Variations

### V1: Cost-Aware Question Selection

Start with the current posterior update and rank questions by `EIG(q) - lambda * cost(q)`, with reading/answer effort measured on development participants. Compare lambda 0, 0.01, 0.05, and 0.1 nats per cost unit after defining one unit as median development answer time. Independently test a learned answerability penalty; do not combine both changes in the first experiment.

Implementation: `engine.info/eig` and the selection in `eval.run.play`; propagate the policy to serving only after validation. Measure success at fixed effort, unknown rate, and time per successful identification. Current C already represents unknown responses, so an additional answerability penalty needs a distinct effort rationale rather than double-counting uncertainty. Keep the guess/stop criterion separate from a possibly negative penalized selection score.

### V2: Correlated-question control

Sibling birth-year, height, or area thresholds reuse one underlying fact. First test a simple family cooldown: after asking a question, suppress its siblings for the next two turns. Compare against an equal-size random suppression control to distinguish diversity from merely asking fewer questions. Group by underlying property and semantic family, not by broad kind alone.

Then test normalized likelihood flattening: for each entity and question, replace the five-answer likelihood vector L with `L^beta / sum(L^beta)`, beta in {0.5, 0.75, 1}. Recompute EIG and updates from that same normalized channel. This is an approximation to dependence, not a full joint model. A more principled later model samples a latent numeric estimate once per player/session and answers all sibling thresholds from it.

Implementation: `model/engine.py`, `eval/sim.py`, and `eval/run.py`. Outcomes: false confidence, contradictions among threshold answers, first-guess success, and performance with a fixed cap. Keep a family-cooldown arm separate from flattening before a 2x2 interaction test.

### V3: Small, failure-driven question expansion

Mine 20–40 candidate questions from development confusion pairs and exact soft-theta collisions. Have reviewers check intended entity senses, label correctness, and whether typical players know the answer. Admit an initial 10–20 questions, not a wholesale expansion.

Candidate question families include clothing location/use, electronics' primary function, lake country/border distinctions, recognizable mountain regions, and a person's best-known work or role. Candidate selection is based on collision groups recomputed from the frozen current artifacts.

Compare targeted additions to an equal number of reviewed generic additions, with matched labeling effort and eligibility rules. Report improvements on the targeted development groups and on independent targets; check regressions elsewhere. Keep missing Wikidata facts unknown. Use positive factual thing labels only where reviewed taxonomy/material/use mappings support them.

### V4: Question-kind response models with shrinkage

Estimate C per numeric/manual/factual kind with shrinkage toward the global matrix. Try pseudo-count strengths 10, 50, and 200; fall back to global C for sparse kinds. Use observed five-option answers rather than hardening probability/unknown responses. Fit on human development sessions if sufficient; simulator-only fits remain simulator-specific.

The existing fitted global C nearly eliminates some hedge-answer columns on the dense player. That can reward simulator vocabulary while worsening human answers. Model selection uses held-out human response likelihood and game outcomes. Apply the same channel in EIG, posterior updates, bundle serialization, and serving replay.

### V5: Simple model and budget options

Compare raw map + judge with current reliability before adding more learned components. Retune both on development data with equal search budgets. For product modes, assess a strict 20-question quick game and a strict 30-question thorough game; keep three guesses in both. Present success–effort curves rather than claiming the longer mode is a better inference method. This comparison controls for the budget confound identified in the earlier stopping-rule experiments.

## Human Validation

Start with 30–60 pilot games spread across people, places, and things to identify confusing wording and estimate variance. This is a usability pilot, not evidence of a small performance gain. Record intended target/QID, bundle version, question/answer timestamps, rejected guesses, finish/abandon status, and whether a target was outside the corpus.

For the confirmatory comparison, randomly assign participants to baseline or one frozen finalist, stratifying assigned targets by category and popularity. If participants play both systems, counterbalance order and use different targets to reduce recall; analyze participant clustering. Include both assigned-target games for comparability and separately reported freely chosen targets for realistic coverage. An unsupported target is a coverage failure, not a recoverable closed-world inference failure.

Freeze the final comparison before seeing its outcomes. Distinguish factual correctness from what participants know: audit ambiguous responses without silently replacing them with Wikidata. Use a separate random entity/question sample for label quality, with double review and adjudication on a subset; historical judge labels selected from broken questions are not representative ground truth.

## Experimental Execution

The experiments use a frozen corpus, label matrices, theta, and reference bundles with recorded provenance. These artifacts are stored separately from Git and are obtained from the matching pipeline run or regenerated through the documented data and labeling pipeline.

The initial screen evaluates A1–A3 and A5 at rho 0.1 with fixed baseline parameters. Finalist configurations are evaluated at rho values 0, 0.1, and 0.2 under both uniform and popularity-weighted target sampling. Each model variation is evaluated separately before interaction studies. The independent human comparison uses one frozen finalist and the baseline.

### Configuration and Commands

Each arm is a study overlay in `configs/studies/` whose `model:`/`eval:` sections deep-merge over `configs/`; the run records the resolved pair:

```sh
uv sync
make eval STUDY=configs/studies/a1-independence.yaml     # run dir slug defaults to the study's file name
make compare A=train/runs/<date>-eval-full-a2-hybrid-slip B=train/runs/<date>-eval-full-a2-article-slip
```

Theta arms are `eval.theta_variants`, rebuilt in memory, so `make theta` and archiving theta between arms are not needed; a study may not change `model.theta` (Full is always the built `theta.npy`). Same-date runs of the same study overwrite each other.

Set `eval.reference: null` if the reference bundle is unavailable, and `eval.ensemble: null` if its label artifacts are unavailable or the overlap diagnostic is out of scope. Set `eval.stack: []` for the initial studies. Keep `Full` in `eval.systems`, since paired comparisons index it. Theta variants, the ensemble and stack systems left out of `eval.systems` are not built and need no artifacts; the reference bundle still loads unless `reference: null`. The runner rewrites `reports/eval.md`; preserve per-run results rather than relying on that latest-report file.

### Reproducibility and Selection Criteria

For every executed study save: hypothesis; primary contrast; resolved configs; source SHA and dirty diff if any; ordered entity/question hashes; label/theta hashes; split/seed manifests; simulator and annotator lineage; target-level results; runtime; and limitations. Follow the dated notebook convention in `experiments/` and keep generated reports machine-produced.

The prespecified practical improvement criterion is an increase of at least three percentage points in identification success, or a reduction of at least two mean questions across all games with success no more than two percentage points below baseline. Per-category success, latency, calibration, and target coverage are reported alongside the primary comparison.

The independent evaluation uses confidence intervals for the corresponding improvement or noninferiority margin. Results whose intervals do not support the stated criterion are classified as inconclusive. Simulator improvements and human improvements are reported separately.

## Adoption Status

What the repository implements as of the `ablation/validation-protocol` branch. "Config" means a study overlay runs it with no code change; "blocked" means it needs data that does not exist yet, and it is not stubbed in code.

| Item | Status | Where |
|---|---|---|
| Separate split, target and response seeds | Implemented | `eval.seed` (split, also the reliability fit), `eval.seeds.target`, `eval.seeds.response` |
| Response noise keyed by (seed, attempt, target, question); separate category and policy streams | Implemented | `eval.run.draws`: 3 uniforms per question plus a category row; random-policy draws are a second stream |
| Uniform census, k attempts per test entity | Config | `eval.census: 5` |
| Frozen knobs for sensitivity studies | Config | `eval.fixed: {gamma, tau_guess}` |
| Traces and secondary endpoints | Implemented | `artifacts/traces.parquet`; first-guess, success@10/20/30, all-game mean and p90 questions, wrong confident guesses, macro per-entity, all-attempts-failed, per-category |
| Target-clustered paired CIs, sign-flip p, Holm on a declared family | Implemented | `eval.stats`; `eval.primary` declares the family, every other difference is exploratory |
| Run-vs-run paired comparison | Implemented | `make compare A=... B=...` |
| Split manifest, label/question/theta hashes, study path | Implemented | `split.json` and provenance in each run dir |
| Simulator-lineage flag over sources and reliability annotators | Implemented | `shares_sim_model` column; the direct-source guard still refuses theta built on the simulator's model |
| Config overlays | Implemented | `make eval STUDY=configs/studies/<x>.yaml` |
| A1 annotator independence | Config | `a1-independence.yaml` |
| A2 hybrid vs article player x numeric slip | Config | `a2-{hybrid,article}-{slip,noslip}.yaml`, then `make compare` |
| A3 reliability x judge labels | Config | `a3-reliability-judge.yaml` |
| A4 kind-specific C | Extension | Global fitted C exists (`Full, fitted C`); per-kind C needs `observe`, `h_theta` and `info` changes |
| A5 policies under strict caps | Config | `a5-cap20.yaml`, `a5-cap30.yaml` (`extend: 0`) |
| A6 bank changes | Blocked | Needs reviewed candidate questions and their labels |
| A7 category evidence | Config | `a7-sim{09,07,033}.yaml`; model `p_cat` must lie in [1/3, 1), and values within 1e-3 of 1/3 snap to it |
| A8 supervision sampling | Blocked | Needs newly sampled, independently reviewed cells; `stack.py` is kept for it |
| V1-V5, human validation, independent evaluator family | Blocked or extension | Need human sessions, effort measurements, or a second simulator family |
| Response NLL/Brier, guess-confidence calibration, latency | Not yet | Traces hold the inputs (answers, conf) |
