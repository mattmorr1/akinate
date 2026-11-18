# Akinate: Validation Protocol

## Development and Evaluation Partitions

The existing entity split is 30% tuning and 70% test. The repeatedly inspected test entities now support development diagnostics; relabeling part of that set as a fresh test does not remove prior exposure.

1. Freeze the current corpus, ordered QIDs/question keys, label files, theta, configs, model versions, and source revision. Record hashes and artifact provenance in each run.
2. Use entity-grouped folds within the development pool to fit reliability, response channels, and hyperparameters. Fit transformations and calibration inside each fold. Never fit on the fold being scored.
3. Freeze the shortlist before collecting a new independent evaluation set: new human sessions, and preferably a reserved set of newly admitted entities with a documented acquisition policy. New human sessions on known entities test player generalization; unseen entities test a different claim. Report them separately.
4. For an entity-held-out calibration study, candidates may still have their fixed knowledge-base/label features in the closed-world candidate set; held-out answers cannot fit calibration or choose questions. State this explicitly rather than claiming zero-shot entity learning.
5. Save split manifests. Do not vary `eval.seed` merely to obtain new game randomness: the current code also uses it to create the entity split. Add separate split, target, and response seeds before repeated-seed studies.

## Paired Comparisons and Outcome Measures

Use the same targets, category responses, response model, budget, and guess limit across arms. The existing per-game RNG gives target/game pairing, but divergent policies consume draws differently; it does not guarantee identical noise for a shared question. For stricter comparisons, key response randomness by `(replicate, target QID, question key)` and category randomness separately. Keep a session-level seed for shared numeric uncertainty.

Primary endpoint: correct identification within three guesses under a fixed total question cap. Secondary endpoints:

- First-guess success and success by question 10, 20, and 30.
- Mean and p90 questions across **all** games, plus successful-game questions for continuity with current reports.
- Incorrect high-confidence guesses, target posterior/rank trajectories, and calibration of guess confidence.
- Macro success per entity, per-category success, sitelink strata, and proportion failing all repeated attempts.
- Response negative log-likelihood, Brier score, unknown/hedge frequency, and question answerability.
- Per-turn latency, labeling cost, and human abandonment where available.

The runner currently summarizes success and successful-game question counts; richer metrics require saving traces and identifiers. Use paired differences with 95% intervals; cluster bootstrap by target for repeated entity games and by participant for human games. Existing McNemar results are useful for paired binary outcomes, but repeated targets/participants are not independent observations. Predeclare a small primary contrast family and apply Holm correction to its significance tests; mark exploratory comparisons as exploratory.

Use 1,000 games per condition for an initial screen, then a uniform census with five attempts per development entity for the finalists. These are workload choices, not a power guarantee. Estimate required final sample size from pilot discordant-pair rates and participant/target clustering for a prespecified meaningful difference of three percentage points.
