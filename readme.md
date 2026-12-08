# akinate

Akinator-style 20 questions guesser for DS340 project. It keeps a Bayesian belief over approx. 1,600 famous people, places and things, asks
the question with the highest expected information gain, and treats LLM labels as noisy annotators that are
reconciled with Wikidata.

**makefile housekeeping:**

| Stage | Command | Produces |
|---|---|---|
| Corpus | `make corpus` | Entities, Wikidata facts and template questions (`data/processed/full/`) |
| Labels | `make label`, `make adjudicate` | LLM and judge answers per (entity, question) |
| Theta | `make theta` | `theta.npy` = P(yes \| entity, question): Wikidata where it decides, else a Dawid-Skene posterior over labelers |
| Eval | `make player`, `make eval` | Simulated games against an article-reading LLM player, `reports/eval.md` |
| Serve | `make bundle serve` | A frozen bundle and a stateless FastAPI game on :8080 |

At game time a turn is one Bayes update and one EIG argmax over the theta table, O(N·M), about 1 ms per step.

## Current results

Paper canonical arm, `train/runs/2026-12-06-eval-full-paper-canonical-r{1..5}` (clean tree `778776f`, pins verified,
serving bundle v6). Mean of 5 replicates of 1,000+ paired test games each, with min-max in brackets. The player is
granite3.3:8b reading the enwiki article, a model family that no labeler uses. Budget: 30 questions plus 5 per wrong
guess, and 3 guesses.

| Targets | Answer noise rho | Success | Random-question baseline |
|---|---|---|---|
| popularity-weighted | 0.0 | 0.797 [0.785, 0.816] | 0.164 |
| popularity-weighted | 0.1 | 0.739 [0.715, 0.755] | 0.131 |
| uniform | 0.0 | 0.785 [0.778, 0.794] | 0.154 |

## Setup

```
uv sync
make pilot   # 100-entity pilot corpus; the first run queries Wikidata, reruns are offline from the cache
make test lint
```

## Reproducing

Commands are grouped by what they need. Inputs come from the `data-v1` GitHub release: corpus tables, all label
parquets, `theta.npy`, the judge CSV, and serving bundles v4 and v6.

```
make data    # download data-v1 into data/, checksum-verified
make pins    # every corpus file, theta and bundle matches configs/canonical.yaml (needs a clean tree)
```

| Goal | Commands | Needs |
|---|---|---|
| Play the game | `make data serve` | the release |
| Rebuild theta | `make theta` | the release |
| Paper eval | `make paper-eval`, then `AKI_RUN_DATE=<run date> make paper-reduce` | the release, hours of CPU |
| Rebuild the corpus | `make corpus` | live Wikidata; the result drifts from the release as Wikidata changes |
| Relabel / player sim | `make label label-b player` | Ollama with the models and weight digests in `configs/canonical.yaml` (`ollama:`); point `AKI_OLLAMA_HOST` at it |
| Judge labels | `make adjudicate` | the release's `data/interim/adjudicate/claude_2026-11-15.csv`; these answers were produced once by claude-opus-5-5 and are not regenerated |

What does not rebuild exactly:
- LLM labels: sampling and Ollama builds vary, so a relabel gives new digests and fails `make pins`.
- `make theta` reproduces `theta_sha256`. It also rewrites `labels_wikidata.parquet`, whose rows are identical but
  whose `git_sha` metadata changes, so `make pins` reports drift. Run `make data` again to restore the file.
- The Wikidata and enwiki caches are not released, so `make corpus` and `make articles` fetch live data.

*note: a data labeling and acquisition pipeline was made using claude code, but I built the web app + model myself. 
- Experiment log: [`experiments/`](experiments/README.md); data layout: [`data/README.md`](data/README.md)
