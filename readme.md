# akinate

An Akinator-style guesser for DS340 project. It keeps a Bayesian belief over approx. 1,600 famous people, places and things, asks
the question with the highest expected information gain, and treats LLM labels as noisy annotators that are
reconciled with Wikidata. Finished games are logged (a "take a card" mode for evaluation, free play for coverage) so
the model can be refit from human play once enough games exist.

**makefile housekeeping:**

| Stage | Command | Produces |
|---|---|---|
| Corpus | `make corpus` | Entities, Wikidata facts and template questions (`data/processed/full/`) |
| Labels | `make label`, `make adjudicate` | LLM and judge answers per (entity, question) |
| Theta | `make theta` | `theta.npy` = P(yes \| entity, question): Wikidata where it decides, else a Dawid-Skene posterior over labelers |
| Eval | `make player`, `make eval` | Simulated games against an article-reading LLM player, `reports/eval.md` |
| Serve | `make bundle serve` | A frozen bundle and a stateless FastAPI game on :8080 |

At game time a turn is one Bayes update and one EIG argmax over the theta table, O(N·M), about 1 ms per step.

Current results (v6 bundle, `train/runs/2026-11-29-eval-full-v5-cand`: 1,000 paired test games against a granite3.3:8b
article-reading player, a model family outside every labeler; 30 questions plus 5 per wrong guess, 3 guesses):

| Targets | Answer noise rho | Success | Random-question baseline |
|---|---|---|---|
| popularity-weighted | 0.0 | 0.790 | 0.154 |
| popularity-weighted | 0.1 | 0.727 | 0.130 |
| uniform | 0.0 | 0.779 | 0.118 |


## Setup

```
uv sync
make pilot   # 100-entity pilot corpus; the first run queries Wikidata, reruns are offline from the cache
make test lint
```

Labeling and the player need Ollama on a GPU host (see `configs/labeling.yaml` for the SSH tunnel).
- Experiment log: [`experiments/`](experiments/README.md); data layout: [`data/README.md`](data/README.md)
