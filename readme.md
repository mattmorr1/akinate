# akinate

An Akinator-style guesser for DS340. It keeps a Bayesian belief over ~1,600 famous people, places and things, asks
the question with the highest expected information gain, and treats LLM labels as noisy annotators that are
reconciled with Wikidata.

## How it works

| Stage | Command | Produces |
|---|---|---|
| Corpus | `make corpus` | Entities, Wikidata facts and template questions (`data/processed/full/`) |
| Labels | `make label`, `make adjudicate` | LLM and judge answers per (entity, question) |
| Theta | `make theta` | `theta.npy` = P(yes \| entity, question): Wikidata where it decides, else a Dawid-Skene posterior over labelers |
| Eval | `make player`, `make eval` | Simulated games against an article-reading LLM player, `reports/eval.md` |
| Serve | `make bundle serve` | A frozen bundle and a stateless FastAPI game on :8080 |

At game time a turn is one Bayes update and one EIG argmax over the theta table, O(N·M), about 1 ms per step.

Current results (v4 bundle, 1,000 paired test games, 30 questions plus 5 per wrong guess, 3 guesses):

| Targets | Answer noise rho | Success | Random-question baseline |
|---|---|---|---|
| popularity-weighted | 0.0 | 0.792 | 0.142 |
| popularity-weighted | 0.1 | 0.725 | 0.116 |
| uniform | 0.0 | 0.763 | 0.118 |

These are simulator numbers from `train/runs/2026-11-25-eval-full-crn`. `planning/03` explains why they are development
diagnostics, not an independent test; its ablations run as `make eval STUDY=configs/studies/<arm>.yaml`.

## Setup

```
uv sync
make pilot   # 100-entity pilot corpus; the first run queries Wikidata, reruns are offline from the cache
make test lint
```

Labeling and the player need Ollama on a GPU host (see `configs/labeling.yaml` for the SSH tunnel).

- Design, contracts and tickets: [`planning/`](planning/00-architecture-overview.md)
- Conventions and every `make` target: [`CLAUDE.md`](CLAUDE.md)
- Experiment log: [`experiments/`](experiments/README.md); data layout: [`data/README.md`](data/README.md)
