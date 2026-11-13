# akinate

Akinator-style Bayesian guesser over ~2k Wikidata entities (DS340). The design docs are in `planning/`.
`planning/00-architecture-overview.md` is the source of truth for notation, data contracts and tickets.

## Layout

| Path | What lives there | Tracked? |
|---|---|---|
| `planning/` | 00 overview, 01 corpus, 02 core (labels, θ, engine, eval, app). Tickets are `D-`/`L-`/`S-`/`E-`/`A-` | yes |
| `configs/` | All knobs and seeds (YAML). Code holds no tunable constants | yes |
| `src/aki/` | Library code, one subpackage per stage (`data`, `labeling`, `model`, `eval`, `app`) | yes |
| `tests/` | pytest, one `test_<module>.py` per module | yes |
| `data/` | **All** data artifacts: `raw/` (immutable downloads), `interim/`, `processed/`. See `data/README.md` | README only |
| `train/` | Model fitting runs (`train/runs/<date>-<slug>/`). See `train/README.md` | notes + configs |
| `experiments/` | Dated lab notebook: question, setup, result, decision. See `experiments/README.md` | yes |
| `reports/` | Generated summaries (data cards, eval reports). Never hand-edited | yes |

## Commands

```
make pilot   # 01 §8 pilot corpus -> data/processed/pilot/ + reports/pilot_data_card.md
make corpus  # 01 §3 full corpus -> data/processed/full/ + reports/data_card.md
make label   # LLM labels via Ollama on matt-pc (tunnel: ssh -N -L 11435:127.0.0.1:11434 matt-pc); label-b = simulator LLM
make theta   # calibration + theta.npy + reports/calibration.md
make player  # dense article-reading player answers (Ollama, hours) -> labels_player.parquet; needed by `sim: player`
make mine    # LLM question proposals for look-alike clusters, ranked by in-cluster EIG -> data/interim/mine/ (review by hand)
make eval    # simulated players -> reports/eval.md + train/runs/<date>-eval-<corpus>/
make bundle  # frozen serving bundle (theta + tuned knobs of one eval run) -> data/bundles/$(VERSION)/
make serve   # local game on :8080; make upload/deploy BUCKET=... ships it to Cloud Run
make test    # pytest
make lint    # ruff check + pyright --strict
make sast    # deadcode + semgrep (p/python, p/secrets, p/dockerfile; metrics off)
```

Set `UV_CACHE_DIR` to a writable directory if `~/.cache/uv` is sandboxed. The Makefile defaults it to `$TMPDIR/uv-cache`.

## Rules

- Contracts: Parquet schemas live in `src/aki/data/schema.py`. If you change one, update the 00 §5 table and bump `SCHEMA_VERSION`.
- Provenance: every processed Parquet carries `schema_version`, `config_hash` and `git_sha` metadata. Write through `schema.write`.
- Determinism: the cache key is the whitespace-normalized query, so query text must be order-stable. Sort any
  `unique()` before it feeds a `VALUES` block, because polars `unique()` order is random.
- Network: the Wikidata responses cache in `data/raw/wikidata/` makes rebuilds offline and about 1 s. Never commit `data/`.
- Open world: a missing Wikidata claim means *unknown*, never *false* (00 §1).
- Sensitive properties (01 §2) are rejected when templates load. Never turn them into questions.
- Style: dense expressions, comments of 2 lines or fewer, no `ruff format` (it un-densifies). Use `ponytail:` comments to mark deliberate shortcuts.
- After any run worth remembering, add or append an `experiments/` entry.
