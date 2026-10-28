# akinate

Akinator-style Bayesian guesser over ~2k Wikidata entities (DS340). The design docs are in `planning/`.
`planning/00-architecture-overview.md` is the source of truth for notation, data contracts and tickets.

## Layout

| Path | What lives there | Tracked? |
|---|---|---|
| `planning/` | PRDs 00 to 06. Tickets are `D-`/`L-`/`S-`/`Q-`/`E-`/`A-` | yes |
| `configs/` | All knobs and seeds (YAML). Code holds no tunable constants | yes |
| `src/aki/` | Library code, one subpackage per PRD (`data`, `labeling`, `model`, ...) | yes |
| `tests/` | pytest, one `test_<module>.py` per module | yes |
| `data/` | **All** data artifacts: `raw/` (immutable downloads), `interim/`, `processed/`. See `data/README.md` | README only |
| `train/` | Model fitting runs (`train/runs/<date>-<slug>/`). See `train/README.md` | notes + configs |
| `experiments/` | Dated lab notebook: question, setup, result, decision. See `experiments/README.md` | yes |
| `reports/` | Generated summaries (data cards, eval reports). Never hand-edited | yes |

## Commands

```
make pilot   # 01 §8 pilot corpus -> data/processed/pilot/ + reports/pilot_data_card.md
make test    # pytest
make lint    # ruff check + pyright --strict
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
