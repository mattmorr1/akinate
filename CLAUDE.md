# akinate

Akinator-style Bayesian guesser over ~2k Wikidata entities (DS340). The design docs are in `planning/`.
`planning/00-architecture-overview.md` is the source of truth for notation, data contracts and tickets.

## Layout

| Path | What lives there | Tracked? |
|---|---|---|
| `planning/` | 00 overview, 01 corpus, 02 core (labels, θ, engine, eval, app), 03 validation and ablation protocol, 04 final report. Tickets are `D-`/`L-`/`S-`/`E-`/`A-` | yes |
| `configs/` | All knobs and seeds (YAML). Code holds no tunable constants. `studies/` = 03 ablation overlays | yes |
| `src/aki/` | Library code, one subpackage per stage (`data`, `labeling`, `model`, `eval`, `app`); `net.py` (cached HTTP + retries) and `report.py` (markdown tables) are shared | yes |
| `tests/` | pytest, one `test_<module>.py` per module | yes |
| `data/` | **All** data artifacts: `raw/` (immutable downloads), `interim/`, `processed/`. See `data/README.md` | README only |
| `train/` | Model fitting runs (`train/runs/<date>-<slug>/`). See `train/README.md` | notes + configs |
| `experiments/` | Dated lab notebook: question, setup, result, decision. See `experiments/README.md` | yes |
| `reports/` | Generated summaries (data cards, eval reports). Never hand-edited | yes |
| `jobs/scc/` | BU SCC SGE package for the paper eval (planning/05 §7): stage, per-task Ollama, CPU/GPU arrays, reduce | yes |
| `paper/generated/` | `make paper-reduce` output (claims.json, macros.tex, diff.md) from `configs/paper.yaml`. Never hand-edited | yes |

## Commands

```
make pilot       # 01 §8 pilot corpus -> data/processed/pilot/ + reports/pilot_data_card.md
make corpus      # 01 §3 full corpus -> data/processed/full/ + reports/data_card.md
make label       # LLM labels via Ollama on matt-pc (tunnel: ssh -N -L 11435:127.0.0.1:11434 matt-pc); label-b = simulator LLM
make adjudicate  # blind judge CSV -> labels_claude.parquet (a theta source and Dawid-Skene annotator)
make theta       # calibration + theta.npy + reports/calibration.md
make audit       # offline label/question audit -> reports/label_audit.md
make stack       # supervised-theta candidates, CV log-loss on gold cells -> reports/stack.md (negative result, kept for A8)
make articles    # enwiki article text per entity (player sim source; cached)
make player      # dense article-reading player answers (Ollama, hours) -> labels_player.parquet; needed by `sim: player`
make mine        # LLM question proposals for look-alike clusters, ranked by in-cluster EIG (review by hand)
make eval        # simulated players -> reports/eval.md + train/runs/<date>-eval-<corpus>[-SLUG]/; STUDY=configs/studies/x.yaml
make compare     # paired B - A between two eval runs' traces (A=run B=run), e.g. the A2 player arms
make guesser     # LLM-as-asker baselines vs the player sim, MODE=bank|free
make pins        # verify configs/canonical.yaml (v6 theta, bundles, label digests); refuses a dirty tree
make paper-eval  # 05 CPU arms locally (jobs/scc/studies.txt); make paper-reduce -> paper/generated/
make scc-stage   # SCC_PROJECT=x TAG=paper-eval-v1: code bundle, inputs, Ollama blobs -> SCC; scc-submit, scc-pull
make bundle      # frozen serving bundle (theta + tuned knobs of RUN) -> data/bundles/$(VERSION)/ (default v6)
make serve       # local game on :8080; make infra (once), upload, deploy ship it to Cloud Run
make test lint sast  # pytest; ruff + pyright --strict; deadcode + semgrep (metrics off)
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
