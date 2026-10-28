# data/

Everything in here is gitignored except this file. Every artifact can be rebuilt from `configs/` with the `make` targets.

| Dir | Contents | Written by | Mutability |
|---|---|---|---|
| `raw/wikidata/` | SPARQL and wbsearchentities JSON responses, `<sha256(normalized query)>.json` | `aki.data.wikidata` | immutable. Delete a file to force a refetch |
| `raw/mcrae/`, `raw/allenai/` | Upstream dataset downloads (D-03, D-07) | manual download | immutable |
| `interim/pilot/resolution.csv` | Label -> QID choices, candidate rank and pinned flag. **Review after every pilot build** | `make pilot` | regenerated |
| `processed/pilot/` | `entities`, `facts`, `questions` Parquet (00 §5 contracts) | `make pilot` | regenerated |
| `processed/` (full) | Full-corpus tables + `model_state.npz` (week 1+) | `make corpus`, `make fit` | regenerated |

Read the build provenance with `pyarrow.parquet.read_schema(path).metadata`, which holds `schema_version`, `config_hash` and `git_sha`.
To refresh a stale Wikidata answer, delete the matching file in `raw/wikidata/`. Deleting the whole directory forces a full refetch of about 180 queries, which takes about 1 min.
