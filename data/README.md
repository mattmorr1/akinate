# data/

Everything in here is gitignored except this file. Every artifact can be rebuilt from `configs/` with the `make` targets.

| Dir | Contents | Written by | Mutability |
|---|---|---|---|
| `raw/wikidata/` | SPARQL and wbsearchentities JSON responses, `<sha256(normalized query)>.json` | `aki.data.wikidata` | immutable. Delete a file to force a refetch |
| `interim/llm/` | Ollama responses, `<sha256(model, prompt, entity, question keys)>.json` | `make label` | immutable. Delete a file to force a relabel |
| `interim/mine/candidates.yaml` | Mined question proposals with in-cluster and sample-wide EIG. **Review by hand** before pasting any into `configs/manual_questions.yaml` | `make mine` | regenerated |
| `interim/pilot/resolution.csv` | Label -> QID choices, candidate rank and pinned flag. **Review after every pilot build** | `make pilot` | regenerated |
| `processed/pilot/` | `entities`, `facts`, `questions` Parquet (00 §5 contracts) | `make pilot` | regenerated |
| `interim/full/resolution.csv` | Full-corpus label -> QID choices. Review after every corpus build; pin bad ones in `configs/corpus.yaml` | `make corpus` | regenerated |
| `processed/full/` | Corpus tables, `class_ancestors`, `labels_{wikidata,llm,llm_b,player}`, `theta.npy`, `calibration_c.npy` | `make corpus`, `make label`, `make label-b`, `make player`, `make theta` | regenerated |
| `processed/<corpus>/games/` | App game logs, one `<uuid>.jsonl` per game | `make app` | append-only |

Read the build provenance with `pyarrow.parquet.read_schema(path).metadata`, which holds `schema_version`, `config_hash` and `git_sha`.
To refresh a stale Wikidata answer, delete the matching file in `raw/wikidata/`. Deleting the whole directory forces a full refetch of about 180 queries, which takes about 1 min.
