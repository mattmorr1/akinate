# train/

This directory holds model fitting runs: the Dawid–Skene prior (L-05), the emission matrix C, the embedding answer model (03 §5) and the gamma/epsilon prior tuning.
It is empty until the S-/L- fitting tickets start.

One directory per run:

```
train/runs/<YYYY-MM-DD>-<slug>/
  config.yaml      # exact resolved config (tracked)
  notes.md         # what changed vs the previous run, and why (tracked)
  metrics.json     # held-out metrics (tracked)
  artifacts/       # model_state.npz, checkpoints, plots (gitignored)
```

Rules:
- A run gets a directory only if its numbers are cited somewhere: an `experiments/` entry, a report or a PR.
- `notes.md` names the input data by its `config_hash` and `git_sha` from the Parquet metadata.
- A promoted model is copied to `data/processed/model_state.npz`. Record the run slug in its `meta`.
