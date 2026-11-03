# train/

This directory holds model fitting runs: the LLM calibration (L-03) and the gamma/tau_guess tuning and eval runs (E-02, planning/02 §5).
It is empty until those tickets start.

One directory per run:

```
train/runs/<YYYY-MM-DD>-<slug>/
  config.yaml      # exact resolved config (tracked)
  notes.md         # what changed vs the previous run, and why (tracked)
  metrics.json     # held-out metrics (tracked)
  artifacts/       # theta.npy, plots (gitignored)
```

Rules:
- A run gets a directory only if its numbers are cited somewhere: an `experiments/` entry, a report or a PR.
- `notes.md` names the input data by its `config_hash` and `git_sha` from the Parquet metadata.
- A promoted θ table is copied to `data/processed/theta.npy`. Record the run slug in `reports/calibration.md`.
