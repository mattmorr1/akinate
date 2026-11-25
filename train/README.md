# train/

Eval and baseline runs: the gamma/tau_guess tuning, simulated-player games (E-02, planning/02 §5) and LLM guesser
baselines (E-05). Each run is written by `make eval SLUG=...` or `make guesser MODE=...`:

```
train/runs/<YYYY-MM-DD>-eval-<corpus>[-<slug>]/
  config.yaml        # resolved model + eval config, provenance, tuned knobs (tracked)
  metrics.json       # tuning grid and test rows (tracked)
  transcripts.jsonl  # guesser runs only (tracked)
  artifacts/         # gitignored
```

Rules:
- Keep a run only if an `experiments/` entry, a report or a bundle cites it; delete scratch runs.
- `make bundle RUN=<run dir>` freezes a run's tuned knobs with the current theta into `data/bundles/`. It refuses a theta
  whose hash differs from the one the run evaluated.
- Same-date runs with the same slug overwrite each other.
