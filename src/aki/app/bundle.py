"""Serving bundle (A-02): theta, prior and tuned knobs of one eval run, frozen as data/bundles/<version>/.
`make bundle VERSION=v4 RUN=train/runs/<run>`, then `make upload`. Versions are immutable."""

import hashlib
import json
import sys
from dataclasses import asdict, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import yaml

from aki import config
from aki.data import schema
from aki.model import engine as en
from aki.model.prior import log_prior


def write(out: Path, ents: pl.DataFrame, qs: pl.DataFrame, theta: en.F64, lp: en.F64, manifest: dict[str, Any]) -> Path:
    """Versions are immutable: an existing directory is an error, never overwritten."""
    out.mkdir(parents=True, exist_ok=False)
    np.save(out / "theta.npy", theta.astype(np.float32))
    np.save(out / "log_prior.npy", lp)
    ents.select(c for c in ("qid", "label", "description", "category", "sitelinks") if c in ents.columns).write_parquet(
        out / "entities.parquet")  # sitelinks: card-mode deal weights
    qs.select("question_key", "text", "applies_to").write_parquet(out / "questions.parquet")
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    return out


def build(version: str, run: Path) -> Path:
    rc = yaml.safe_load((run / "config.yaml").read_text())
    m, tuned = rc["model"], rc["tuned"]
    corpus = config.ROOT / m["corpus_dir"]
    ents, qs = pl.read_parquet(corpus / "entities.parquet"), pl.read_parquet(corpus / "questions.parquet")
    theta = schema.load_theta(corpus, ents)
    if (want := rc.get("provenance", {}).get("theta_sha256")) and want != hashlib.sha256(theta.tobytes()).hexdigest():
        raise ValueError(f"{corpus / 'theta.npy'} is not the theta {run} evaluated; rerun make theta with its rule")
    lp = log_prior(ents["sitelinks"].to_numpy().astype(np.float64), tuned["gamma"], m["prior"]["epsilon"])
    cfg = replace(en.EngineConfig.from_dict(m["engine"]), tau_guess=tuned["tau_guess"])
    _, test = schema.split(ents, rc["eval"]["tune_frac"], np.random.default_rng(rc["eval"]["seed"]))
    qids = ents["qid"].to_list()
    keep = ~en.excluded(qs["question_key"].to_list(), drop := m.get("exclude_questions"))
    return write(config.ROOT / "data/bundles" / version, ents, qs.filter(pl.Series(keep)),
                 theta[:, keep].astype(np.float64), lp, {
        "version": version, "source_run": str(run), "config_hash": config.config_hash(m, tuned),
        "git_sha": config.git_sha(), "theta_sha256": hashlib.sha256(theta.tobytes()).hexdigest(),
        "excluded_questions": drop or [],  # theta_sha256 is the evaluated theta, before these columns are dropped
        "created_at": datetime.now(UTC).isoformat(), "engine": asdict(cfg),
        "deal_pool": [qids[k] for k in test],  # card mode deals the run's held-out entities only
        "C": en.emission(m["emission"]["C"], m["emission"]["floor"]).tolist()})


if __name__ == "__main__":
    print(build(sys.argv[1], Path(sys.argv[2])))
