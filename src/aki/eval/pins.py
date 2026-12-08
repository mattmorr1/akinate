# AI was used to assist with code generation in this package.
"""Canonical pins: sha256 of every input a paper number depends on, and the Ollama digests behind
the labels. `freeze` writes configs/canonical.yaml once; `verify` refuses a dirty tree or any drift before a run."""

import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import polars as pl
import pyarrow.parquet as pq
import yaml

from aki import config
from aki.model.prior import log_prior
from aki.net import request_json

PINS = "configs/canonical.yaml"
BUNDLE_FILES = ("manifest.json", "theta.npy", "log_prior.npy", "entities.parquet", "questions.parquet")


def sha_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def sha_theta(p: Path) -> str:
    """Array-bytes hash, the convention of every run's and bundle's `theta_sha256`."""
    return hashlib.sha256(np.load(p).tobytes()).hexdigest()


def snapshot(corpus: Path, bundles: list[str]) -> dict[str, Any]:
    """Current hashes and the model digest each label file was produced with."""
    files = sorted([*corpus.glob("labels_*.parquet"), corpus / "entities.parquet", corpus / "questions.parquet"])
    meta = {f.stem: (pq.read_schema(f).metadata or {}).get(b"model_digest", b"").decode() for f in files}
    return {"corpus": {f.name: sha_file(f) for f in files}, "theta_sha256": sha_theta(corpus / "theta.npy"),
            "bundles": {b: {f: sha_file(config.ROOT / b / f) for f in BUNDLE_FILES} for b in bundles},
            "label_digests": {k: v for k, v in meta.items() if v}}


def verify(path: str = PINS, allow_dirty: bool | None = None) -> dict[str, Any]:
    """Pins plus this checkout's provenance; raises on a dirty tree (unless AKI_ALLOW_DIRTY=1, stamped) or any drift."""
    pins: dict[str, Any] = yaml.safe_load((config.ROOT / path).read_text())
    corpus = config.ROOT / config.load("model.yaml")["corpus_dir"]
    now, sha = snapshot(corpus, list(pins["bundles"])), config.git_sha()
    allow = os.environ.get("AKI_ALLOW_DIRTY") == "1" if allow_dirty is None else allow_dirty
    if sha.endswith("-dirty") and not allow:
        raise RuntimeError(f"tracked files changed at {sha}: commit or stash before a pinned run (AKI_ALLOW_DIRTY=1 "
                           "for a local smoke test only)")
    bad = [k for k in ("corpus", "theta_sha256", "bundles", "label_digests") if now[k] != pins[k]]
    if bad:
        raise RuntimeError(f"pins drifted in {bad}: {json.dumps({k: [pins[k], now[k]] for k in bad})[:2000]}")
    return {"pins": path, "pins_sha256": sha_file(config.ROOT / path), "git_sha": sha, "allow_dirty": allow}


def bundle_knobs(bundle: str, corpus: Path, exclude: list[str]) -> dict[str, float]:
    """The served bundle's tuned gamma and tau_guess; asserts Full's theta and exclusions are exactly the bundle's."""
    m = json.loads((config.ROOT / bundle / "manifest.json").read_text())
    if (got := sha_theta(corpus / "theta.npy")) != m["theta_sha256"]:
        raise RuntimeError(f"Full theta {got[:12]} is not {bundle} theta {m['theta_sha256'][:12]}: rebuild or re-pin")
    if sorted(m["excluded_questions"]) != sorted(exclude):
        raise RuntimeError(f"model.yaml exclude_questions differ from {bundle}'s {len(m['excluded_questions'])}")
    tuned = yaml.safe_load((config.ROOT / m["source_run"] / "config.yaml").read_text())["tuned"]
    return {"gamma": float(tuned["gamma"]), "tau_guess": float(m["engine"]["tau_guess"])}


def bundle_drift(bundle: str, mcfg: dict[str, Any], knobs: dict[str, float], study: str | None) -> list[str]:
    """What of Full's engine, C and log prior differs from the bundle's (model.yaml can drift from a frozen manifest).
    Engine keys the study overlay sets on purpose (budgets) are exempt."""
    b, m = config.ROOT / bundle, json.loads((config.ROOT / bundle / "manifest.json").read_text())
    over: dict[str, Any] = yaml.safe_load((config.ROOT / study).read_text()) if study else {}
    sm: dict[str, Any] = over.get("model") or {}
    own = set[str](sm.get("engine") or {})
    eng, me = {**mcfg["engine"], "tau_guess": knobs["tau_guess"]}, m["engine"]
    bad = [f"engine.{k}" for k in sorted(set(eng) | set(me)) if k not in own and eng.get(k) != me.get(k)]
    bad += [] if np.allclose(mcfg["emission"]["C"], m["C"]) else ["C"]
    ents = pl.read_parquet(config.ROOT / mcfg["corpus_dir"] / "entities.parquet")
    if pl.read_parquet(b / "entities.parquet")["qid"].to_list() != ents["qid"].to_list():
        return [*bad, "entities"]
    lp = log_prior(ents["sitelinks"].to_numpy().astype(np.float64), knobs["gamma"], mcfg["prior"]["epsilon"])
    # atol: libm differs by an ulp across SCC CPU families (tg2: 8.9e-16 on 19/1585, same order); a knob moves far more
    return bad + ([] if np.allclose(lp, np.load(b / "log_prior.npy"), rtol=0, atol=1e-12) else ["log_prior"])


def check_bundle(bundle: str, mcfg: dict[str, Any], knobs: dict[str, float], study: str | None) -> None:
    if bad := bundle_drift(bundle, mcfg, knobs, study):
        raise RuntimeError(f"Full is not {bundle}: {bad} differ from its manifest (model.yaml drifted or re-pin)")


def manifest_blobs(models: Path, tag: str) -> set[str]:
    """Digests of every blob (config and layers) in a local Ollama manifest: content addresses stable across versions,
    unlike /api/tags `digest`, which older and newer Ollama builds compute differently for the same files."""
    n, _, t = tag.partition(":")
    j = json.loads((models / "manifests/registry.ollama.ai/library" / n / (t or "latest")).read_text())
    return {d["digest"].removeprefix("sha256:") for d in [j["config"], *j["layers"]]}


def digests(host: str, want: dict[str, list[str]], models: Path) -> dict[str, list[str]]:
    """Each model must be served at host and every pinned digest (GGUF weights, the label run's digest) must be a blob
    of its manifest under models; raises otherwise. An empty pin list checks presence only."""
    with httpx.Client(base_url=host, timeout=30) as http:
        have = {t["name"] for t in request_json(http, "GET", "/api/tags", 4)["models"]}
    if missing := sorted(set(want) - have):
        raise RuntimeError(f"Ollama at {host} does not serve {missing}")
    if bad := {m: sorted(set(d) - b) for m, d in want.items() if set(d) - (b := manifest_blobs(models, m))}:
        raise RuntimeError(f"Ollama at {host}: pinned digests not in the served manifests {bad}")
    return {m: sorted(manifest_blobs(models, m) & set(d)) for m, d in want.items()}


def main(argv: list[str]) -> None:
    cmd = argv[0] if argv else "verify"
    if cmd == "freeze":
        corpus = config.ROOT / config.load("model.yaml")["corpus_dir"]
        old: dict[str, Any] = yaml.safe_load(p.read_text()) if (p := config.ROOT / PINS).exists() else {}
        snap = snapshot(corpus, list(old.get("bundles") or {"data/bundles/v4": 0, "data/bundles/v6": 0}))
        p.write_text("# Generated by `python -m aki.eval.pins freeze`; ollama: digests a job must serve.\n"
                     + yaml.safe_dump({**snap, "ollama": old.get("ollama") or {}}, sort_keys=False))
        print(f"froze {PINS}")
    elif cmd == "digests":
        pins = yaml.safe_load((config.ROOT / PINS).read_text())
        models: list[str] = argv[2:] or list(pins["ollama"])
        store = Path(os.environ.get("OLLAMA_MODELS") or Path.home() / ".ollama/models")
        print(json.dumps(digests(argv[1], {m: list(pins["ollama"].get(m) or []) for m in models}, store)))
    else:
        print(json.dumps(verify()))


if __name__ == "__main__":
    main(sys.argv[1:])
