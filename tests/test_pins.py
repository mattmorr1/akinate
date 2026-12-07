"""E-06: pins refuse drift and dirty trees; run dirs follow the batch job's environment."""

import json
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import pytest

from aki import config
from aki.eval import pins


def test_run_dir_follows_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("AKI_RUNS_DIR", str(tmp_path))
    monkeypatch.setenv("AKI_RUN_DATE", "2026-12-24")
    assert config.run_dir("eval-full-x-r3") == tmp_path / "2026-12-24-eval-full-x-r3"


def test_bundle_knobs_assert_theta(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(config, "ROOT", tmp_path)
    th = np.array([[0.9, 0.1]], np.float32)
    (tmp_path / "c").mkdir()
    (tmp_path / "b").mkdir()
    (tmp_path / "run").mkdir()
    np.save(tmp_path / "c/theta.npy", th)
    (tmp_path / "run/config.yaml").write_text("tuned: {gamma: 0.7, tau_guess: 0.8}\n")
    m = {"theta_sha256": pins.sha_theta(tmp_path / "c/theta.npy"), "excluded_questions": ["q2", "q1"],
         "source_run": "run", "engine": {"tau_guess": 0.8}}
    (tmp_path / "b/manifest.json").write_text(json.dumps(m))
    assert pins.bundle_knobs("b", tmp_path / "c", ["q1", "q2"]) == {"gamma": 0.7, "tau_guess": 0.8}
    with pytest.raises(RuntimeError, match="exclude_questions"):
        pins.bundle_knobs("b", tmp_path / "c", ["q1"])
    np.save(tmp_path / "c/theta.npy", th + 0.01)
    with pytest.raises(RuntimeError, match="is not b theta"):
        pins.bundle_knobs("b", tmp_path / "c", ["q1", "q2"])


def test_verify_refuses_dirty_and_drift(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    snap: dict[str, object] = {"corpus": {"a": "1"}, "theta_sha256": "t", "bundles": {}, "label_digests": {}}

    def snapshot(_c: Path, _b: list[str]) -> dict[str, object]:
        return snap

    def load(_n: str) -> dict[str, str]:
        return {"corpus_dir": "x"}

    monkeypatch.setattr(config, "ROOT", tmp_path)
    monkeypatch.setattr(pins, "snapshot", snapshot)
    monkeypatch.setattr(config, "load", load)
    monkeypatch.setattr(config, "git_sha", lambda: "abc1234-dirty")
    (tmp_path / "p.yaml").write_text(json.dumps(snap))
    with pytest.raises(RuntimeError, match="tracked files changed"):
        pins.verify("p.yaml", allow_dirty=False)
    assert pins.verify("p.yaml", allow_dirty=True)["allow_dirty"] is True
    (tmp_path / "p.yaml").write_text(json.dumps({**snap, "theta_sha256": "old"}))
    with pytest.raises(RuntimeError, match="theta_sha256"):
        pins.verify("p.yaml", allow_dirty=True)


def test_digests_check_manifest_blobs(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    m = tmp_path / "manifests/registry.ollama.ai/library/qwen3"
    m.mkdir(parents=True)
    (m / "8b").write_text(json.dumps({"config": {"digest": "sha256:c"}, "layers": [{"digest": "sha256:w"}]}))

    def tags(*_a: object) -> dict[str, list[dict[str, str]]]:
        return {"models": [{"name": "qwen3:8b"}]}
    monkeypatch.setattr(pins, "request_json", tags)
    assert pins.digests("http://x", {"qwen3:8b": ["w", "c"]}, tmp_path) == {"qwen3:8b": ["c", "w"]}
    with pytest.raises(RuntimeError, match="not in the served manifests"):
        pins.digests("http://x", {"qwen3:8b": ["w", "other"]}, tmp_path)
    with pytest.raises(RuntimeError, match="does not serve"):
        pins.digests("http://x", {"granite3.3:8b": []}, tmp_path)


def test_bundle_drift_engine_c_prior_and_study_exemption(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(config, "ROOT", tmp_path)
    for d in ("b", "c"):
        (tmp_path / d).mkdir()
        pl.DataFrame({"qid": ["Q1", "Q2"], "sitelinks": [10, 100]}).write_parquet(tmp_path / d / "entities.parquet")
    C = [[0.1, 0.9], [0.9, 0.1]]
    eng: dict[str, float] = {"t_max": 30, "tau_guess": 0.8}
    mcfg: dict[str, Any] = {"engine": {**eng, "tau_guess": 0.9}, "emission": {"C": C}, "prior": {"epsilon": 0.05},
                            "corpus_dir": "c"}
    np.save(tmp_path / "b/log_prior.npy", pins.log_prior(np.array([10.0, 100.0]), 0.7, 0.05))
    (tmp_path / "b/manifest.json").write_text(json.dumps({"engine": eng, "C": C}))
    knobs = {"gamma": 0.7, "tau_guess": 0.8}
    assert pins.bundle_drift("b", mcfg, knobs, None) == []
    assert pins.bundle_drift("b", mcfg, {**knobs, "gamma": 0.0}, None) == ["log_prior"]
    short = {**mcfg, "engine": {**mcfg["engine"], "t_max": 20}, "emission": {"C": [[0.2, 0.8], [0.8, 0.2]]}}
    assert pins.bundle_drift("b", short, knobs, None) == ["engine.t_max", "C"]
    (tmp_path / "s.yaml").write_text("model: {engine: {t_max: 20}}\n")
    assert pins.bundle_drift("b", short, knobs, "s.yaml") == ["C"]
    with pytest.raises(RuntimeError, match="not b"):
        pins.check_bundle("b", short, knobs, None)
