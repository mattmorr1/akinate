"""E-06: pins refuse drift and dirty trees; run dirs follow the batch job's environment."""

import json
from pathlib import Path

import numpy as np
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
