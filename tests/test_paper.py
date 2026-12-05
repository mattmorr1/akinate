"""E-12: the reduce pools replicates, pairs by (replicate, target, attempt), refuses mixed or unpinned runs."""

import json
from pathlib import Path
from typing import Any

import polars as pl
import pytest
import yaml

from aki.eval import paper

REG: dict[str, Any] = {"bootstrap": 200, "seed": 0, "canonical_bundle": "data/bundles/v6", "tost_margin": 0.5,
                       "runs": {"c": "eval-full-c-r*"}}


def make_run(root: Path, name: str, ok_a: list[bool], ok_b: list[bool], pins: str = "p",
             bundle: str = "data/bundles/v6", system_b: str = "B") -> None:
    d = root / name
    (d / "artifacts").mkdir(parents=True)
    (d / "pins.json").write_text(pins)
    (d / "config.yaml").write_text(yaml.safe_dump({"provenance": {"full_from": bundle}}))
    (d / "metrics.json").write_text(json.dumps({"agreement": {"exact": 0.9}}))
    n = len(ok_a)
    pl.DataFrame({"system": ["A"] * n + [system_b] * n, "targets": "popularity", "rho": 0.1,
                  "target": list(range(n)) * 2, "rep": 0, "ok": ok_a + ok_b, "turns": 20, "guesses": 1}).write_parquet(
        d / "artifacts/traces.parquet")


def claims(*rows: dict[str, Any]) -> dict[str, Any]:
    return {**REG, "claims": [{"targets": "popularity", "rho": 0.1, "run": "c", **r} for r in rows]}


def test_reduce_pools_replicates_and_pairs(tmp_path: Path) -> None:
    make_run(tmp_path, "2026-12-24-eval-full-c-r1", [True, False, False, False], [True, True, True, False])
    make_run(tmp_path, "2026-12-24-eval-full-c-r2", [False, False, True, True], [True, False, True, True])
    out = {r["id"]: r for r in paper.reduce(claims(
        {"id": "v", "macro": "ValA", "system": "A"},
        {"id": "d", "macro": "DiffBA", "a": "A", "b": "B", "family": "primary"},
        {"id": "t", "macro": "EqBA", "a": "A", "b": "B", "family": "tost"},
        {"id": "j", "macro": "Agree", "path": "agreement.exact"}), tmp_path, "2026-12-24")}
    assert out["v"]["value"] == pytest.approx(3 / 8) and out["v"]["games"] == 8 and out["v"]["targets"] == 4
    assert out["d"]["value"] == pytest.approx(6 / 8 - 3 / 8) and 0 <= out["d"]["p_holm"] <= 1
    assert "equivalent" in out["t"] and out["j"]["value"] == 0.9
    assert "\\newcommand{\\DiffBAHi}" in paper.macros(list(out.values()))


def test_reduce_refuses_mixed_pins_wrong_bundle_and_ambiguity(tmp_path: Path) -> None:
    make_run(tmp_path, "2026-12-24-eval-full-c-r1", [True], [True])
    make_run(tmp_path, "2026-12-24-eval-full-c-r2", [True], [True], pins="other")
    with pytest.raises(RuntimeError, match="disagree on pins"):
        paper.reduce(claims({"id": "v", "macro": "V", "system": "A"}), tmp_path, None)
    make_run(tmp_path / "w", "2026-12-24-eval-full-c-r1", [True], [True], bundle="data/bundles/v4")
    with pytest.raises(RuntimeError, match="not the canonical"):
        paper.reduce(claims({"id": "v", "macro": "V", "system": "A"}), tmp_path / "w", None)
    make_run(tmp_path / "a", "2026-12-24-eval-full-c-r1", [True], [True], system_b="A")
    with pytest.raises(ValueError, match="more than one game"):
        paper.reduce(claims({"id": "v", "macro": "V", "system": "A"}), tmp_path / "a", None)
    with pytest.raises(ValueError, match="letters only"):
        paper.reduce(claims({"id": "v", "macro": "V1", "system": "A"}), tmp_path / "a", None)


def test_optional_and_historical_rows(tmp_path: Path) -> None:
    reg = claims({"id": "o", "macro": "O", "system": "A", "optional": True},
                 {"id": "h", "macro": "H", "literal": 0.5, "historical": True})
    assert [r["id"] for r in paper.reduce(reg, tmp_path, None)] == ["h"]
    with pytest.raises(FileNotFoundError):
        paper.reduce(claims({"id": "m", "macro": "M", "system": "A"}), tmp_path, None)


def test_grid_rows_expand_per_system_and_rho() -> None:
    rows = paper.expand([{"grid": "Bench", "run": "c", "targets": "popularity", "rhos": [0.0, 0.2],
                          "systems": {"LLM": "LLM asker", "Ours": "Full"}}])
    assert [(r["id"], r["macro"], r["system"], r["rho"]) for r in rows] == [
        ("Bench-LLM-0", "BenchLLMZero", "LLM asker", 0.0), ("Bench-LLM-0.2", "BenchLLMTwenty", "LLM asker", 0.2),
        ("Bench-Ours-0", "BenchOursZero", "Full", 0.0), ("Bench-Ours-0.2", "BenchOursTwenty", "Full", 0.2)]
