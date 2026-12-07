"""Paper reduce: the reduce pools replicates, pairs by (replicate, target, attempt), refuses mixed or unpinned runs."""

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import polars as pl
import pytest
import yaml

from aki.eval import paper

REG: dict[str, Any] = {"bootstrap": 200, "seed": 0, "canonical_bundle": "data/bundles/v6", "tost_margin": 0.5,
                       "runs": {"c": "eval-full-c-r*"}}


def drift(bad: list[str]) -> Callable[..., list[str]]:
    return lambda *_a: bad  # pyright: ignore[reportUnknownLambdaType]


@pytest.fixture(autouse=True)
def no_drift(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(paper.pins, "bundle_drift", drift([]))


def make_run(root: Path, name: str, ok_a: list[bool], ok_b: list[bool], pins: str = "p",
             bundle: str = "data/bundles/v6", system_b: str = "B", sha: str = "abc", dirty: bool = False) -> None:
    d = root / name
    (d / "artifacts").mkdir(parents=True)
    (d / "pins.json").write_text(json.dumps({"pins_sha256": pins, "git_sha": sha, "allow_dirty": dirty}))
    (d / "config.yaml").write_text(yaml.safe_dump({"model": {}, "tuned": {"gamma": 0.7, "tau_guess": 0.8},
                                                   "provenance": {"full_from": bundle}}))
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


def test_contrast_grid_over_target_sets_and_agg(tmp_path: Path) -> None:
    rows = paper.expand([{"grid": "Gap", "run": "c", "a": "A", "b": "B", "targetsets": ["popularity", "uniform"],
                          "rhos": [0.1]}])
    assert [(r["id"], r["macro"], r["targets"]) for r in rows] == [
        ("Gap-Pop-0.1", "GapPopTen", "popularity"), ("Gap-Uni-0.1", "GapUniTen", "uniform")]
    make_run(tmp_path, "2026-12-24-eval-full-c-r1", [True, False, False, False], [True, True, True, False])
    reg = {**REG, "claims": [{"grid": "Gap", "run": "c", "a": "A", "b": "B", "targets": "popularity", "rhos": [0.1]},
                             {"id": "m", "macro": "GapMax", "of": "Gap", "agg": "max"}]}
    out = {r["id"]: r for r in paper.reduce(reg, tmp_path, None)}
    assert out["m"]["value"] == pytest.approx(0.5) and out["m"]["unit"] == "pts"


def test_pins_compare_by_hash_not_code_and_refuse_dirty_or_drift(monkeypatch: pytest.MonkeyPatch,
                                                                  tmp_path: Path) -> None:
    make_run(tmp_path, "2026-12-24-eval-full-c-r1", [True], [True], sha="abc")
    make_run(tmp_path, "2026-12-24-eval-full-c-r2", [True], [True], sha="def")
    assert len(paper.reduce(claims({"id": "v", "macro": "V", "system": "A"}), tmp_path, None)) == 1
    make_run(tmp_path / "d", "2026-12-24-eval-full-c-r1", [True], [True], dirty=True)
    with pytest.raises(RuntimeError, match="dirty tree"):
        paper.reduce(claims({"id": "v", "macro": "V", "system": "A"}), tmp_path / "d", None)
    monkeypatch.setattr(paper.pins, "bundle_drift", drift(["engine.t_max"]))
    with pytest.raises(RuntimeError, match=r"engine\.t_max"):
        paper.reduce(claims({"id": "v", "macro": "V", "system": "A"}), tmp_path, None)
    reg = {**claims({"id": "v", "macro": "V", "system": "A"}), "runs": {"c": {"pat": "eval-full-c-r*", "full": False}}}
    assert len(paper.reduce(reg, tmp_path, None)) == 1


def test_dig_fans_out_and_lookup_aggregates(tmp_path: Path) -> None:
    d = tmp_path / "r"
    d.mkdir()
    (d / "metrics.json").write_text(json.dumps({"tuning": [{"success": 0.7}, {"success": 0.75}], "q": {"x": {"a": 1}}}))
    assert paper.dig(json.loads((d / "metrics.json").read_text()), ["q", "*", "a"]) == [1.0]
    assert paper.lookup([d], "tuning.*.success", "min") == 0.7
    with pytest.raises(ValueError, match="give agg"):
        paper.lookup([d], "tuning.*.success")


def test_fmt_unsigned_zero() -> None:
    assert [paper.fmt(v, "pts") for v in (-0.0004, 0.0004, -0.012)] == ["0.0", "0.0", "-1.2"]
