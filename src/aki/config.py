"""YAML config loading plus the provenance stamped onto every processed artifact (planning/00 §8)."""

import hashlib
import json
import os
import subprocess
from datetime import date
from pathlib import Path
from typing import Any, cast

import yaml

ROOT = Path(__file__).resolve().parents[2]


def load(name: str) -> Any:
    return yaml.safe_load((ROOT / "configs" / name).read_text())


def config_hash(*cfgs: Any) -> str:
    return hashlib.sha256(json.dumps(cfgs, sort_keys=True, default=str).encode()).hexdigest()[:16]


def _git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()


def git_sha() -> str:
    """Untracked files (a sibling array task's new run dir) do not make a tree dirty; edits to tracked files do."""
    dirty = _git("status", "--porcelain", "--untracked-files=no")
    return _git("rev-parse", "--short", "HEAD") + ("-dirty" if dirty else "")


def run_dir(name: str) -> Path:
    """<AKI_RUNS_DIR or train/runs>/<AKI_RUN_DATE or today>-<name>: a batch job pins one date for all its tasks."""
    day = os.environ.get("AKI_RUN_DATE") or date.today().isoformat()
    return Path(os.environ.get("AKI_RUNS_DIR") or ROOT / "train/runs") / f"{day}-{name}"


def merge(base: Any, over: Any) -> Any:
    """Deep merge: mappings merge key by key, anything else in `over` replaces."""
    if isinstance(base, dict) and isinstance(over, dict):
        b, o = cast("dict[str, Any]", base), cast("dict[str, Any]", over)
        return {**b, **{k: merge(b.get(k), v) for k, v in o.items()}}
    return over


def study(path: str | None, *names: str) -> list[Any]:
    """configs/<name> per name, each overlaid by the study file's section of the same stem (model, eval)."""
    over: dict[str, Any] = yaml.safe_load((ROOT / path).read_text()) if path else {}
    if unknown := set(over) - {Path(n).stem for n in names}:
        raise ValueError(f"{path}: unknown sections {sorted(unknown)}")
    return [merge(load(n), over.get(Path(n).stem) or {}) for n in names]
