"""Paired statistics for eval games (planning/03): target-clustered bootstrap CIs, sign-flip p values, Holm.
`python -m aki.eval.stats RUN_A RUN_B` compares two runs game by game from their traces (A2-style sim changes)."""

import sys
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import polars as pl

from aki.report import md

type F64 = npt.NDArray[np.float64]
type I64 = npt.NDArray[np.int64]


def cluster_diff(tg: I64, a: F64, b: F64, boots: int, seed: int) -> dict[str, Any]:
    """Mean of b - a over paired games. CI: resample targets with all their games; p: flip each target's sign."""
    _, inv = np.unique(tg, return_inverse=True)
    d, n = np.bincount(inv, b - a), np.bincount(inv).astype(np.float64)
    rng, t = np.random.default_rng(seed), len(d)
    w = rng.multinomial(t, np.full(t, 1 / t), boots).astype(np.float64)
    bs, null = (w @ d) / (w @ n), np.abs(rng.choice([-1.0, 1.0], (boots, t)) @ d) / n.sum()
    obs = float(d.sum() / n.sum())
    return {"diff": obs, "diff_ci": np.quantile(bs, [0.025, 0.975]).tolist(),
            "p": float((1 + (null >= abs(obs) - 1e-12).sum()) / (boots + 1))}


def holm(p: list[float]) -> list[float]:
    """Holm step-down adjusted p values, in input order."""
    o, ps = np.argsort(p), np.asarray(p, np.float64)
    out = np.empty(len(p))
    out[o] = np.minimum(np.maximum.accumulate((len(p) - np.arange(len(p))) * ps[o]), 1.0)
    return out.tolist()


def compare(a: pl.DataFrame, b: pl.DataFrame, boots: int, seed: int) -> list[dict[str, Any]]:
    """B - A per (targets, rho, system) on games present in both runs, matched by (target, attempt)."""
    key, rows = ["targets", "rho", "system", "target", "rep"], list[dict[str, Any]]()
    j = a.select(*key, "ok", "turns").join(b.select(*key, "ok", "turns"), on=key, suffix="_b").sort(key)
    for (tgt, rho, sysn), g in j.group_by(["targets", "rho", "system"], maintain_order=True):
        tg = g["target"].to_numpy().astype(np.int64)
        s, q = (cluster_diff(tg, g[c].cast(pl.Float64).to_numpy(), g[f"{c}_b"].cast(pl.Float64).to_numpy(), boots,
                             seed) for c in ("ok", "turns"))
        rows.append({"targets": tgt, "rho": rho, "system": sysn, "games": g.height, "success_a": g["ok"].mean(),
                     "success_b": g["ok_b"].mean(), "diff": s["diff"], "diff_ci": s["diff_ci"], "p": s["p"],
                     "dq_all": q["diff"], "dq_ci": q["diff_ci"]})
    for r, p in zip(rows, holm([r["p"] for r in rows]), strict=True):
        r["p_holm"] = p
    return rows


def main(a: Path, b: Path, boots: int = 1000) -> None:
    rows = compare(pl.read_parquet(a / "artifacts/traces.parquet"), pl.read_parquet(b / "artifacts/traces.parquet"),
                   boots, 0)
    if not rows:
        raise ValueError(f"{a} and {b} share no (targets, rho, system, target, attempt) games")
    out = b / f"compare-{a.name}.md"
    out.write_text(f"# {b.name} vs {a.name}\n\nB - A on paired games (same target and attempt, so the same keyed "
                   "answer noise). CIs: target-clustered bootstrap; p: target sign flips; Holm over all rows.\n\n"
                   + md(rows) + "\n")
    print(out.read_text())


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
