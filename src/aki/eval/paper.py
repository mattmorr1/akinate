# AI was used to assist with code generation in this package.
"""Paper reduce: resolve every claim in configs/paper.yaml from pooled replicate runs to exactly one
value with a target-clustered CI, run the predeclared Holm and TOST families, and write paper/generated/."""

import functools
import json
import math
import os
import re
import sys
from collections import Counter
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import polars as pl
import yaml

from aki import config
from aki.data.schema import CATEGORIES, category_codes
from aki.eval import pins
from aki.eval.stats import ci_ratio, cluster_diff, holm, mcnemar, tost
from aki.report import md

REG = "configs/paper.yaml"
KEY = ["r", "target", "rep"]
METRICS = {"success": pl.col("ok"), "questions_all": pl.col("turns"), "questions": pl.col("turns"),
           "success@20": pl.col("ok") & (pl.col("turns") <= 20), "first_guess": pl.col("ok") & (pl.col("guesses") == 1),
           "never_solved": pl.col("ok")}  # questions: over won games only; never_solved: per target, no win at all


def runs(root: Path, pat: str, day: str | None) -> list[Path]:
    """Run dirs `<day or any date>-<pat>`; pat may glob replicates (`...-r*`)."""
    if not (out := sorted(p for p in root.glob(f"{day or '[0-9]' * 4 + '-*-*'}-{pat}") if p.is_dir())):
        raise FileNotFoundError(f"no run matches {root}/{day or '<date>'}-{pat}")
    return out


def provenance(d: Path, bundle: str, historical: bool, full: bool) -> tuple[str, str]:
    """(pins_sha256, git_sha) a run was made under; pins must be identical across a reduce, code may differ. full:
    its Full must be the canonical bundle, theta and knobs (run time) and engine, C and log prior (checked here)."""
    if historical:
        return "historical", "historical"
    if not (p := d / "pins.json").exists():
        raise RuntimeError(f"{d.name} has no pins.json: not a pinned run (tag the row historical if it is old)")
    pin: dict[str, Any] = json.loads(p.read_text())
    if pin.get("allow_dirty"):
        raise RuntimeError(f"{d.name} ran from a dirty tree ({pin['git_sha']}): smoke tests are not paper runs")
    if full:
        cfg = yaml.safe_load((d / "config.yaml").read_text())
        if (ff := cfg["provenance"].get("full_from")) != bundle:
            raise RuntimeError(f"{d.name}: Full is {ff}, not the canonical {bundle}")
        knobs = cfg.get("tuned") or cfg["provenance"]["knobs"]
        if bad := pins.bundle_drift(bundle, cfg["model"], knobs, cfg["provenance"].get("study")):
            raise RuntimeError(f"{d.name}: Full differs from {bundle} in {bad}")
    return str(pin["pins_sha256"]), str(pin["git_sha"])


@functools.cache
def categories() -> npt.NDArray[np.int64]:
    corpus = config.ROOT / config.load("model.yaml")["corpus_dir"]
    return category_codes(pl.read_parquet(corpus / "entities.parquet")).astype(np.int64)


def traces(dirs: list[Path]) -> pl.DataFrame:
    """Concatenated games tagged with the replicate r (from `-r<k>`, else 0): pairs are (r, target, attempt)."""
    return pl.concat(pl.read_parquet(d / "artifacts/traces.parquet").with_columns(
        r=pl.lit(int(m.group(1)) if (m := re.search(r"-r(\d+)$", d.name)) else 0), run=pl.lit(d.name))
        for d in dirs)


def pick(tr: pl.DataFrame, row: dict[str, Any], system: str) -> pl.DataFrame:
    g = tr.filter(pl.col("system") == system, pl.col("targets") == row["targets"], pl.col("rho") == float(row["rho"]))
    if c := row.get("category"):
        g = g.filter(pl.Series(categories()).gather(g["target"]) == CATEGORIES.index(c))
    if g.is_empty():
        raise ValueError(f"{row['id']}: no games for {system!r} {row['targets']} rho={row['rho']} in {row['run']}")
    if g.select(KEY).is_duplicated().any():
        raise ValueError(f"{row['id']}: {system!r} resolves to more than one game per (r, target, attempt)")
    return g.with_columns(x=METRICS[row.get("metric", "success")].cast(pl.Float64))


def value(tr: pl.DataFrame, row: dict[str, Any], boots: int, seed: int) -> dict[str, Any]:
    """Pooled mean with a target-clustered CI; never_solved is the share of targets with no win over all games."""
    g = pick(tr, row, row["system"])
    if (m := row.get("metric")) == "never_solved":
        g = g.group_by("target").agg(x=(~pl.col("ok").any()).cast(pl.Float64))
    elif m == "questions":
        g = g.filter(pl.col("ok"))
    tg, x = g["target"].to_numpy().astype(np.int64), g["x"].to_numpy()
    d = cluster_diff(tg, np.zeros_like(x), x, boots, seed)
    return {"value": d["diff"], "ci": d["diff_ci"], "games": g.height, "targets": int(np.unique(tg).size)}


def contrast(tr: pl.DataFrame, trb: pl.DataFrame, row: dict[str, Any], boots: int, seed: int) -> dict[str, Any]:
    """b - a on games paired by (replicate, target, attempt); a and b may sit in different runs (simulator swaps)."""
    a, b = pick(tr, row, row["a"]), pick(trb, row, row["b"])
    j = a.select(*KEY, "x", "ok").join(b.select(*KEY, "x", "ok"), on=KEY, suffix="_b").sort(KEY)
    if j.height < (min if row.get("inner") else max)(a.height, b.height):  # inner: one side may hold extra replicates
        raise ValueError(f"{row['id']}: only {j.height} of {a.height}/{b.height} games pair; runs differ in seeds")
    tg, oa, ob = j["target"].to_numpy().astype(np.int64), j["ok"].to_numpy(), j["ok_b"].to_numpy()
    d = cluster_diff(tg, j["x"].to_numpy(), j["x_b"].to_numpy(), boots, seed)
    return {"value": d["diff"], "ci": d["diff_ci"], "ci90": d["diff_ci90"], "p": d["p"], "p_mcnemar": mcnemar(oa, ob),
            "paired_ratio": ci_ratio(d, oa, ob), "games": j.height, "targets": int(np.unique(tg).size)}


AGG: dict[str, Callable[[list[float]], float]] = {"min": min, "max": max, "mean": lambda v: sum(v) / len(v)}


def dig(v: Any, keys: list[str]) -> list[float]:
    """Leaves under a dotted path; `*` fans out over a list or dict level."""
    if not keys:
        return [float(v)]
    if keys[0] == "*":
        vs: list[Any] = list(v.values()) if isinstance(v, dict) else list(v)  # pyright: ignore[reportUnknownArgumentType]
        return [x for e in vs for x in dig(e, keys[1:])]
    return dig(v[int(keys[0]) if keys[0].isdigit() else keys[0]], keys[1:])


def lookup(dirs: list[Path], path: str, agg: str | None = None) -> float:
    """A scalar from one run's metrics.json by dotted path (`agreement.exact`, `tuning.*.success` with agg); several
    runs must agree on it."""
    vals = set[float]()
    for d in dirs:
        xs = dig(json.loads((d / "metrics.json").read_text()), path.split("."))
        if agg is None and len(xs) != 1:
            raise ValueError(f"{path} has {len(xs)} values in {d.name}: give agg (min | max | mean)")
        vals.add(AGG[agg](xs) if agg else xs[0])
    if len(vals) != 1:
        raise ValueError(f"{path} differs across {[d.name for d in dirs]}: {sorted(vals)}")
    return vals.pop()


def fmt(v: float, unit: str) -> str:
    """pct: 0.7123 -> 71.2; pts: signed points; num: 1 decimal; int; p: 3 significant digits; d3: 3 decimals."""
    if math.isnan(v):
        raise ValueError("NaN claim")
    pts = f"{100 * v:+.1f}"  # a rounded zero is unsigned: "[-1.2, -0.0]" reads as a bug
    return {"pct": f"{100 * v:.1f}", "pts": "0.0" if pts[1:] == "0.0" else pts, "num": f"{v:.1f}",
            "int": f"{round(v):,}", "p": f"{v:.3g}", "d3": f"{v:.3f}"}[unit]


def macros(rows: list[dict[str, Any]]) -> str:
    out = ["% Generated by `make paper-reduce` (aki.eval.paper); do not edit."]
    for r in rows:
        unit = r.get("unit", "pts" if r["kind"] == "contrast" else "pct")
        vals = {"": r["value"]} | ({"Lo": r["ci"][0], "Hi": r["ci"][1]} if "ci" in r else {})
        out += [f"\\newcommand{{\\{r['macro']}{s}}}{{{fmt(v, unit)}}}" for s, v in vals.items()]
        if "p" in r:
            out.append(f"\\newcommand{{\\{r['macro']}P}}{{{fmt(r.get('p_holm', r['p']), 'p')}}}")
    return "\n".join(out) + "\n"


RHO, TGT = {0.0: "Zero", 0.1: "Ten", 0.2: "Twenty"}, {"popularity": "Pop", "uniform": "Uni"}


def expand(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """A `grid` row -> one row per [system x] target set x rho: macro <grid>[<Sys>][<Tgt>]<Rho> (letters only); the
    target part only when the grid lists `targetsets`. With a/b instead of systems, each cell is a contrast."""
    out = list[dict[str, Any]]()
    for r in rows:
        if "grid" not in r:
            out.append(r)
            continue
        g, base = r["grid"], {k: v for k, v in r.items() if k not in ("grid", "systems", "rhos", "targetsets")}
        cells = [(t, float(rho), TGT[t] if "targetsets" in r else "") for t in list[str](r.get("targetsets") or [
            r["targets"]]) for rho in list[float](r["rhos"])]
        syss = dict[str, str](r["systems"]).items() if "systems" in r else [("", "")]
        out += [{**base, "id": f"{g}-{k}{tt}-{rho:g}".replace("--", "-"), "macro": f"{g}{k}{tt}{RHO[rho]}",
                 "targets": t, "rho": rho, "cell_of": g, **({"system": name} if k else {})}
                for k, name in syss for t, rho, tt in cells]
    return out


def reduce(reg: dict[str, Any], root: Path, day: str | None) -> list[dict[str, Any]]:
    """Every registry row -> one resolved row; raises on a missing run, an ambiguous system or mixed pins."""
    boots, seed, bundle = int(reg["bootstrap"]), int(reg["seed"]), str(reg["canonical_bundle"])
    cache: dict[str, tuple[list[Path], pl.DataFrame | None]] = {}
    pinsets, shas, out = set[str](), set[str](), list[dict[str, Any]]()

    def load(key: str, hist: bool) -> tuple[list[Path], pl.DataFrame | None]:
        if key not in cache:  # a run spec is a dir pattern, or {pat, full: false} for runs with no bundle Full
            spec: str | dict[str, Any] = reg["runs"][key]
            pat, full = (spec, True) if isinstance(spec, str) else (str(spec["pat"]), bool(spec.get("full", True)))
            dirs = runs(root, pat, None if hist else day)
            for d in dirs:
                ps, sha = provenance(d, bundle, hist, full)
                pinsets.add(ps)
                shas.add(sha)
            cache[key] = (dirs, traces(dirs) if all((d / "artifacts/traces.parquet").exists() for d in dirs) else None)
        return cache[key]
    for row in expand(list[dict[str, Any]](reg["claims"])):
        if not re.fullmatch(r"[A-Za-z]+", row["macro"]):
            raise ValueError(f"{row['id']}: macro {row['macro']!r} must be letters only for LaTeX")
        hist, kind = bool(row.get("historical")), "contrast" if "a" in row else "json" if "path" in row else "value"
        if "of" in row:
            continue
        if "literal" in row:
            out.append({**row, "kind": "literal", "value": float(row["literal"])})
            continue
        try:
            dirs, tr = load(row["run"], hist)
        except FileNotFoundError:
            if not row.get("optional"):
                raise
            print(f"{row['id']}: optional, no {row['run']} runs; skipped")
            continue
        if kind == "json":
            out.append({**row, "kind": kind, "value": lookup(dirs, row["path"], row.get("agg"))})
        elif tr is None:
            raise FileNotFoundError(f"{row['id']}: {row['run']} runs have no traces")
        elif kind == "value":
            out.append({**row, "kind": kind, **value(tr, row, boots, seed)})
        else:
            trb = tr if "run_b" not in row else load(row["run_b"], hist)[1]
            if trb is None:
                raise FileNotFoundError(f"{row['id']}: {row['run_b']} runs have no traces")
            out.append({**row, "kind": kind, **contrast(tr, trb, row, boots, seed)})
    for row in (r for r in reg["claims"] if "of" in r):  # min / max / mean over a grid's resolved cells
        if not (cells := [r for r in out if r.get("cell_of") == row["of"]]):
            raise ValueError(f"{row['id']}: no resolved cells of grid {row['of']}")
        unit = cells[0].get("unit", "pts" if cells[0]["kind"] == "contrast" else "pct")
        out.append({**row, "kind": "agg", "unit": row.get("unit", unit),
                    "value": AGG[row["agg"]]([float(r["value"]) for r in cells])})
    if dup := sorted(m for m, c in Counter(r["macro"] for r in out).items() if c > 1):
        raise ValueError(f"macros defined twice: {dup}")
    if len(pinsets - {"historical"}) > 1:
        raise RuntimeError(f"pinned runs disagree on pins ({sorted(pinsets - {'historical'})}): one canonical.yaml")
    print(f"pinned runs: pins {sorted(pinsets - {'historical'})}, code {sorted(shas - {'historical'})}")
    prim = [r for r in out if r.get("family") == "primary"]
    for r, p in zip(prim, holm([r["p"] for r in prim]), strict=True):
        r["p_holm"] = p
    for r in (r for r in out if r.get("family") == "tost"):
        r["equivalent"] = tost({"diff_ci90": r["ci90"]}, float(reg["tost_margin"]))
    return out


def main(argv: list[str]) -> None:
    reg: dict[str, Any] = yaml.safe_load((config.ROOT / (argv[0] if argv else REG)).read_text())
    gen = config.ROOT / reg["out"]
    old: dict[str, Any] = json.loads(p.read_text()) if (p := gen / "claims.json").exists() else {}
    rows = reduce(reg, config.run_dir("x").parent, os.environ.get("AKI_RUN_DATE"))
    gen.mkdir(parents=True, exist_ok=True)
    (gen / "claims.json").write_text(json.dumps({r["id"]: r for r in rows}, indent=1, default=float) + "\n")
    (gen / "macros.tex").write_text(macros(rows))
    diff: list[dict[str, Any]] = [{"id": r["id"], "where": r.get("where", ""), "paper": r.get("paper", ""),
                                   "previous": (old.get(r["id"]) or {}).get("value"), "now": r["value"],
                                   "ci": r.get("ci"), "p_holm": r.get("p_holm"), "tost": r.get("equivalent"),
                                   "historical": bool(r.get("historical"))} for r in rows]
    (gen / "diff.md").write_text("# Paper claims: draft -> regenerated\n\n`paper`: number in the draft; `previous`: "
                                 "last reduce. Values are fractions (contrasts: b - a).\n\n" + md(diff) + "\n")
    print(f"{len(rows)} claims -> {gen}")


if __name__ == "__main__":
    main(sys.argv[1:])
