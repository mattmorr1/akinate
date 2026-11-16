"""Supervised theta: a calibrated stacker over theta's own labelers (never the simulator's model), fit on gold cells:
hard Wikidata, wikidata_absent as down-weighted no, judge labels. `make stack` -> reports/stack.md (CV, no games)."""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
import numpy.typing as npt
import polars as pl

from aki import config
from aki.data import schema
from aki.model.theta import YES, applicable, matrix

type F64 = npt.NDArray[np.float64]
type I64 = npt.NDArray[np.int64]
type Fit = Callable[["Cells", I64], Callable[["Cells", I64], F64]]  # (cells, train idx) -> predict(cells, idx)
GOLD = ("wikidata", "wikidata_absent", "judge")


@dataclass(frozen=True, slots=True)
class Cells:
    """One row per applicable (entity, question) cell. cat columns: one answer code per source (5 = none), question,
    template, kind, category. Gold y is nan and w is 0 where no gold source covers the cell."""
    e: I64
    j: I64
    cat: I64
    num: F64
    y: F64
    w: F64
    src: I64


def cells(ents: pl.DataFrame, qs: pl.DataFrame, wd: pl.DataFrame, facts: pl.DataFrame, feats: list[pl.DataFrame],
          judge: pl.DataFrame | None, w_absent: float) -> Cells:
    n, app = ents.height, applicable(ents, qs)
    e, j = (x.astype(np.int64) for x in np.nonzero(app))
    A = np.stack([matrix(f, qs, n) for f in feats], -1)
    codes = np.where(A[e, j] < 0, 5, A[e, j]).astype(np.int64)
    enc = [np.unique(qs[c].to_numpy(), return_inverse=True)[1] for c in ("template_id", "kind")]
    cat = np.column_stack([codes, j, enc[0][j], enc[1][j],
                           np.unique(ents["category"].to_numpy(), return_inverse=True)[1][e]]).astype(np.int64)
    a0, m0 = A[..., 0], app & (A[..., 0] >= 0)
    yes, hedge = (m0 & (a0 <= 1)), (m0 & (a0 >= 1) & (a0 <= 3))

    def rate(x: npt.NDArray[np.bool_], ax: int) -> F64:
        return x.sum(ax) / np.maximum(m0.sum(ax), 1)

    nfacts = np.bincount(facts["entity_id"].to_numpy(), minlength=n)
    num = np.column_stack([np.log1p(ents["sitelinks"].to_numpy())[e], np.log1p(nfacts)[e], rate(yes, 1)[e],
                           rate(hedge, 1)[e], rate(yes, 0)[j]]).astype(np.float64)
    y, w, src = np.full(len(e), np.nan), np.zeros(len(e)), np.full(len(e), -1, np.int64)
    gold = [(wd.filter(pl.col("source") == "wikidata_absent"), 1, w_absent), (wd.filter(pl.col("source") == "wikidata"),
            0, 1.0)] + ([] if judge is None else [(judge.filter(pl.col("answer") != 2), 2, 1.0)])
    for lab, s, wt in gold:  # later sources win: judge over hard Wikidata over absent
        G = matrix(lab, qs, n)[e, j]
        hit = G >= 0
        y[hit], w[hit], src[hit] = (G[hit] <= 1).astype(np.float64), wt, s
    return Cells(e, j, cat, num, y, w, src)


def _sig(z: F64) -> F64:
    return 1 / (1 + np.exp(-np.clip(z, -30, 30)))


def logistic(l2: float) -> Fit:
    """L2 logistic regression by Newton steps on one-hot answer code (shared, so gold-less kinds still get it), code x
    kind, category, template + numerics."""
    def design(c: Cells, idx: I64, mu: F64, sd: F64) -> F64:
        k, (nt, nk, nc) = c.cat[idx], (int(x) + 1 for x in c.cat[:, -3:].max(0))
        oh = [np.eye(6)[k[:, 0]], np.eye(6 * nk)[k[:, 0] * nk + k[:, -2]], np.eye(nc)[k[:, -1]], np.eye(nt)[k[:, -3]]]
        return np.column_stack([*oh, (c.num[idx] - mu) / sd])

    def fit(c: Cells, tr: I64) -> Callable[[Cells, I64], F64]:
        mu, sd = c.num[tr].mean(0), c.num[tr].std(0) + 1e-9
        X, y, w = design(c, tr, mu, sd), c.y[tr], c.w[tr]
        b = np.zeros(X.shape[1])
        for _ in range(30):
            p = _sig(X @ b)
            H = (X * (w * p * (1 - p))[:, None]).T @ X + l2 * np.eye(len(b))
            step = np.linalg.solve(H, X.T @ (w * (p - y)) + l2 * b)
            b -= step
            if np.abs(step).max() < 1e-6:
                break
        return lambda c2, idx: _sig(design(c2, idx, mu, sd) @ b)
    return fit


def gbdt(params: dict[str, Any], rounds: int) -> Fit:
    import lightgbm as lgb  # training-only dependency, like pyarrow

    def fit(c: Cells, tr: I64) -> Callable[[Cells, I64], F64]:
        X = np.column_stack([c.cat, c.num])
        cats = list(range(c.cat.shape[1]))
        ds = lgb.Dataset(X[tr], c.y[tr], weight=c.w[tr], categorical_feature=cats, free_raw_data=False)
        bst = lgb.train({"objective": "binary", "verbose": -1, "deterministic": True, **params}, ds, rounds)
        return lambda c2, idx: np.asarray(bst.predict(np.column_stack([c2.cat, c2.num])[idx]), np.float64)
    return fit


def isotonic(x: F64, y: F64, w: F64) -> Callable[[F64], F64]:
    """Weighted pool-adjacent-violators on (x, y); interpolates between pooled blocks placed at their mean x."""
    o = np.argsort(x, kind="stable")
    vals: list[float] = []
    wts: list[float] = []
    xs: list[float] = []
    for xi, yi, wi in zip(x[o].tolist(), y[o].tolist(), w[o].tolist(), strict=True):
        vals.append(yi)
        wts.append(wi)
        xs.append(xi)
        while len(vals) > 1 and vals[-2] >= vals[-1]:
            v, wt, xv = vals.pop(), wts.pop(), xs.pop()
            tot = wts[-1] + wt
            vals[-1], xs[-1], wts[-1] = (vals[-1] * wts[-1] + v * wt) / tot, (xs[-1] * wts[-1] + xv * wt) / tot, tot
    return lambda z: np.interp(z, np.asarray(xs), np.asarray(vals))


def oof(fit: Fit, c: Cells, groups: I64, k: int, seed: int) -> F64:
    """Out-of-fold predictions on gold cells, folds by group (entity or template) so no group is in both halves."""
    g = np.flatnonzero(c.w > 0)
    u = np.random.default_rng(seed).permutation(np.unique(groups[g]))
    fold = dict(zip(u.tolist(), (np.arange(len(u)) % k).tolist(), strict=True))
    f = np.array([fold[x] for x in groups[g].tolist()])
    out = np.full(len(c.e), np.nan)
    for i in range(k):
        out[g[f == i]] = fit(c, g[f != i])(c, g[f == i])
    return out


def logloss(p: F64, y: F64, w: F64) -> float:
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return float(-(w * (y * np.log(p) + (1 - y) * np.log(1 - p))).sum() / w.sum())


def fitter(c_cfg: dict[str, Any], kind: str) -> Fit:
    return logistic(c_cfg["l2"]) if kind == "logistic" else gbdt(c_cfg["gbdt"], c_cfg["rounds"])


def theta(c: Cells, shape: tuple[int, int], fit: Fit, c_cfg: dict[str, Any], tc: dict[str, Any],
          judge_raw: F64 | None, wd_hard: npt.NDArray[np.int8]) -> npt.NDArray[np.float32]:
    """Calibrated stack on every applicable cell, then the same overrides as assemble: hard Wikidata and the judge
    (through the raw map) win, other-category cells get theta_na."""
    g = np.flatnonzero(c.w > 0)
    cal = isotonic(oof(fit, c, c.e, c_cfg["folds"], c_cfg["seed"])[g], c.y[g], c.w[g])
    th = np.full(shape, float(tc["na"]), np.float32)
    th[c.e, c.j] = np.clip(cal(fit(c, g)(c, np.arange(len(c.e)))), tc["wd_no"], tc["wd_yes"])
    if judge_raw is not None:
        th = np.where(np.isnan(judge_raw), th, judge_raw).astype(np.float32)
    hard = np.where(wd_hard == YES, float(tc["wd_yes"]), float(tc["wd_no"]))
    return np.where(wd_hard >= 0, hard, th).astype(np.float32)


def load(mcfg: dict[str, Any]) -> tuple[pl.DataFrame, pl.DataFrame, Cells, F64 | None, npt.NDArray[np.int8]]:
    """(entities, questions, cells, judge theta [N, M] nan where unjudged, hard Wikidata codes [N, M])."""
    corpus, tc = config.ROOT / mcfg["corpus_dir"], mcfg["theta"]
    sc = tc["stack"]
    ents, qs = pl.read_parquet(corpus / "entities.parquet"), pl.read_parquet(corpus / "questions.parquet")
    wd = schema.read_labels(corpus / "labels_wikidata.parquet", ents)
    feats = [schema.read_labels(corpus / f"labels_{p}.parquet", ents) for p in sc["sources"]]
    jl = schema.read_labels(corpus / f"labels_{sc['judge']}.parquet", ents) if sc.get("judge") else None
    c = cells(ents, qs, wd, pl.read_parquet(corpus / "facts.parquet"), feats, jl, sc["w_absent"])
    jr = None
    if jl is not None:
        J = matrix(jl, qs, ents.height)
        jr = np.where((J >= 0) & (J != 2), np.asarray(tc["raw_map"])[np.clip(J, 0, 4)], np.nan)
    return ents, qs, c, jr, matrix(wd.filter(pl.col("source") == "wikidata"), qs, ents.height)


def main() -> None:
    from aki.model.theta import _log_odds, fit_reliability  # pyright: ignore[reportPrivateUsage]

    mcfg, ecfg = config.load("model.yaml"), config.load("eval.yaml")
    tc, sc = mcfg["theta"], mcfg["theta"]["stack"]
    ents, qs, c, _, _ = load(mcfg)
    g = np.flatnonzero(c.w > 0)
    rc = tc["reliability"]
    ds_src = [s for s in tc["sources"] if s != sc.get("judge")]  # the judge is the target here, not a vote
    rel = fit_reliability(ents, qs, config.ROOT / mcfg["corpus_dir"], ds_src,
                                    {**rc, "annotators": [a for a in rc["annotators"] if a != sc.get("judge")]}, ecfg)
    A = np.stack([matrix(schema.read_labels(config.ROOT / mcfg["corpus_dir"] / f"labels_{s}.parquet", ents), qs,
                         ents.height)
                  for s in ds_src], -1)
    ds = np.where((A >= 0).any(-1), _sig(_log_odds(A, *rel)), tc["unlabeled"])[c.e, c.j]
    preds = {"raw map": np.append(np.asarray(tc["raw_map"]), tc["unlabeled"])[c.cat[:, 0]],
             "Dawid-Skene (current, no judge)": np.clip(ds, tc["wd_no"], tc["wd_yes"])}
    for kind in ("logistic", "gbdt"):
        f = fitter(sc, kind)
        preds[f"{kind}, entity folds"] = oof(f, c, c.e, sc["folds"], sc["seed"])
        preds[f"{kind}, template folds"] = oof(f, c, c.cat[:, -3], sc["folds"], sc["seed"])
    rows = [{"method": k, **{s: logloss(v[m], c.y[m], np.ones(int(m.sum()))) for i, s in enumerate(GOLD)
             if (m := c.src == i).any()}, "all (weighted)": logloss(v[g], c.y[g], c.w[g])} for k, v in preds.items()]
    hdr = list(rows[0])
    md = "\n".join(["| " + " | ".join(hdr) + " |", "|" + "---|" * len(hdr)] + [
        "| " + " | ".join(f"{r[h]:.4f}" if isinstance(r[h], float) else str(r[h]) for h in hdr) + " |" for r in rows])
    n_gold = {s: int((c.src == i).sum()) for i, s in enumerate(GOLD)}
    out = config.ROOT / "reports/stack.md"
    out.write_text("\n\n".join([
        "# Supervised theta: cross-validated log-loss on gold cells", "Generated by `make stack`. Do not edit by hand.",
        f"- **config_hash**: `{config.config_hash(sc)}`\n- **git_sha**: `{config.git_sha()}`\n- **features**: "
        f"{sc['sources']} answer codes, question, template, kind, category, log sitelinks, log fact count, entity yes "
        f"and hedge rates, question yes rate\n- **gold cells**: {n_gold} (wikidata_absent weight {sc['w_absent']})",
        "Lower is better. Per-source columns are unweighted. Entity folds: no entity in both halves. Template folds: "
        "no template in both halves, a proxy for questions with no gold. Dawid-Skene here is fit without the judge.",
        md]) + "\n")
    print(md)


if __name__ == "__main__":
    main()
