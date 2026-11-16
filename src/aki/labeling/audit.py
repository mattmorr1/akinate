"""Offline label audit: accuracy of each label source against Wikidata and well-posedness of each question.

No LLM or network. Writes reports/label_audit.md and a per-question table (cfg audit.out_*).
"""

import math
import re
from dataclasses import dataclass
from itertools import combinations
from typing import Any

import numpy as np
import numpy.typing as npt
import polars as pl

from aki import config
from aki.data import schema
from aki.data.schema import CATEGORIES
from aki.model import engine as en
from aki.model.theta import applicable, matrix

type F64 = npt.NDArray[np.float64]
type B = npt.NDArray[np.bool_]
type I8 = npt.NDArray[np.int8]
SRC = ("llm", "llm_b", "player")
PAIRS = (("llm", "llm_b"), ("llm", "player"), ("llm_b", "player"), ("theta", "player"))
LETTER = {-1: "-", 0: "Y", 1: "y", 2: "?", 3: "n", 4: "N"}
BEFORE = re.compile(r"\b(before|under|below|younger|earlier)\b")
OVER = re.compile(r"\b(over|more than|taller|above|greater)\b")


@dataclass(frozen=True, slots=True)
class Src:
    Y: B  # committed yes (yes or probably)
    C: B  # committed (not unknown), within applicable cells
    H: B  # hedged (probably / probably not)
    U: B  # unknown
    P: B  # has an answer


@dataclass(frozen=True, slots=True)
class Ground:
    Wy: B  # Wikidata claim: yes
    Wn: B  # Wikidata claim: no
    Ab: B  # no matching claim (wikidata_absent)
    OV: B  # absent but the entity has another value for the property
    F: B  # entity has any fact for the question's property


@dataclass(frozen=True, slots=True)
class Data:
    ents: pl.DataFrame
    qs: pl.DataFrame
    app: B
    cat: npt.NDArray[np.str_]
    theta: F64
    C: F64
    g: Ground
    S: dict[str, Src]
    ans: dict[str, I8]
    wd: Src
    pids: list[str | None]
    thr: list[float | None]
    kind: npt.NDArray[np.str_]


def rate(num: B, den: B, ax: int | None = 0) -> F64:
    n, d = num.sum(axis=ax), den.sum(axis=ax)
    return np.asarray(np.where(d > 0, n / np.maximum(d, 1), np.nan), np.float64)


def fmax(*xs: F64) -> F64:
    return np.asarray(np.fmax.reduce(np.stack(xs)), np.float64)


def z(x: F64) -> F64:
    return np.nan_to_num(x, nan=0.0)


def codes(a: I8, app: B) -> Src:
    p = (a >= 0) & app
    return Src(p & ((a == 0) | (a == 1)), p & (a != 2), p & ((a == 1) | (a == 3)), p & (a == 2), p)


def theta_src(t: F64, app: B) -> Src:
    return Src(app & (t > 0.5), app & (t != 0.5), np.zeros_like(app), app & (t == 0.5), app)


def metrics(s: Src, g: Ground, G: B, ax: int | None) -> dict[str, F64]:
    y, c, p, wd = s.Y & G, s.C & G, s.P & G, g.Wy | g.Wn
    return {"cov": rate(p, G, ax), "yes": rate(y, c, ax), "hedge": rate(s.H & G, p, ax), "unk": rate(s.U & G, p, ax),
            "n_wd": np.asarray((c & wd).sum(axis=ax), np.float64), "acc": rate((y == g.Wy) & c & wd, c & wd, ax),
            "recall": rate(y & g.Wy, c & g.Wy, ax), "fpr": rate(y & g.Wn, c & g.Wn, ax),
            "abs_yes": rate(y & g.Ab, c & g.Ab, ax), "oth_yes": rate(y & g.OV, c & g.OV, ax)}


def mono(s: Src, fams: list[list[int]]) -> B:
    """Violation matrix; yes at the stricter and no at the looser threshold (family ordered strictest first)."""
    v = np.zeros_like(s.Y)
    for f in fams:
        for a, b in combinations(f, 2):
            bad = s.Y[:, a] & s.C[:, b] & ~s.Y[:, b]
            v[:, a] |= bad
            v[:, b] |= bad
    return v


def excl(s: Src, fams: list[list[int]]) -> B:
    """Cell is a yes while the entity also has another yes in the same family."""
    e = np.zeros_like(s.Y)
    for f in fams:
        y = s.Y[:, f]
        e[:, f] = y & ((y.sum(1, keepdims=True) - y) >= 1)
    return e


def direction(text: str) -> bool:
    """True when a smaller threshold is the stricter question (born *before* T), False for over / more than T."""
    t = text.lower()
    if BEFORE.search(t):
        return True
    if OVER.search(t):
        return False
    raise ValueError(f"cannot infer threshold direction from {text!r}")


def fmt(v: Any) -> str:
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return "-"
    return f"{v:.3f}" if isinstance(v, float) else str(v).replace("|", "/")


def md(df: pl.DataFrame) -> str:
    head = ["| " + " | ".join(df.columns) + " |", "|" + "---|" * len(df.columns)]
    return "\n".join(head + ["| " + " | ".join(fmt(v) for v in r) + " |" for r in df.iter_rows()])


def eig_bits(theta: F64, h: F64, C: F64, app: B, cat: npt.NDArray[np.str_]) -> dict[str, F64]:
    """EIG per question under a uniform belief over the entities of one category (nats -> bits)."""
    out: dict[str, F64] = {}
    for c in CATEGORIES:
        G = app & (cat == c)[:, None]
        n = G.sum(0)
        w = G / np.maximum(n, 1)
        m = C[0] + (w * theta).sum(0)[:, None] * (C[1] - C[0])
        out[c] = np.where(n > 0, (-(m * np.log(m)).sum(1) - (w * h).sum(0)) / math.log(2), np.nan)
    return out


def redundancy(theta: F64, app: B, cat: npt.NDArray[np.str_]) -> tuple[F64, npt.NDArray[np.int64]]:
    best, who = np.zeros(theta.shape[1]), np.full(theta.shape[1], -1, np.int64)
    for c in CATEGORIES:
        rows = cat == c
        cols = np.flatnonzero(app[rows].all(0) & (theta[rows].std(0) > 1e-6))
        r = np.abs(np.corrcoef(theta[rows][:, cols].T))
        np.fill_diagonal(r, 0.0)
        top, better = r.max(1), r.max(1) > best[cols]
        best[cols[better]], who[cols[better]] = top[better], cols[r.argmax(1)[better]]
    return best, who


def load(mcfg: Any) -> Data:
    corpus = config.ROOT / mcfg["corpus_dir"]
    ents = pl.read_parquet(corpus / "entities.parquet").sort("entity_id")
    qs = pl.read_parquet(corpus / "questions.parquet").sort("question_id")
    n, m = ents.height, qs.height
    assert (ents["entity_id"].to_numpy() == np.arange(n)).all() and (qs["question_id"].to_numpy() == np.arange(m)).all()
    app, theta = applicable(ents, qs), schema.load_theta(corpus, ents).astype(np.float64)
    pids, thr = qs["pid"].to_list(), qs["threshold"].to_list()
    facts = pl.read_parquet(corpus / "facts.parquet").filter(pl.col("rank") != "deprecated")
    has = {r[0]: np.asarray(r[1]) for r in facts.group_by("pid").agg(pl.col("entity_id")).iter_rows()}
    F = np.zeros((n, m), np.bool_)
    for j, p in enumerate(pids):
        if p is not None and (k := p if p in has else f"{p}_lat") in has:
            F[has[k], j] = True
    wdl = schema.read_labels(corpus / "labels_wikidata.parquet", ents)
    Wm, Am = (matrix(wdl.filter(pl.col("source") == s), qs, n) for s in ("wikidata", "wikidata_absent"))
    g = Ground((Wm == 0) & app, (Wm == 4) & app, (Am >= 0) & app, (Am >= 0) & app & F, F & app)
    ans = {s: matrix(schema.read_labels(corpus / f"labels_{s}.parquet", ents), qs, n) for s in SRC}
    S = {s: codes(a, app) for s, a in ans.items()} | {"theta": theta_src(theta, app)}
    wd = Src(g.Wy, g.Wy | g.Wn, np.zeros_like(app), np.zeros_like(app), g.Wy | g.Wn)
    C = en.emission(mcfg["emission"]["C"], mcfg["emission"]["floor"])
    return Data(ents, qs, app, ents["category"].to_numpy(), theta, C, g, S, ans, wd, pids, thr, qs["kind"].to_numpy())


@dataclass(frozen=True, slots=True)
class Fams:
    num: list[list[int]]  # numeric threshold families, strictest first
    cat: list[list[int]]  # categorical families (same pid, several values)
    excl: list[list[int]]  # subset of cat that Wikidata itself treats as single-valued
    wd_ent: list[int]
    wd_multi: list[float]


def families(d: Data, cfg: Any) -> Fams:
    pids, text = d.pids, d.qs["text"].to_list()
    def by(k: str) -> list[str]:
        return sorted({p for p, kk in zip(pids, d.kind, strict=True) if kk == k and p is not None})

    num: list[list[int]] = []
    for pid in by("numeric"):
        j = sorted((i for i, p in enumerate(pids) if p == pid), key=lambda i: float(d.thr[i] or 0.0))
        num.append(j if direction(text[j[0]]) else j[::-1])
    cat: list[list[int]] = [f for pid in by("categorical") if len(f := [i for i, p in enumerate(pids) if p == pid]) > 1]
    ent = [int((d.g.Wy[:, f].sum(1) >= 1).sum()) for f in cat]
    multi = [float((d.g.Wy[:, f].sum(1) >= 2).sum() / max(e, 1)) for f, e in zip(cat, ent, strict=True)]
    ex = [f for f, e, mu in zip(cat, ent, multi, strict=True) if mu <= cfg["excl_wd_max"] and e >= cfg["min_cells"]]
    return Fams(num, cat, ex, ent, multi)


def question_table(d: Data, cfg: Any, fam: Fams) -> pl.DataFrame:
    S, g, qs, m = d.S, d.g, d.qs, d.qs.height
    mono_v = {s: mono(x, fam.num) for s, x in (S | {"wikidata": d.wd}).items()}
    excl_v = {s: excl(S[s], fam.excl) for s in SRC}
    in_num, in_x = np.zeros(m, np.bool_), np.zeros(m, np.bool_)
    in_num[[j for f in fam.num for j in f]], in_x[[j for f in fam.excl for j in f]] = True, True
    eig = eig_bits(d.theta, en.h_theta(d.theta, d.C), d.C, d.app, d.cat)
    red, who = redundancy(d.theta, d.app, d.cat)
    keys = qs["question_key"].to_list()
    cols: dict[str, Any] = {
        "question_id": qs["question_id"].to_list(), "question_key": keys, "text": qs["text"].to_list(),
        "kind": qs["kind"].to_list(), "qsource": qs["source"].to_list(),
        "applies_to": qs["applies_to"].list.join("+").to_list(),
        "n_app": d.app.sum(0), "wd_yes_rate": rate(g.Wy, g.Wy | g.Wn), "fact_cover": rate(g.F, d.app),
        "red_corr": red, "red_with": [keys[i] if i >= 0 else None for i in who]}
    for s in (*SRC, "theta"):
        cols |= {f"{s}_{k}": v for k, v in metrics(S[s], g, d.app, 0).items()}
        cols[f"{s}_mono"] = np.where(in_num, rate(mono_v[s], S[s].C), np.nan)
    for s in SRC:
        cols[f"{s}_excl"] = np.where(in_x, rate(excl_v[s], S[s].Y), np.nan)
    cols["wd_mono"] = np.where(in_num, rate(mono_v["wikidata"], d.wd.C), np.nan)
    cols["n_wd"] = cols.pop("llm_n_wd")
    for s in ("llm_b", "player", "theta"):
        del cols[f"{s}_n_wd"]
    cols |= {f"agree_{a}_{b}": rate((S[a].Y == S[b].Y) & S[a].C & S[b].C, S[a].C & S[b].C) for a, b in PAIRS}
    D = S["llm"].C & S["llm_b"].C & S["player"].C
    same = (S["llm"].Y == S["llm_b"].Y) & (S["llm_b"].Y == S["player"].Y)
    cols |= {"disagree3": rate(~same & D, D), "n_all3": D.sum(0), "eig_bits": fmax(*eig.values())}
    cols |= {f"eig_{c}": v for c, v in eig.items()}
    cols["yes_mean"] = np.mean([cols[f"{s}_yes"] for s in SRC], axis=0)
    cols["has_truth"] = ok = cols["n_wd"] >= cfg["min_cells"]
    acc = np.stack([np.where(ok, cols[f"{s}_acc"], np.nan) for s in SRC])
    cnt = (~np.isnan(acc)).sum(0)
    cols["err"] = np.where(cnt > 0, np.nansum(1 - acc, axis=0) / np.maximum(cnt, 1), np.nan)
    cols["viol"] = fmax(*(cols[f"{s}_{k}"] for s in SRC for k in ("mono", "excl")))
    oy = np.stack([cols[f"{s}_oth_yes"] for s in SRC])
    oth = np.where(np.isnan(oy), 0, oy).mean(0)
    cols["oth_yes"] = np.where(g.OV.sum(0) >= cfg["min_cells"], oth, np.nan)
    cols["badness"] = fmax(cols["err"], cols["disagree3"], cols["viol"], cols["oth_yes"])
    cols["damage"] = z(cols["eig_bits"]) * z(cols["badness"])
    cols["mislabelled"] = ((z(cols["err"]) >= cfg["err_flag"]) | (z(cols["viol"]) >= cfg["viol_flag"])
                           | (z(cols["oth_yes"]) >= cfg["other_yes_flag"]))
    cols["hedge_unk"] = fmax(*(z(cols[f"{s}_hedge"]) + z(cols[f"{s}_unk"]) for s in SRC))
    cols["ill_posed"] = ((z(cols["disagree3"]) >= cfg["disagree_flag"]) | (cols["hedge_unk"] >= cfg["hedge_flag"])
                         | (cols["yes_mean"] <= cfg["const_lo"]) | (cols["yes_mean"] >= cfg["const_hi"])
                         | ((d.kind == "numeric") & (z(cols["fact_cover"]) < cfg["min_cover"])))
    tab: dict[str, list[Any]] = {k: v if isinstance(v, list) else np.asarray(v).tolist() for k, v in cols.items()}
    return pl.DataFrame(tab).with_columns(
        pl.col("damage").rank("ordinal", descending=True).cast(pl.Int64).alias("damage_rank"))


def group_rows(d: Data, label: str, G: B) -> list[dict[str, Any]]:
    return [{"group": label, "source": s, **{k: float(v) for k, v in metrics(d.S[s], d.g, G, None).items()}}
            for s in (*SRC, "theta")]


def examples(d: Data, q: pl.DataFrame, cfg: Any) -> list[str]:
    S, g, n = d.S, d.g, d.ents.height
    sl = d.ents["sitelinks"].fill_null(0).to_numpy()
    out = ["## Worst questions with example entities", "",
           "Columns: wd = Wikidata (Y/N claim, `abs+other` = no claim but another value for the property, `abs` = no "
           "claim); llm / llm_b / player answers (Y yes, y probably, ? unknown, n probably not, N no, - none); theta. "
           "Entities are chosen by most sources wrong against Wikidata, then source disagreement, then sitelinks, "
           "one per distinct answer pattern first.", ""]
    for r in q.sort("damage", descending=True).head(cfg["top_examples"]).iter_rows(named=True):
        j = int(r["question_id"])
        wd = g.Wy[:, j] | g.Wn[:, j]
        wrong = sum(((S[s].Y[:, j] != g.Wy[:, j]) & S[s].C[:, j] & wd) | (S[s].Y[:, j] & g.OV[:, j]) for s in SRC)
        dis = np.array([len({int(d.ans[s][i, j]) // 3 for s in SRC if S[s].C[i, j]}) > 1 for i in range(n)])
        sc = np.where(d.app[:, j], 1e6 * np.asarray(wrong, np.float64) + 1e3 * dis + sl, -1.0)
        status = ["Y" if g.Wy[i, j] else "N" if g.Wn[i, j] else "abs+other" if g.OV[i, j] else "abs" if g.Ab[i, j]
                  else "-" for i in range(n)]
        pat = [(status[i], *(int(d.ans[s][i, j]) for s in SRC)) for i in range(n)]
        seen: set[tuple[Any, ...]] = set()
        first: list[int] = []
        rest: list[int] = []
        order = np.argsort(-sc, kind="stable")
        for i in (int(x) for x in order if sc[x] >= 0):
            (rest if pat[i] in seen else first).append(i)
            seen.add(pat[i])
        pick: list[int] = (first + rest)[: cfg["n_examples"]]
        tab = pl.DataFrame([{"entity": f"{d.ents['label'][i]} ({d.cat[i]})", "wd": status[i],
                             **{s: LETTER[int(d.ans[s][i, j])] for s in SRC}, "theta": float(d.theta[i, j])}
                            for i in pick])
        out += [f"### #{r['damage_rank']} {r['text']}", f"`{r['question_key']}` damage {r['damage']:.3f}, "
                f"eig {r['eig_bits']:.3f} bits, err {fmt(r['err'])}, oth_yes {fmt(r['oth_yes'])}, "
                f"viol {fmt(r['viol'])}, disagree3 {fmt(r['disagree3'])}", "", md(tab), ""]
    return out


def definitions(cfg: Any, n_truth: int, m: int) -> list[str]:
    return [
        "## Definitions", "",
        "- Yes = answer yes or probably; no = no or probably not; committed = not unknown. theta is binarized at 0.5 "
        "(exactly 0.5 = uncommitted).",
        "- acc = agreement with real Wikidata claims on committed cells. recall = yes-rate given Wikidata yes; fpr = "
        "yes-rate given Wikidata no. Categorical questions only carry Wikidata yes claims, so their acc equals recall.",
        "- abs_yes = yes-rate where Wikidata has no matching claim; oth_yes = same, restricted to entities that "
        "do have another value for the property. Caveat: for multi-valued properties (membership, occupation, type) a "
        "missing "
        "claim is often Wikidata incompleteness, so oth_yes is weak evidence there and strong only for single-valued "
        "families (country, continent).",
        "- theta overrides the LLM with the Wikidata claim, so its acc/recall/fpr against Wikidata are 1 by "
        "construction; its abs_yes / oth_yes (LLM-only cells) are the informative part. theta has no hedge notion.",
        "- Threshold direction is inferred from the question text: `before|under|below|younger|earlier` means a "
        "smaller threshold is stricter, `over|more than|taller|above` a larger one is. A violation is yes at the "
        "stricter threshold with no at the looser one, counted per entity and family.",
        "- Mutual exclusion: categorical questions sharing a pid. A family is exclusive when at most "
        f"{cfg['excl_wd_max']:.0%} of the entities Wikidata gives a yes in the family have two or more. "
        "excl = share of a question's yes cells where the entity is also yes on another family question.",
        "- disagree3 = share of cells where llm, llm_b and player all committed and are not unanimous. hedge_unk = max "
        "over sources of (probably + unknown) share. eig_bits = max over applicable categories of the expected "
        "information gain under a uniform belief over that category, using theta and the model emission matrix.",
        f"- badness = max(err, disagree3, viol, oth_yes) over those available (oth_yes is the mean over sources); "
        f"damage = eig_bits * badness. mislabelled: err >= {cfg['err_flag']}, viol >= {cfg['viol_flag']} or oth_yes >= "
        f"{cfg['other_yes_flag']}. ill_posed: disagree3 >= {cfg['disagree_flag']}, hedge_unk >= {cfg['hedge_flag']}, "
        f"mean yes-rate <= {cfg['const_lo']} or >= {cfg['const_hi']}, or numeric with fact_cover < {cfg['min_cover']}.",
        f"- {n_truth} of {m} questions have at least {cfg['min_cells']} Wikidata claim cells; the others (mostly "
        "manual questions) have no accuracy ground truth and are judged on disagreement only.", ""]


def main() -> None:
    cfg, mcfg = config.load("labeling.yaml")["audit"], config.load("model.yaml")
    d = load(mcfg)
    fam = families(d, cfg)
    q = question_table(d, cfg, fam)
    out_t = config.ROOT / cfg["out_table"]
    out_t.parent.mkdir(parents=True, exist_ok=True)
    q.write_parquet(out_t)

    app, S, text, m = d.app, d.S, d.qs["text"].to_list(), d.qs.height
    mono_v = {s: mono(x, fam.num) for s, x in (S | {"wikidata": d.wd}).items()}
    qsrc = d.qs["source"].to_numpy()
    by_cat = [r for c in CATEGORIES for r in group_rows(d, c, app & (d.cat == c)[:, None])]
    by_kind = [r for k in ("boolean", "categorical", "numeric") for r in group_rows(d, k, app & (d.kind == k)[None, :])]
    by_kind += [r for k in ("manual", "wikidata_template") for r in group_rows(d, k, app & (qsrc == k)[None, :])]
    allm = [{k: v for k, v in r.items() if k != "group"} for r in group_rows(d, "all", app)]
    pair = [{"pair": f"{a} vs {b}", "agree": float(rate((S[a].Y == S[b].Y) & S[a].C & S[b].C,
                                                      S[a].C & S[b].C, None)), "cells": int((S[a].C & S[b].C).sum())}
            for a, b in PAIRS]
    tri = S["llm"].C & S["llm_b"].C & S["player"].C
    uni = (S["llm"].Y == S["llm_b"].Y) & (S["llm_b"].Y == S["player"].Y)
    pair.append({"pair": "unanimous (llm, llm_b, player)", "agree": float(rate(uni & tri, tri, None)),
                 "cells": int(tri.sum())})
    nrows: list[dict[str, Any]] = []
    for f in fam.num:
        row: dict[str, Any] = {"pid": d.pids[f[0]], "n_q": len(f),
                               "stricter": "smaller T" if direction(text[f[0]]) else "larger T"}
        for s in (*SRC, "theta", "wikidata"):
            c = (d.wd if s == "wikidata" else S[s]).C[:, f].sum(1) >= 2
            row[s] = float(mono_v[s][:, f].any(1).sum() / max(c.sum(), 1))
        nrows.append(row)
    xrows: list[dict[str, Any]] = []
    for f, e, mu in zip(fam.cat, fam.wd_ent, fam.wd_multi, strict=True):
        row = {"pid": d.pids[f[0]], "n_q": len(f), "wd_ents_with_yes": e, "wd_multi_share": mu,
               "exclusive": f in fam.excl}
        for s in SRC:
            y = S[s].Y[:, f].sum(1)
            row[s] = float((y >= 2).sum() / max((y >= 1).sum(), 1))
        xrows.append(row)
    ncols = ["text", "wd_yes_rate", "llm_yes", "llm_b_yes", "player_yes", "llm_acc", "llm_b_acc", "player_acc",
             "llm_mono", "llm_b_mono", "player_mono"]
    flags = q.group_by("mislabelled", "ill_posed").len()
    nflag = {(a, b): c for a, b, c in flags.iter_rows()}
    tc = ["damage_rank", "text", "kind", "eig_bits", "err", "oth_yes", "viol", "disagree3", "hedge_unk", "yes_mean",
          "damage", "mislabelled", "ill_posed"]
    ill = q.filter(pl.col("ill_posed")).sort("eig_bits", descending=True).head(cfg["top_rank"]).select(
        ["text", "kind", "eig_bits", "disagree3", "hedge_unk", "yes_mean", "fact_cover", "damage"])
    top = q.sort("damage", descending=True).head(cfg["top_rank"]).select(tc)
    num_q = q.filter(pl.col("kind") == "numeric").select(ncols)
    lines = [
        "# Label audit", "", "Generated by `python -m aki.labeling.audit`; offline, from data/processed/full. "
        f"Per-question table: {cfg['out_table']}", "", *definitions(cfg, int(q["has_truth"].sum()), m),
        "## Summary by source", "", md(pl.DataFrame(allm)), "", "## By entity category and source", "",
        md(pl.DataFrame(by_cat)), "", "## By question kind and source", "", md(pl.DataFrame(by_kind)), "",
        "## Pairwise agreement", "", md(pl.DataFrame(pair)), "",
        "## Numeric threshold families: share of entities violating monotonicity", "",
        "Denominator: entities with two or more committed answers in the family.", "",
        md(pl.DataFrame(nrows, infer_schema_length=None)), "",
        "## Numeric questions: yes-rate against Wikidata", "", md(num_q), "",
        "## Categorical families: share of entities with two or more yes", "",
        "Denominator: entities with at least one yes in the family.", "",
        md(pl.DataFrame(xrows, infer_schema_length=None)), "",
        "## Most redundant questions (max abs theta correlation within a category)", "",
        md(q.sort("red_corr", descending=True).head(cfg["top_rank"] // 2).select(["text", "red_corr", "red_with"])), "",
        "## Question flags", "", f"mislabelled and ill-posed: {nflag.get((True, True), 0)}; mislabelled only: "
        f"{nflag.get((True, False), 0)}; ill-posed only: {nflag.get((False, True), 0)}; neither: "
        f"{nflag.get((False, False), 0)}.", "", f"## Damage ranking (top {cfg['top_rank']})", "", md(top), "",
        f"## Most informative ill-posed questions (top {cfg['top_rank']})", "", md(ill), "", *examples(d, q, cfg)]
    out_m = config.ROOT / cfg["out_md"]
    out_m.parent.mkdir(parents=True, exist_ok=True)
    out_m.write_text("\n".join(lines) + "\n")
    print(f"wrote {out_m} and {out_t}")


if __name__ == "__main__":
    main()
