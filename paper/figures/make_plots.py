"""Writes the paper's data plots (pgfplots for the main figures, plain TikZ for the rest) from the pinned paper runs'
pooled replicate traces (planning/05), the same runs `make paper-reduce` reads. Intervals are target-clustered
bootstraps. Run from the repo root after `make scc-pull`: `AKI_RUN_DATE=<run date> .venv/bin/python
paper/figures/make_plots.py`."""

import json
import math
import os
import re
from itertools import pairwise
from pathlib import Path

import numpy as np
import polars as pl

from aki.eval.stats import cluster_diff

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
RUNS = Path(os.environ.get("AKI_RUNS_DIR") or ROOT / "train/runs")
DAY = os.environ.get("AKI_RUN_DATE")
W, H = 6.0, 4.1  # plot area in cm


def run_dirs(study: str, kind: str = "eval-full") -> list[Path]:
    """Finished replicates `<date>-<kind>-<study>-r<k>` of one date (AKI_RUN_DATE, else the latest that has any)."""
    ds = [d for d in sorted(RUNS.glob(f"{DAY or '*'}-{kind}-{study}-r*")) if (d / "metrics.json").exists()]
    if not ds:
        raise FileNotFoundError(f"no {kind}-{study} replicates in {RUNS} for {DAY or 'any date'}")
    last = max(d.name[:10] for d in ds)
    return [d for d in ds if d.name.startswith(last)]


def pooled(study: str, targets: str | None = None, rho: float | None = None, kind: str = "eval-full") -> pl.DataFrame:
    """Every replicate's games, tagged r; pairs across systems and runs are (r, target, rep)."""
    t = pl.concat(pl.read_parquet(d / "artifacts/traces.parquet").with_columns(
        r=pl.lit(int(re.search(r"-r(\d+)$", d.name)[1]))) for d in run_dirs(study, kind))  # type: ignore[index]
    return t.filter(*([pl.col("targets") == targets] if targets else []), *([pl.col("rho") == rho] if rho is not None
                                                                           else []))


def level(g: pl.DataFrame) -> tuple[float, float, float]:
    """Success with a target-clustered 95% CI."""
    tg, x = g["target"].to_numpy().astype(np.int64), g["ok"].to_numpy().astype(np.float64)
    d = cluster_diff(tg, np.zeros_like(x), x, 10000, 0)
    return float(d["diff"]), float(d["diff_ci"][0]), float(d["diff_ci"][1])


def metrics_of(study: str) -> dict:
    return json.loads((run_dirs(study)[0] / "metrics.json").read_text())


class Axes:
    def __init__(self, x: tuple[float, float], y: tuple[float, float], w: float = W, h: float = H):
        (self.x0, self.x1), (self.y0, self.y1), self.w, self.h, self.out = x, y, w, h, list[str]()

    def X(self, v: float) -> float:
        return (v - self.x0) / (self.x1 - self.x0) * self.w

    def Y(self, v: float) -> float:
        return (v - self.y0) / (self.y1 - self.y0) * self.h

    def frame(self, xt: list[tuple[float, str]], yt: list[tuple[float, str]], xl: str, yl: str, grid: bool = True):
        o = self.out
        for v, s in xt:
            if grid:
                o.append(rf"\draw[gridc] ({self.X(v):.3f},0) -- ({self.X(v):.3f},{self.h});")
            o.append(rf"\draw ({self.X(v):.3f},0) -- ({self.X(v):.3f},-0.06) node[below,font=\scriptsize] {{{s}}};")
        for v, s in yt:
            if grid:
                o.append(rf"\draw[gridc] (0,{self.Y(v):.3f}) -- ({self.w},{self.Y(v):.3f});")
            o.append(rf"\draw (0,{self.Y(v):.3f}) -- (-0.06,{self.Y(v):.3f}) node[left,font=\scriptsize] {{{s}}};")
        o.append(rf"\draw[thin] (0,0) rectangle ({self.w},{self.h});")
        o.append(rf"\node[font=\footnotesize] at ({self.w / 2},-0.62) {{{xl}}};")
        o.append(rf"\node[font=\footnotesize,rotate=90] at (-0.85,{self.h / 2}) {{{yl}}};")

    def line(self, pts: list[tuple[float, float]], style: str, mark: str | None = None, step: bool = False):
        if step:
            pts = [p for (a, b), (c, _) in zip(pts, pts[1:] + [pts[-1]]) for p in ((a, b), (c, b))]
        path = " -- ".join(f"({self.X(a):.3f},{self.Y(b):.3f})" for a, b in pts)
        self.out.append(rf"\draw[{style}] {path};")
        if mark:
            self.out += [rf"\node[{mark}] at ({self.X(a):.3f},{self.Y(b):.3f}) {{}};" for a, b in pts]

    def errbar(self, x: float, lo: float, hi: float, style: str, cap: float = 0.06):
        X, a, b = self.X(x), self.Y(lo), self.Y(hi)
        self.out.append(rf"\draw[{style}] ({X - cap:.3f},{a:.3f}) -- ({X + cap:.3f},{a:.3f}) "
                        rf"({X:.3f},{a:.3f}) -- ({X:.3f},{b:.3f}) ({X - cap:.3f},{b:.3f}) -- ({X + cap:.3f},{b:.3f});")

    def legend(self, items: list[tuple[str, str, str | None]], at: str, anchor: str):
        rows = r" \\ ".join(
            rf"\tikz[baseline=-0.6ex]{{\draw[{s}] (0,0) -- (0.45,0);"
            + (rf"\node[{m}] at (0.225,0) {{}};" if m else "") + rf"}} & {lab}" for lab, s, m in items)
        self.out.append(rf"\node[anchor={anchor},fill=white,fill opacity=0.9,text opacity=1,draw=black!25,"
                        rf"inner sep=2pt,font=\scriptsize] at {at} {{\begin{{tabular}}{{@{{}}c@{{\,}}l@{{}}}}"
                        rf"{rows}\end{{tabular}}}};")

    def write(self, name: str):
        (OUT / f"{name}.tex").write_text("\\begin{tikzpicture}\n" + "\n".join(self.out) + "\n\\end{tikzpicture}\n")


SYS = [("Full", "Ours (v6)", "c1,very thick"), ("B4 half-split question", "B4 half-split", "c2,thick"),
       ("B3 hard elimination", "B3 elimination", "c3,thick,dashed"), ("B0 random question", "B0 random", "black!45,thick,densely dotted")]
ASK = [("free-qwen3_32b", "LLM asker free (qwen3:32b)", "qwen3:32b asks (free text)", "c4,very thick"),
       ("free-qwen3_8b", "LLM asker free (qwen3:8b)", "qwen3:8b asks (free text)", "c5,thick"),
       ("bank-qwen3_8b", "LLM asker bank (qwen3:8b)", "qwen3:8b asks (our bank)", "c6,thick,dashed")]
RHOS = (0.0, 0.1, 0.2)


def coords(pts: list[tuple[float, float]]) -> str:
    return " ".join(f"({a:.4g},{b:.4f})" for a, b in pts)


def pgf(name: str, body: str):
    (OUT / f"{name}.tex").write_text(f"% Generated by make_plots.py {name}; do not edit.\n\\begin{{tikzpicture}}\n{body}\n"
                                     "\\end{tikzpicture}\n")


def paired(t: pl.DataFrame, alt: str, ours: str = "Full") -> dict:
    """Ours minus alt on (r, game)-paired games, target-clustered bootstrap."""
    j = t.filter(pl.col("system") == ours).select("r", "game", "target", a="ok").join(
        t.filter(pl.col("system") == alt).select("r", "game", b="ok"), on=["r", "game"])
    assert j.height == t.filter(pl.col("system") == ours).height, f"{alt}: unpaired games"
    return cluster_diff(j["target"].to_numpy().astype(np.int64), *(j[c].to_numpy().astype(np.float64) for c in "ba"),
                        10000, 0)


def hero_plot():
    # engines: paper-canonical (5 x 1,000 games per point); askers: their own runs (n per point in the caption)
    can = pooled("paper-canonical")
    series = [(lab, sty, can.filter(pl.col("system") == s)) for s, lab, sty in SYS[:1]]
    series += [("Ours, qwen3-only $\\theta$", "c1,thick,dashed", can.filter(pl.col("system") == "qwen-only theta"))]
    series += [(lab, sty, can.filter(pl.col("system") == s)) for s, lab, sty in SYS[1:]]
    series += [(lab, sty, pooled(k, kind="guesser").filter(pl.col("system") == s)) for k, s, lab, sty in ASK]
    out = [r"\begin{groupplot}[aki, group style={group size=2 by 1, horizontal sep=0.9cm, y descriptions at=edge left},"
           r" width=7.4cm, height=5.6cm, xmin=-0.015, xmax=0.215, ymin=0, ymax=0.88, xtick={0,0.1,0.2},"
           r" xticklabels={0,0.1,0.2}, xlabel={answer noise $\rho$}]"]
    for i, tg in enumerate(("popularity", "uniform")):
        out.append(rf"\nextgroupplot[title={{{'Popularity-weighted' if tg == 'popularity' else 'Uniform'} targets}}"
                   + (", ylabel={success rate}, legend columns=4, legend to name=heroleg,"
                      r" legend style={/tikz/every even column/.append style={column sep=6pt}}]" if i == 0 else "]"))
        for lab, sty, g in series:
            lv = [(r, *level(g.filter(pl.col("targets") == tg, pl.col("rho") == r))) for r in RHOS]
            col = sty.split(",")[0]
            out.append(rf"\addplot[fill={col}, fill opacity=0.13, draw=none, forget plot] coordinates "
                       f"{{{coords([(r, lo) for r, _, lo, _ in lv] + [(r, hi) for r, _, _, hi in lv[::-1]])}}} -- cycle;")
            out.append(rf"\addplot[{sty}, mark=*, mark size=1.3pt, mark options={{solid}}] coordinates "
                       f"{{{coords([(r, m) for r, m, _, _ in lv])}}};" + (rf" \addlegendentry{{{lab}}}" if i == 0 else ""))
    pgf("plot_hero", "\n".join(out) + "\n\\end{groupplot}")


def frontier_plot():
    can = pooled("paper-canonical", "popularity", 0.1)
    pts = [("Full", "ours (v6)", "c1", "south east"), ("qwen-only theta", "ours, qwen3-only $\\theta$", "c1", "north west"),
           ("Full, t_max 20", "ours, 20-question cap", "c1", "east"), ("B4 half-split question", "half-split", "c2", "west"),
           ("B3 hard elimination", "elimination", "c3", "west"), ("B0 random question", "random questions", "black!60", "north east")]
    rows = [(lab, col, anc, g) for s, lab, col, anc in pts for g in [can.filter(pl.col("system") == s)]]
    rows += [(lab, sty.split(",")[0], anc, pooled(k, "popularity", 0.1, "guesser").filter(pl.col("system") == s))
             for (k, s, lab, sty), anc in zip(ASK, ("east", "south west", "west"))]
    out = [r"\begin{axis}[aki, width=8.6cm, height=6.2cm, xmin=8, xmax=42, ymin=0, ymax=0.85,"
           r" xlabel={questions per game (mean, all games)}, ylabel={success rate}, clip=false]"]
    for lab, col, anc, g in rows:
        m, lo, hi = level(g)
        q = float(g["turns"].mean())
        out.append(rf"\addplot[only marks, mark=*, mark size=2pt, {col}, error bars/.cd, y dir=both, y explicit,"
                   rf" error bar style={{{col}}}] coordinates {{({q:.2f},{m:.4f}) += (0,{hi - m:.4f}) -= (0,{m - lo:.4f})}};")
        out.append(rf"\node[anchor={anc}, font=\scriptsize, text={col}, inner sep=3pt] at (axis cs:{q:.2f},{m:.4f}) {{{lab}}};")
    pgf("plot_frontier", "\n".join(out) + "\n\\end{axis}")


FOREST = [("(a) Engine", [("B3 hard elimination", "soft update vs hard elimination"), ("B4 half-split question", "EIG vs half-split"),
                          ("Full, t_max 20", "30 vs 20 questions"), ("Full, t_max 25", "30 vs 25 questions"),
                          ("Full, gamma=0", r"popularity prior vs uniform"), ("Full, fitted C", r"hand-set vs fitted $C$")]),
          ("(b) Knowledge base", [("v4 bundle", "v6 vs previous release (v4)"), ("DS (4 sources)", "averaging vs Dawid--Skene"),
                                  ("Calibrated c", "averaging vs calibrated map"), ("-qwen (llama+gemma+judge)", "with vs without qwen3"),
                                  ("-llama (qwen+gemma+judge)", "with vs without llama3.1"),
                                  ("-gemma (qwen+llama+judge)", "with vs without gemma2"), ("-judge", "with vs without judge"),
                                  ("Full, all questions", "282 audited vs all 335 questions")])]


def forest_plot():
    t, rows, y = pooled("paper-canonical", "popularity", 0.1), [], 0
    for head, items in FOREST:
        rows.append((y, head, None)); y += 1
        for s, lab in items:
            rows.append((y, lab, paired(t, s))); y += 1
    def cls(d: dict) -> str:  # 95% CI clear of 0, else equivalent at +-2 points by TOST (90% CI), else inconclusive
        lo, hi = d["diff_ci"]
        return "c1" if lo > 0 else "c4" if hi < 0 else "black!45" if -0.02 < d["diff_ci90"][0] and d["diff_ci90"][1] < 0.02 else "c2"
    out = [rf"\begin{{axis}}[aki, width=9.5cm, height={0.42 * y + 1.2:.2f}cm, y dir=reverse, ymin=-0.6, ymax={y - 0.4},"
           r" xmin=-6, xmax=24, xtick={-5,0,5,10,15,20}, ytick={" + ",".join(str(i) for i, _, d in rows) + "},"
           r" yticklabels={" + ",".join(rf"\textbf{{{lab}}}" if d is None else lab for _, lab, d in rows) + "},"
           r" ymajorgrids=false, xlabel={our choice minus the alternative (points, 95\% CI)}, clip=false]",
           r"\addplot[fill=black!7, draw=none, forget plot] coordinates {(-2,-0.6) (2,-0.6) (2," + f"{y - 0.4}) (-2,{y - 0.4})" + "} -- cycle;",
           rf"\draw[black!55] (axis cs:0,-0.6) -- (axis cs:0,{y - 0.4});"]
    for i, _, d in rows:
        if d is None:
            continue
        m, (lo, hi) = 100 * d["diff"], (100 * v for v in d["diff_ci"])
        col = cls(d)
        out.append(rf"\addplot[only marks, mark=*, mark size=1.8pt, {col}, error bars/.cd, x dir=both, x explicit,"
                   rf" error bar style={{{col}, thick}}] coordinates {{({m:.2f},{i}) += ({hi - m:.2f},0) -= ({m - lo:.2f},0)}};")
        out.append(rf"\node[anchor=west, font=\scriptsize] at (axis cs:24.3,{i}) {{${m:+.1f}$}};")
    pgf("plot_forest", "\n".join(out) + "\n\\end{axis}")


def waterfall_plot():
    t = pooled("paper-canonical", "popularity", 0.1)
    s = {k: float(g["ok"].mean()) for (k,), g in t.group_by("system")}
    def panel(steps: list[tuple[str, str, str | None]], title: str, ylab: bool) -> list[str]:
        out = [rf"\nextgroupplot[title={{{title}}}, xmin=-0.6, xmax={len(steps) - 0.4}, xtick={{{','.join(map(str, range(len(steps))))}}},"
               r" xticklabels={" + ",".join(f"{{{lab}}}" for lab, _, _ in steps) + "}, xticklabel style={align=center, text width=1.3cm, font=\\scriptsize}"
               + (", ylabel={success rate}]" if ylab else "]")]
        prev = None
        for x, (_, sysname, base) in enumerate(steps):
            top = s[sysname]
            if base is None or x == len(steps) - 1:
                lo, col, txt = 0.0, "c1!55" if x == len(steps) - 1 else "black!30", f"{top:.3f}"
            else:
                d = paired(t, base, sysname)
                lo, col = s[base], "c3!70" if top >= s[base] else "c4!70"
                txt = rf"${100 * d['diff']:+.1f}$\\[-1pt]{{\tiny[{100 * d['diff_ci'][0]:.1f}, {100 * d['diff_ci'][1]:.1f}]}}"
            out.append(rf"\draw[fill={col}, draw=black!50] (axis cs:{x - 0.32},{lo:.4f}) rectangle (axis cs:{x + 0.32},{top:.4f});")
            out.append(rf"\node[anchor=south, font=\scriptsize, align=center] at (axis cs:{x},{max(top, lo):.4f}) {{{txt}}};")
            if prev is not None:
                out.append(rf"\draw[black!40, densely dashed] (axis cs:{x - 1 + 0.32},{prev:.4f}) -- (axis cs:{x - 0.32},{prev:.4f});")
            prev = top
        return out
    a = [("v4 as served", "v4 bundle", None), ("+ v6 prior, questions", "v4 theta @ v6 knobs", "v4 bundle"),
         ("+ v6 $\\theta$", "Full", "v4 theta @ v6 knobs"), ("v6", "Full", None)]
    b = [("qwen3 + judge\\\\(DS)", "DS qwen+judge", None), ("averaged", "Raw qwen+judge", "DS qwen+judge"),
         ("+ gemma2", "-llama (qwen+gemma+judge)", "Raw qwen+judge"), ("+ llama3.1", "Full", "-llama (qwen+gemma+judge)"),
         ("v6", "Full", None)]
    out = [r"\begin{groupplot}[aki, group style={group size=2 by 1, horizontal sep=0.5cm, y descriptions at=edge left},"
           r" height=5.4cm, ymin=0.55, ymax=0.80, ymajorgrids=true, xmajorgrids=false]"]
    out[0] = out[0].replace("height", "width=7.6cm, height")
    pgf("plot_waterfall", "\n".join(out + panel(a, "(a) v4 $\\to$ v6", True) + panel(b, "(b) building $\\theta$ at v6 settings", False))
        + "\n\\end{groupplot}")


def traces_plots():
    t = pooled("paper-canonical", "popularity", 0.1)
    common = r"aki, width=7.4cm, height=5.4cm, legend style={at={(0.03,0.97)}, anchor=north west}"
    cum = [rf"\begin{{axis}}[{common}, xmin=0, xmax=40, ymin=0, ymax=0.8, xtick={{0,5,...,40}},"
           r" xlabel={questions asked before the winning guess}, ylabel={cumulative success}]"]
    rk = [rf"\begin{{axis}}[{common}, xmin=0, xmax=30,"
          r" ymode=log, ymin=1, ymax=600, log basis y=10, xlabel={questions answered}, ylabel={median target rank $+1$}]"]
    for s, lab, sty in SYS:
        g = t.filter(pl.col("system") == s)
        ok, tu, R = g["ok"].to_numpy(), g["turns"].to_numpy(), g["ranks"].to_list()
        cum.append(rf"\addplot[{sty}, const plot] coordinates {{{coords([(k, float(((tu <= k) & ok).mean())) for k in range(41)])}}};"
                   rf" \addlegendentry{{{lab}}}")
        med = [float(np.median([r[k] if k < len(r) else (0 if o else r[-1]) for r, o in zip(R, ok)])) for k in range(31)]
        rk.append(rf"\addplot[{sty}] coordinates {{{coords([(k, v + 1) for k, v in enumerate(med)])}}};")
    pgf("plot_cumulative", "\n".join(cum) + "\n\\end{axis}")
    pgf("plot_rank", "\n".join(rk) + "\n\\end{axis}")


def corpus_plot():
    t = pooled("paper-corpus", "popularity", 0.1)
    ents = pl.read_parquet(ROOT / "data/processed/full/entities.parquet")
    rank = np.argsort(np.argsort(-ents["sitelinks"].to_numpy(), kind="stable"))  # run.py's corpus_n cut
    key = ["r", "target", "rep"]
    f = t.filter(pl.col("system") == "Full").select(*key, ok_full="ok")
    sc = []
    for k in (100, 200, 400, 800, 1200):
        g = t.filter(pl.col("system") == f"Full, corpus top {k}").join(f, on=key)
        c = g.filter(pl.Series(rank < k).gather(g["target"]))
        tg = c["target"].to_numpy().astype(np.int64)
        a, b = (c[k].to_numpy().astype(np.float64) for k in ("ok_full", "ok"))
        d = cluster_diff(tg, a, b, 10000, 0)
        sc.append({"corpus_n": k, "coverage": c.height / g.height, "success_covered": float(c["ok"].mean()),
                   "full_covered": float(c["ok_full"].mean()), "diff_covered": d["diff"], "diff_ci": d["diff_ci"]})
    full = float(f["ok_full"].mean())
    pts_n = [(s["corpus_n"], s["success_covered"]) for s in sc if s["corpus_n"] != 1200] + [(ents.height, full)]
    drops = [100 * (a - b) for (_, a), (_, b) in pairwise(pts_n)]  # per doubling: 100 200 400 800 then full
    (OUT / "plot_macros_corpus.tex").write_text("% Generated by make_plots.py corpus_plot; do not edit.\n"
                                                f"\\newcommand{{\\CorpusDropMin}}{{{min(drops):.1f}}}\n"
                                                f"\\newcommand{{\\CorpusDropMax}}{{{max(drops):.1f}}}\n")
    ax = Axes((math.log2(80), math.log2(2000)), (0, 1.0))
    ax.frame([(math.log2(n), f"{n:,}".replace(",", "{,}")) for n in (100, 200, 400, 800, 1585)],
             [(v / 10, f"{v / 10:.1f}") for v in range(0, 11, 2)], "corpus size $n$ (log scale)", "rate")
    pts = [(math.log2(s["corpus_n"]), s) for s in sc]
    ax.line([(x, s["success_covered"]) for x, s in pts] + [(math.log2(ents.height), full)], "c1,very thick", "mk1")
    ax.line([(x, s["full_covered"]) for x, s in pts], "c2,thick,dashed", "mk2")
    ax.line([(x, s["coverage"]) for x, s in pts] + [(math.log2(ents.height), 1.0)], "c4,thick,densely dotted", "mk4")
    for x, s in pts:
        ax.errbar(x, s["success_covered"] - (s["diff_covered"] - s["diff_ci"][0]),
                  s["success_covered"] + (s["diff_ci"][1] - s["diff_covered"]), "c1,thin", 0.0)
    ax.legend([("covered success, $n$-entity prior", "c1,very thick", "mk1"),
               ("full model, same games", "c2,thick,dashed", "mk2"),
               ("target coverage", "c4,thick,densely dotted", "mk4")], f"({W - 0.1},0.1)", "south east")
    ax.write("plot_corpus")


def flip_plot():
    # paper-oracle-t20: oracle theta = raw map of granite's answers, a keyed share mirrored (pop, rho 0, 20 questions)
    t = pooled("paper-oracle-t20", "popularity", 0.0)
    lv = {s: level(g)[0] for (s,), g in t.group_by("system")}
    flips = [(100 * p, lv[f"oracle flip {p:g}"]) for p in (0.0, 0.02, 0.05, 0.1, 0.15, 0.2)]
    dis = 100 * (1 - metrics_of("paper-tuneset")["label_quality"]["player"]["Full"]["agreement"])
    ax = Axes((-0.5, 21), (0, 1.05))
    ax.frame([(v, str(v)) for v in (0, 2, 5, 10, 15, 20)], [(v / 10, f"{v / 10:.1f}") for v in range(0, 11, 2)],
             r"cells flipped in the oracle $\theta$ (\%)", "success")
    ax.line(flips, "c1,very thick", "mk1")
    ax.out.append(rf"\node[mk3,minimum size=5pt] at ({ax.X(dis):.3f},{ax.Y(lv['Full']):.3f}) {{}};")
    ax.out.append(rf"\node[anchor=north east,font=\scriptsize,align=right] at ({ax.X(dis - 0.2):.3f},"
                  rf"{ax.Y(lv['Full'] - 0.02):.3f}) {{v6 $\theta$: {dis:.1f}\% firm-cell\\disagreement, {lv['Full']:.3f}}};")
    ax.legend([("oracle $\\theta$ with random flips", "c1,very thick", "mk1")], f"({W - 0.1},{H - 0.1})", "north east")
    ax.write("plot_flip")


def full_table():
    t = pooled("paper-canonical")
    get = {k: {"success": float(g["ok"].mean()), "questions_all": float(g["turns"].mean())}
           for k, g in t.group_by("system", "targets", "rho")}
    conds = [(t, r) for t in ("popularity", "uniform") for r in (0.0, 0.1, 0.2)]
    tex = {"Full, gamma=0": r"Full, $\gamma=0$", "Full, t_max 20": r"Full, $t_{\max}=20$",
           "Full, t_max 25": r"Full, $t_{\max}=25$", "Calibrated c": r"Calibrated $c$", "Full, fitted C": r"Full, fitted $C$",
           "Ensemble llm+llm_b": r"Ensemble \texttt{llm}+\texttt{llm\_b}", "Full, no claude labels": "Full, no judge labels"}
    (OUT / "tab_full_v6.tex").write_text("".join(
        " & ".join([tex.get(s, s), *(f"{get[(s, t, r)]['success']:.3f}" for t, r in conds),
                    f"{get[(s, 'popularity', 0.1)]['questions_all']:.1f}"]) + " \\\\\n"
        for s in dict.fromkeys(t["system"].to_list())))


def simswap_plot():
    # v6 knobs and keyed games; only the simulated player changes between the two dots (paper-leak-ladder vs canonical)
    def succ(study: str) -> dict[str, float]:
        return {s: float(g["ok"].mean()) for (s,), g in pooled(study, "popularity", 0.1).group_by("system")}
    llama, gran = succ("paper-leak-ladder"), succ("paper-canonical")
    rows = [("Ensemble llm+llm_b", r"raw average, qwen3 + llama3.1"), ("DS (4 sources)", "DS consensus, 4 sources"),
            ("Full", r"raw average, 4 sources (v6)"), ("Raw qwen+judge", "raw map, qwen3 + judge"),
            ("DS qwen+judge", "DS consensus, qwen3 + judge"), ("-llama (qwen+gemma+judge)", "raw average, no llama")]
    vals = [d[s] for s, _ in rows for d in (llama, gran)]
    lo, hi = 5 * math.floor(20 * min(vals) - 0.2), 5 * math.ceil(20 * max(vals) + 0.2)  # 5-point ticks around the data
    ax = Axes((lo / 100, hi / 100), (0, 6.9), w=6.4, h=4.4)
    ax.frame([(v / 100, f"{v / 100:.2f}") for v in range(lo, hi + 1, 5)], [], "success, popularity targets, $\\rho=0.1$",
             "")
    o = ax.out
    for i, (s, lab) in enumerate(rows):
        y = ax.Y(6.1 - i - (0.5 if i >= 3 else 0))
        a, b = llama[s], gran[s]
        o.append(rf"\node[anchor=east,font=\scriptsize] at (-0.08,{y:.3f}) {{{lab}}};")
        o.append(rf"\draw[black!45,thick] ({ax.X(b):.3f},{y:.3f}) -- ({ax.X(a):.3f},{y:.3f});")
        o.append(rf"\node[dot=c4,minimum size=5pt] at ({ax.X(a):.3f},{y:.3f}) {{}};")
        o.append(rf"\node[dot=c1,minimum size=5pt] at ({ax.X(b):.3f},{y:.3f}) {{}};")
        o.append(rf"\node[anchor=west,font=\scriptsize] at ({ax.w + 0.08:.3f},{y:.3f}) {{${100 * (b - a):+.1f}$}};")
    for y0, txt in ((6.6, "uses llama3.1 labels"), (3.1, "no llama3.1 labels")):
        o.append(rf"\node[anchor=west,font=\scriptsize\itshape,text=black!70] at (0.05,{ax.Y(y0):.3f}) {{{txt}}};")
    o.append(rf"\draw[black!30,dashed] (0,{ax.Y(3.3):.3f}) -- ({ax.w},{ax.Y(3.3):.3f});")
    o.append(rf"\node[anchor=south west,font=\scriptsize] at ({ax.w + 0.02:.3f},{ax.Y(6.55):.3f}) {{drop}};")
    ax.legend([("llama3.1 player (same family as two annotators)", "white", "mk4"),
               ("granite3.3 player (independent)", "white", "mk1")], f"({ax.w / 2},{ax.h + 0.12})", "south")
    ax.write("plot_simswap")


if __name__ == "__main__":
    import sys
    jobs = {f.__name__: f for f in (full_table, hero_plot, frontier_plot, forest_plot, waterfall_plot, traces_plots, corpus_plot, flip_plot,
                                    simswap_plot)}
    for name in sys.argv[1:] or list(jobs):
        jobs[name]()
