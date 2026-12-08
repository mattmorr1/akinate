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


SYS = [("Full", "Akinate", "c1,very thick"), ("B4 half-split question", "Half-split", "c2,thick"),
       ("B3 hard elimination", "Elimination", "c3,thick,dashed"), ("B0 random question", "Random questions", "black!45,thick,densely dotted")]
ASK = [("free-qwen3_32b", "LLM asker free (qwen3:32b)", "qwen3:32b asks (free text)", "c4,very thick"),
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
    # one answer channel per panel, popularity targets: engines read the dense answer table, free askers need the live player
    can, live, q = pooled("paper-canonical"), pooled("live", kind="guesser"), "Akinate, qwen3-only $\\theta$"
    ask = {s: (lab, sty, pooled(k, kind="guesser").filter(pl.col("system") == s))
           for k, s, lab, sty in [*ASK, ("free-qwen3_8b", "LLM asker free (qwen3:8b)", "qwen3:8b asks (free text)", "c6,thick")]}
    table = [(lab, sty, can.filter(pl.col("system") == s)) for s, lab, sty in SYS[:1]]
    table += [(q, "c1,thick,dashed", can.filter(pl.col("system") == "qwen-only theta"))]
    table += [(lab, sty, can.filter(pl.col("system") == s)) for s, lab, sty in SYS[1:]]
    table += [ask["LLM asker bank (qwen3:8b)"]]
    lv_sys = [(SYS[0][1], SYS[0][2], live.filter(pl.col("system") == "Full (live player)")),
              (q, "c1,thick,dashed", live.filter(pl.col("system") == "qwen-only theta (live player)")),
              ask["LLM asker free (qwen3:8b)"], ask["LLM asker free (qwen3:32b)"]]
    out = [r"\begin{groupplot}[aki, group style={group size=2 by 1, horizontal sep=0.9cm, y descriptions at=edge left},"
           r" width=7.4cm, height=5.6cm, xmin=-0.015, xmax=0.215, ymin=0, ymax=0.88, xtick={0,0.1,0.2},"
           r" xticklabels={0,0.1,0.2}, xlabel={answer noise $\rho$}]"]
    only_live = [(lab, sty) for lab, sty, _ in lv_sys if lab not in {t[0] for t in table}]
    for i, (title, series) in enumerate((("Answer table (bank questions)", table), ("Live player (free-text askers)", lv_sys))):
        out.append(rf"\nextgroupplot[title={{{title}}}"
                   + (", ylabel={success rate}, legend columns=4, legend to name=heroleg,"
                      r" legend style={/tikz/every even column/.append style={column sep=6pt}}]" if i == 0 else "]"))
        for lab, sty, g in series:
            lv = [(r, *level(g.filter(pl.col("targets") == "popularity", pl.col("rho") == r))) for r in RHOS]
            col = sty.split(",")[0]
            out.append(rf"\addplot[fill={col}, fill opacity=0.13, draw=none, forget plot] coordinates "
                       f"{{{coords([(r, lo) for r, _, lo, _ in lv] + [(r, hi) for r, _, _, hi in lv[::-1]])}}} -- cycle;")
            out.append(rf"\addplot[{sty}, mark=*, mark size=1.3pt, mark options={{solid}}"
                       + ("" if i == 0 else ", forget plot") + "] coordinates "
                       f"{{{coords([(r, m) for r, m, _, _ in lv])}}};" + (rf" \addlegendentry{{{lab}}}" if i == 0 else ""))
        out += [rf"\addlegendimage{{{sty}, mark=*, mark size=1.3pt, mark options={{solid}}}} \addlegendentry{{{lab}}}"
                for lab, sty in only_live] if i == 0 else []
    pgf("plot_hero", "\n".join(out) + "\n\\end{groupplot}")


def frontier_plot():
    can = pooled("paper-canonical", "popularity", 0.1)
    pts = [("Full", "Akinate", "c1", "south east"), ("qwen-only theta", "Akinate, qwen3-only $\\theta$", "c1", "north east"),
           ("Full, t_max 20", "Akinate, 20 questions", "c1", "east"), ("B4 half-split question", "Half-split", "c2", "west"),
           ("B3 hard elimination", "Elimination", "c3", "west"), ("B0 random question", "Random", "black!60", "north")]
    rows = [(lab, col, anc, g) for s, lab, col, anc in pts for g in [can.filter(pl.col("system") == s)]]
    rows += [(lab, sty.split(",")[0], anc, pooled(k, "popularity", 0.1, "guesser").filter(pl.col("system") == s))
             for (k, s, lab, sty), anc in zip(ASK, ("east", "south west"))]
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
                          ("Full, t_max 20", "30- vs 20-question budget"), ("Full, gamma=0", "popularity prior vs uniform"),
                          ("Full, fitted C", "hand-set vs EM-fitted answer model")]),
          ("(b) Knowledge base", [("qwen-only theta", "three labelers vs qwen3 alone"), ("DS (4 sources)", "averaging vs Dawid--Skene"),
                                  ("Calibrated c", "averaging vs calibrated map")])]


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


def traces_plots():
    t = pooled("paper-canonical", "popularity", 0.1)
    common = r"aki, width=7.4cm, height=5.4cm, legend style={at={(0.97,0.97)}, anchor=north east}"
    rk = [rf"\begin{{axis}}[{common}, xmin=0, xmax=30,"
          r" ymode=log, ymin=1, ymax=600, log basis y=10, xlabel={questions answered}, ylabel={median target rank (1 = most probable)}]"]
    for s, lab, sty in SYS:
        g = t.filter(pl.col("system") == s)
        ok, R = g["ok"].to_numpy(), g["ranks"].to_list()
        med = [float(np.median([r[k] if k < len(r) else (0 if o else r[-1]) for r, o in zip(R, ok)])) for k in range(31)]
        rk.append(rf"\addplot[{sty}] coordinates {{{coords([(k, v + 1) for k, v in enumerate(med)])}}};"
                  rf" \addlegendentry{{{lab}}}")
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
             [(v / 10, f"{v / 10:.1f}") for v in range(0, 11, 2)], "corpus size $n$ (log scale)", "success rate or coverage")
    pts = [(math.log2(s["corpus_n"]), s) for s in sc]
    ax.line([(x, s["success_covered"]) for x, s in pts] + [(math.log2(ents.height), full)], "c1,very thick", "mk1")
    ax.line([(x, s["full_covered"]) for x, s in pts], "c2,thick,dashed", "mk2")
    ax.line([(x, s["coverage"]) for x, s in pts] + [(math.log2(ents.height), 1.0)], "c4,thick,densely dotted", "mk4")
    for x, s in pts:
        ax.errbar(x, s["success_covered"] - (s["diff_covered"] - s["diff_ci"][0]),
                  s["success_covered"] + (s["diff_ci"][1] - s["diff_covered"]), "c1,thin", 0.0)
    ax.legend([("covered success, $n$-entity prior", "c1,very thick", "mk1"),
               ("1{,}585-entity prior, same games", "c2,thick,dashed", "mk2"),
               ("target coverage", "c4,thick,densely dotted", "mk4")], f"({W - 0.1},0.1)", "south east")
    ax.write("plot_corpus")


def full_table():
    t = pooled("paper-canonical")
    get = {k: float(g[c].mean()) for k0, g in t.group_by("system", "targets", "rho") for c, k in (("ok", k0), ("turns", (*k0, "q")))}
    conds = [(t, r) for t in ("popularity", "uniform") for r in (0.0, 0.1, 0.2)]
    rows = [("Full", r"\textbf{Akinate}"), ("B4 half-split question", "Half-split"), ("B3 hard elimination", "Elimination"),
            ("B0 random question", "Random questions"), ("Full, t_max 20", "20-question budget"),
            ("Full, gamma=0", r"uniform prior ($\gamma=0$)"), ("Full, fitted C", r"EM-fitted answer model"),
            ("DS (4 sources)", "Dawid--Skene combiner"), ("Calibrated c", "calibrated answer map"),
            ("-judge", "without Claude judge"), ("qwen-only theta", r"qwen3-only $\theta$")]
    (OUT / "tab_full.tex").write_text("".join(
        " & ".join([lab, *(f"{get[(s, t, r)]:.3f}" for t, r in conds), f"{get[(s, 'popularity', 0.1, 'q')]:.1f}"]) + " \\\\\n"
        for s, lab in rows))

if __name__ == "__main__":
    import sys
    jobs = {f.__name__: f for f in (full_table, hero_plot, frontier_plot, forest_plot, traces_plots, corpus_plot)}
    for name in sys.argv[1:] or list(jobs):
        jobs[name]()
