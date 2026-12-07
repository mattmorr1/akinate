"""Writes the paper's data plots as plain TikZ (pgfplots is not in the local TeX install) from the pinned paper runs'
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


def run_dirs(study: str) -> list[Path]:
    """Replicates `<date>-eval-full-<study>-r<k>` of one date (AKI_RUN_DATE, else the latest that has any)."""
    ds = sorted(RUNS.glob(f"{DAY or '*'}-eval-full-{study}-r*"))
    if not ds:
        raise FileNotFoundError(f"no {study} replicates in {RUNS} for {DAY or 'any date'}")
    last = max(d.name[:10] for d in ds)
    return [d for d in ds if d.name.startswith(last)]


def pooled(study: str, targets: str | None = None, rho: float | None = None) -> pl.DataFrame:
    """Every replicate's games, tagged r; pairs across systems and runs are (r, target, rep)."""
    t = pl.concat(pl.read_parquet(d / "artifacts/traces.parquet").with_columns(
        r=pl.lit(int(re.search(r"-r(\d+)$", d.name)[1]))) for d in run_dirs(study))  # type: ignore[index]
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


SYS = [("Full", "Full (EIG, soft update)", "c1,very thick", "mk1"),
       ("B4 half-split question", "B4 half-split question", "c2,thick", "mk2"),
       ("B3 hard elimination", "B3 hard elimination", "c3,thick,dashed", "mk3"),
       ("B0 random question", "B0 random question", "c4,thick,densely dotted", "mk4")]


def traces_plots():
    t = pooled("paper-canonical", "popularity", 0.1)
    cum, rk = Axes((0, 40), (0, 0.8)), Axes((0, 30), (0, math.log10(400)))
    cum.frame([(v, str(v)) for v in range(0, 41, 5)], [(v / 10, f"{v / 10:.1f}") for v in range(0, 9, 2)],
              "questions asked before the winning guess", "cumulative success")
    rk.frame([(v, str(v)) for v in range(0, 31, 5)], [(math.log10(v), str(v)) for v in (1, 2, 5, 10, 20, 50, 100, 200)],
             "questions answered", "median target rank $+1$ (log)")
    for s, lab, sty, mk in SYS:
        g = t.filter(pl.col("system") == s)
        ok, tu, R = g["ok"].to_numpy(), g["turns"].to_numpy(), g["ranks"].to_list()
        cum.line([(k, float(((tu <= k) & ok).mean())) for k in range(41)], sty, step=True)
        med = [float(np.median([r[k] if k < len(r) else (0 if o else r[-1]) for r, o in zip(R, ok)])) for k in range(31)]
        rk.line([(k, math.log10(v + 1)) for k, v in enumerate(med)], sty)
    cum.legend([(lab, sty, None) for _, lab, sty, _ in SYS], f"(0.1,{H - 0.1})", "north west")
    rk.legend([(lab, sty, None) for _, lab, sty, _ in SYS], f"({W - 0.1},{H - 0.1})", "north east")
    cum.write("plot_cumulative")
    rk.write("plot_rank")


def rho_plot():
    t = pooled("paper-canonical", "popularity")
    rows = {(s, r): level(g) for (s, r), g in t.group_by("system", "rho")}
    ax = Axes((-0.02, 0.22), (0, 0.85))
    ax.frame([(v, f"{v:.1f}") for v in (0.0, 0.1, 0.2)], [(v / 10, f"{v / 10:.1f}") for v in range(0, 9, 2)],
             r"answer noise $\rho$ (plus 0.1 numeric slip)", "success (popularity targets)")
    items = [("Full", "Full (v6)", "c1,very thick", "mk1"), ("v4 bundle", "v4 bundle", "c5,thick", "mk5"),
             ("Calibrated c", r"Calibrated $c$", "c6,thick,dashdotted", "mk6"), *SYS[1:]]
    for s, _, sty, mk in items:
        ax.line([(r, rows[(s, r)][0]) for r in (0.0, 0.1, 0.2)], sty, mk)
        if s == "Full":
            for r in (0.0, 0.1, 0.2):
                ax.errbar(r, *rows[(s, r)][1:], "c1,thin")
    ax.legend([(lab, sty, mk) for _, lab, sty, mk in items], f"({W - 0.1},{0.4})", "south east")
    ax.write("plot_rho")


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
        o.append(rf"\node[mark=c4,minimum size=5pt] at ({ax.X(a):.3f},{y:.3f}) {{}};")
        o.append(rf"\node[mark=c1,minimum size=5pt] at ({ax.X(b):.3f},{y:.3f}) {{}};")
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
    jobs = {f.__name__: f for f in (full_table, traces_plots, rho_plot, corpus_plot, flip_plot, simswap_plot)}
    for name in sys.argv[1:] or list(jobs):
        jobs[name]()
