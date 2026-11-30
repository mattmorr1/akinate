"""Writes the paper's data plots as plain TikZ (pgfplots is not in the local TeX install) from tracked run metrics and
local eval traces. Run from the repo root: `.venv/bin/python paper/figures/make_plots.py`."""

import json
import math
from pathlib import Path

import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
RUNS = ROOT / "train/runs"
V6 = RUNS / "2026-11-29-eval-full-v5-cand"
W, H = 6.0, 4.1  # plot area in cm


def metrics(run: str) -> dict:
    return json.loads((RUNS / run / "metrics.json").read_text())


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
    t = pl.read_parquet(V6 / "artifacts/traces.parquet").filter(
        (pl.col("targets") == "popularity") & (pl.col("rho") == 0.1))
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
    rows = {(r["system"], r["rho"]): r for r in metrics(V6.name)["test"] if r["targets"] == "popularity"}
    ax = Axes((-0.02, 0.22), (0, 0.85))
    ax.frame([(v, f"{v:.1f}") for v in (0.0, 0.1, 0.2)], [(v / 10, f"{v / 10:.1f}") for v in range(0, 9, 2)],
             r"answer noise $\rho$ (plus 0.1 numeric slip)", "success (popularity targets)")
    items = [("Full", "Full (v6)", "c1,very thick", "mk1"), ("v4 bundle", "v4 bundle", "c5,thick", "mk5"),
             ("Calibrated c", r"Calibrated $c$", "c6,thick,dashdotted", "mk6"), *SYS[1:]]
    for s, _, sty, mk in items:
        ax.line([(r, rows[(s, r)]["success"]) for r in (0.0, 0.1, 0.2)], sty, mk)
        if s == "Full":
            for r in (0.0, 0.1, 0.2):
                ax.errbar(r, *rows[(s, r)]["success_ci"], "c1,thin")
    ax.legend([(lab, sty, mk) for _, lab, sty, mk in items], f"({W - 0.1},{0.4})", "south east")
    ax.write("plot_rho")


def corpus_plot():
    sc = [s for s in metrics("2026-11-27-eval-full-corpus-size")["scaling"]
          if s["targets"] == "popularity" and s["rho"] == 0.1]
    full = next(r for r in metrics("2026-11-27-eval-full-corpus-size")["test"]
                if r["system"] == "Full" and r["targets"] == "popularity" and r["rho"] == 0.1)["success"]
    ax = Axes((math.log2(80), math.log2(2000)), (0, 1.0))
    ax.frame([(math.log2(n), f"{n:,}".replace(",", "{,}")) for n in (100, 200, 400, 800, 1585)],
             [(v / 10, f"{v / 10:.1f}") for v in range(0, 11, 2)], "corpus size $n$ (log scale)", "rate")
    pts = [(math.log2(s["corpus_n"]), s) for s in sc]
    ax.line([(x, s["success_covered"]) for x, s in pts] + [(math.log2(1585), full)], "c1,very thick", "mk1")
    ax.line([(x, s["full_covered"]) for x, s in pts], "c2,thick,dashed", "mk2")
    ax.line([(x, s["coverage"]) for x, s in pts] + [(math.log2(1585), 1.0)], "c4,thick,densely dotted", "mk4")
    for x, s in pts:
        ax.errbar(x, s["success_covered"] - (s["diff_covered"] - s["diff_ci"][0]),
                  s["success_covered"] + (s["diff_ci"][1] - s["diff_covered"]), "c1,thin", 0.0)
    ax.legend([("covered success, $n$-entity prior", "c1,very thick", "mk1"),
               ("full model, same games", "c2,thick,dashed", "mk2"),
               ("target coverage", "c4,thick,densely dotted", "mk4")], f"({W - 0.1},0.1)", "south east")
    ax.write("plot_corpus")


def flip_plot():
    # experiments/2026-11-12-dense-player-eval.md: oracle theta with random yes/no flips (pop, rho 0, 20 questions)
    flips = [(0.0, 1.000), (2.0, 0.853), (5.0, 0.684), (10.0, 0.439), (15.0, 0.246), (20.0, 0.145)]
    ax = Axes((-0.5, 21), (0, 1.05))
    ax.frame([(v, str(v)) for v in (0, 2, 5, 10, 15, 20)], [(v / 10, f"{v / 10:.1f}") for v in range(0, 11, 2)],
             r"cells flipped in the oracle $\theta$ (\%)", "success")
    ax.line(flips, "c1,very thick", "mk1")
    ax.out.append(rf"\node[mk3,minimum size=5pt] at ({ax.X(10.2):.3f},{ax.Y(0.400):.3f}) {{}};")
    ax.out.append(rf"\node[anchor=north east,font=\scriptsize,align=right] at ({ax.X(10.0):.3f},{ax.Y(0.38):.3f}) "
                  r"{real $\theta$: 10.2\% firm-cell\\disagreement, 0.400};")
    ax.legend([("oracle $\\theta$ with random flips", "c1,very thick", "mk1")], f"({W - 0.1},{H - 0.1})", "north east")
    ax.write("plot_flip")


def full_table():
    rows = metrics(V6.name)["test"]
    get = {(r["system"], r["targets"], r["rho"]): r for r in rows}
    conds = [(t, r) for t in ("popularity", "uniform") for r in (0.0, 0.1, 0.2)]
    tex = {"Full, gamma=0": r"Full, $\gamma=0$", "Full, t_max 20": r"Full, $t_{\max}=20$",
           "Full, t_max 25": r"Full, $t_{\max}=25$", "Calibrated c": r"Calibrated $c$", "Full, fitted C": r"Full, fitted $C$",
           "Ensemble llm+llm_b": r"Ensemble \texttt{llm}+\texttt{llm\_b}", "Full, no claude labels": "Full, no judge labels"}
    (OUT / "tab_full_v6.tex").write_text("".join(
        " & ".join([tex.get(s, s), *(f"{get[(s, t, r)]['success']:.3f}" for t, r in conds),
                    f"{get[(s, 'popularity', 0.1)]['questions_all']:.1f}"]) + " \\\\\n"
        for s in dict.fromkeys(r["system"] for r in rows)))


def simswap_plot():
    # Same theta hash, split and frozen knobs (gamma 0, tau 0.8); only the simulated player changes between the two dots.
    llama = {r["system"]: r["success"] for run in ("2026-11-25-eval-full-a1-independence", "2026-11-25-eval-full-a1-anchored")
             for r in metrics(run)["test"] if r["targets"] == "popularity" and r["rho"] == 0.1}
    gran = {r["system"]: r["success"] for run in ("2026-11-27-eval-full-granite", "2026-11-27-eval-full-a1-granite")
            for r in metrics(run)["test"] if r["targets"] == "popularity" and r["rho"] == 0.1}
    rows = [("Ensemble llm+llm_b", r"raw average, qwen3 + llama3.1"), ("Reliability anchored", "DS anchored, all annotators"),
            ("Full", r"DS consensus (v4 system)"), ("Raw map (no reliability)", "raw map, qwen3 + judge"),
            ("Reliability -llm_b -player", "DS consensus, no llama"), ("Reliability anchored -llm_b -player", "DS anchored, no llama")]
    ax = Axes((0.55, 0.85), (0, 6.9), w=6.4, h=4.4)
    ax.frame([(v / 100, f"{v / 100:.2f}") for v in range(55, 86, 5)], [], "success, popularity targets, $\\rho=0.1$", "")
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
