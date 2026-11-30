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


def leak_plot():
    pairs = [("Raw map (no reliability) - Full", "raw map"),
             ("Reliability -llm_b -player - Full", "DS, no llama annot."),
             ("Reliability anchored - Full", "DS anchored"),
             ("Reliability anchored -llm_b -player - Full", "anchored, no llama")]
    sims = [("2026-11-25-eval-full-a1-anchored", "llama3.1 player (same family)", "c4"),
            ("2026-11-27-eval-full-a1-granite", "granite3.3 player (independent)", "c1")]
    prim = {run: {p["contrast"]: p for p in metrics(run)["primary"]} for run, _, _ in sims}
    prim["2026-11-25-eval-full-a1-anchored"] |= {p["contrast"]: p for p in metrics(
        "2026-11-25-eval-full-a1-independence")["primary"]}
    ax = Axes((-0.13, 0.05), (0, 4), w=W, h=H)
    ax.frame([(v / 100, f"{v:+d}" if v else "0") for v in range(-12, 5, 4)], [], r"paired success difference vs Full (points $\times 10^{-2}$)", "", grid=True)
    o = ax.out
    o.append(rf"\draw[black!60] ({ax.X(0):.3f},0) -- ({ax.X(0):.3f},{ax.h});")
    for i, (c, lab) in enumerate(pairs):
        yc = ax.Y(3.5 - i)
        o.append(rf"\node[anchor=east,font=\scriptsize,align=right] at ({ax.X(-0.13) - 0.08:.3f},{yc:.3f}) {{{lab}}};")
        for k, (run, _, col) in enumerate(sims):
            p, y = prim[run][c], yc + (0.17 if k == 0 else -0.17)
            o.append(rf"\fill[{col}!70] ({ax.X(0):.3f},{y - 0.13:.3f}) rectangle ({ax.X(p['diff']):.3f},{y + 0.13:.3f});")
            lo, hi = p["diff_ci"]
            o.append(rf"\draw[black] ({ax.X(lo):.3f},{y:.3f}) -- ({ax.X(hi):.3f},{y:.3f}) "
                     rf"({ax.X(lo):.3f},{y - 0.07:.3f}) -- ({ax.X(lo):.3f},{y + 0.07:.3f}) "
                     rf"({ax.X(hi):.3f},{y - 0.07:.3f}) -- ({ax.X(hi):.3f},{y + 0.07:.3f});")
    ax.legend([(lab, f"{col}!70,line width=4pt", None) for _, lab, col in sims], f"({W - 0.1},0.1)", "south east")
    ax.write("plot_leak")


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


if __name__ == "__main__":
    full_table()
    traces_plots()
    rho_plot()
    leak_plot()
    corpus_plot()
    flip_plot()
