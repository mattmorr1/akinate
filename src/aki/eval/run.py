"""Eval runner (E-02, planning/02 §5): tune gamma x tau_guess on the tuning split, then B0/B1/Full/-prior on test.

Games are paired: game k uses rng([seed, k]) in every system, so targets and answer noise draws line up.
"""

import json
import math
from dataclasses import replace
from datetime import date
from typing import Any

import numpy as np
import numpy.typing as npt
import polars as pl
import yaml

from aki import config
from aki.data.schema import CATEGORIES, category_codes
from aki.eval import sim
from aki.model import engine as en
from aki.model.prior import log_prior
from aki.model.theta import assemble

type F64 = npt.NDArray[np.float64]


type I64 = npt.NDArray[np.int64]
N_CAT = len(CATEGORIES)


def play(target: int, theta: F64, h: F64, C: F64, lp: F64, cfg: en.EngineConfig, th_sim: F64, C_sim: F64,
         rho: float, rng: np.random.Generator, cat: I64, p_cat_sim: float, random_q: bool = False) -> tuple[bool, int]:
    """(success, questions asked). Category turn first, every system. B0 picks random questions, EIG stop rule."""
    g = en.new_game(lp, theta.shape[1], cfg)
    en.observe_category(g, cat, sim.category(rng, int(cat[target]), N_CAT, p_cat_sim, rho), N_CAT, cfg.p_cat)
    while True:
        e = en.eig(g, theta, h, C)
        if (i := en.maybe_guess(g, float(e.max()), cfg)) is not None:
            if i == target:
                return True, g.turn
            en.reject(g, i, cfg)
            if g.guesses_left == 0:
                return False, g.turn
            continue
        j = int(rng.choice(np.flatnonzero(~g.asked))) if random_q else int(e.argmax())
        en.observe(g, theta, C, j, sim.answer(rng, th_sim[target, j], C_sim, rho))


def split(ents: pl.DataFrame, frac: float, rng: np.random.Generator) -> tuple[npt.NDArray[np.int64], ...]:
    """(tuning, test) entity ids, stratified by category."""
    tune = np.concatenate([rng.permutation(ids)[: round(frac * len(ids))] for ids in
                           ents.group_by("category", maintain_order=True).agg("entity_id")["entity_id"].to_numpy()])
    return np.sort(tune).astype(np.int64), np.setdiff1d(ents["entity_id"].to_numpy(), tune).astype(np.int64)


def targets(pool: npt.NDArray[np.int64], sitelinks: F64, gamma: float, n: int, seed: int, popular: bool
            ) -> npt.NDArray[np.int64]:
    w = np.exp(log_prior(sitelinks[pool], gamma, 0.0)) if popular else None
    return np.random.default_rng([seed, 1 if popular else 2]).choice(pool, n, p=w)


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    p, d = k / n, 1 + z * z / n
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (p + z * z / (2 * n)) / d - half, (p + z * z / (2 * n)) / d + half


def mcnemar(a: npt.NDArray[np.bool_], b: npt.NDArray[np.bool_]) -> float:
    """Exact two-sided p on discordant pairs."""
    n01, n10 = int((~a & b).sum()), int((a & ~b).sum())
    n, k = n01 + n10, min(n01, n10)
    return 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2**n)


def summarize(ok: npt.NDArray[np.bool_], qn: npt.NDArray[np.int64], boots: int, seed: int) -> dict[str, Any]:
    lo, hi = wilson(int(ok.sum()), len(ok))
    succ = qn[ok].astype(np.float64)
    bs = np.random.default_rng(seed).choice(succ, (boots, len(succ))).mean(1) if len(succ) else np.array([np.nan])
    return {"n": len(ok), "success": float(ok.mean()), "success_ci": [lo, hi],
            "questions": float(succ.mean()) if len(succ) else float("nan"),
            "questions_ci": [float(np.quantile(bs, 0.025)), float(np.quantile(bs, 0.975))]}


def run(tg: I64, theta: F64, h: F64, C: F64, lp: F64, cfg: en.EngineConfig, th_sim: F64, C_sim: F64, rho: float,
        seed: int, cat: I64, p_cat_sim: float, random_q: bool = False) -> tuple[npt.NDArray[np.bool_], I64]:
    res = [play(int(t), theta, h, C, lp, cfg, th_sim, C_sim, rho, np.random.default_rng([seed, k]), cat, p_cat_sim,
                random_q)
           for k, t in enumerate(tg)]
    return np.array([r[0] for r in res]), np.array([r[1] for r in res], np.int64)


def _md(rows: list[dict[str, Any]]) -> str:
    def fmt(v: Any) -> str:
        return f"{v:.3f}" if isinstance(v, float) else (f"[{v[0]:.3f}, {v[1]:.3f}]" if isinstance(v, list) else str(v))

    return "\n".join(["| " + " | ".join(rows[0]) + " |", "|" + "---|" * len(rows[0])]
                     + ["| " + " | ".join(fmt(v) for v in r.values()) + " |" for r in rows])


def main() -> None:
    mcfg, ecfg = config.load("model.yaml"), config.load("eval.yaml")
    corpus, tc, seed, n = config.ROOT / mcfg["corpus_dir"], mcfg["theta"], ecfg["seed"], ecfg["n_games"]
    ents, qs = pl.read_parquet(corpus / "entities.parquet"), pl.read_parquet(corpus / "questions.parquet")
    wd, llm = pl.read_parquet(corpus / "labels_wikidata.parquet"), pl.read_parquet(corpus / "labels_llm.parquet")
    C, C_sim = en.emission(mcfg["emission"]["C"], mcfg["emission"]["floor"]), np.asarray(ecfg["C_sim"], np.float64)
    full = np.load(corpus / "theta.npy").astype(np.float64)
    raw = assemble(ents, qs, wd, llm, tc["raw_map"], tc).astype(np.float64)
    th_sim = sim.theta_sim(ents, qs, wd, pl.read_parquet(corpus / "labels_llm_b.parquet"), llm["source"][0], tc)
    h_full, h_raw = en.h_theta(full, C), en.h_theta(raw, C)
    sl = ents["sitelinks"].to_numpy().astype(np.float64)
    tune, test = split(ents, ecfg["tune_frac"], np.random.default_rng(seed))
    base = en.EngineConfig.from_dict(mcfg["engine"])
    cat, pcs = category_codes(ents), ecfg["p_cat_sim"]

    tune_tg = targets(tune, sl, ecfg["gamma_sim"], n, seed, popular=True)
    eps = mcfg["prior"]["epsilon"]
    grid = [{"gamma": g, "tau_guess": t, **summarize(*run(tune_tg, full, h_full, C, log_prior(sl, g, eps),
                                                          replace(base, tau_guess=t), th_sim, C_sim, ecfg["tune_rho"],
                                                          seed, cat, pcs), ecfg["bootstrap"], seed)}
            for g in ecfg["grid"]["gamma"] for t in ecfg["grid"]["tau_guess"]]
    best = max(grid, key=lambda r: (r["success"], -r["questions"]))
    cfg, lp = replace(base, tau_guess=best["tau_guess"]), log_prior(sl, best["gamma"], mcfg["prior"]["epsilon"])
    lp0 = log_prior(sl, 0.0, mcfg["prior"]["epsilon"])
    systems = {"B0 random question": (full, h_full, lp, True), "B1 raw LLM map": (raw, h_raw, lp, False),
               "Full": (full, h_full, lp, False), "Full, gamma=0": (full, h_full, lp0, False)}

    rows: list[dict[str, Any]] = []
    for popular in (True, False):
        tg = targets(test, sl, ecfg["gamma_sim"], n, seed, popular)
        for rho in ecfg["rho"]:
            out = {k: run(tg, th, h, C, p, cfg, th_sim, C_sim, rho, seed, cat, pcs, rq)
                   for k, (th, h, p, rq) in systems.items()}
            rows += [{"targets": "popularity" if popular else "uniform", "rho": rho, "system": k,
                      **summarize(*v, ecfg["bootstrap"], seed),
                      "p_vs_full": mcnemar(out["Full"][0], v[0]) if k != "Full" else float("nan")}
                     for k, v in out.items()]

    run_dir = config.ROOT / "train/runs" / f"{date.today()}-eval-{corpus.name}"
    run_dir.mkdir(parents=True, exist_ok=True)
    prov = {"config_hash": config.config_hash(mcfg, ecfg), "git_sha": config.git_sha(), "corpus": mcfg["corpus_dir"],
            "llm": llm["source"][0], "sim": "wikidata + labels_llm_b (raw map)"}
    (run_dir / "config.yaml").write_text(yaml.safe_dump({"model": mcfg, "eval": ecfg, "tuned": {
        "gamma": best["gamma"], "tau_guess": best["tau_guess"]}}, sort_keys=False))
    (run_dir / "metrics.json").write_text(json.dumps({"provenance": prov, "tuning": grid, "test": rows}, indent=1))
    cols = ("targets", "rho", "system", "success", "success_ci", "questions", "questions_ci", "p_vs_full")
    (config.ROOT / "reports/eval.md").write_text("\n\n".join([
        "# Simulated-player evaluation", "Generated by `make eval`. Do not edit by hand.",
        "\n".join(f"- **{k}**: `{v}`" for k, v in prov.items()),
        f"Entities: {len(tune)} tuning / {len(test)} test, stratified by category. {n} games per condition, paired "
        "across systems. Success = correct guess within the game (category turn first, not counted; 3 guesses; "
        "20 questions, +5 per rejected guess). "
        "Questions = mean over successful games. CIs: Wilson (success), bootstrap (questions). "
        "`p_vs_full`: exact McNemar on paired successes.",
        f"## Tuning (tuning split, popularity targets, rho = {ecfg['tune_rho']})",
        f"Chosen: gamma = {best['gamma']}, tau_guess = {best['tau_guess']}.",
        _md([{k: r[k] for k in ("gamma", "tau_guess", "success", "success_ci", "questions")} for r in grid]),
        "## Test split", _md([{k: r[k] for k in cols} for r in rows]),
    ]) + "\n")
    print(f"tuned gamma={best['gamma']} tau={best['tau_guess']}; reports/eval.md, {run_dir}")
    for r in rows:
        print(f"{r['targets']:>10} rho={r['rho']:.1f} {r['system']:<20} "
              f"success={r['success']:.3f} q={r['questions']:.1f}")


if __name__ == "__main__":
    main()
