"""Eval runner (E-02, planning/02 §5): tune gamma x tau_guess on the tuning split, then Full, ablations, baselines.

Games are paired: game k uses rng([seed, k]) in every system, so targets and answer noise draws line up.
"""

import hashlib
import json
import math
import sys
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from datetime import date
from typing import Any

import numpy as np
import numpy.typing as npt
import polars as pl
import yaml

from aki import config
from aki.data.schema import CATEGORIES, category_codes, split
from aki.eval import player, sim
from aki.labeling.ollama import ANSWERS
from aki.model import engine as en
from aki.model.prior import log_prior
from aki.model.theta import NO, applicable, assemble, matrix

type F64 = npt.NDArray[np.float64]


type I64 = npt.NDArray[np.int64]
type Answer = Callable[[np.random.Generator, int, int, float], int]  # (rng, target, question, rho) -> code
type System = tuple[F64, F64, F64, F64, en.EngineConfig, str, bool]  # theta, h, C, prior, cfg, policy, hard
N_CAT = len(CATEGORIES)


def play(target: int, theta: F64, h: F64, C: F64, lp: F64, cfg: en.EngineConfig, ans: Answer, rho: float,
         rng: np.random.Generator, cat: I64, p_cat_sim: float, policy: str = "eig", hard: bool = False,
         ) -> tuple[bool, int]:
    """(success, questions asked). Category turn first and the EIG stop rule in every system; baselines swap the
    question policy (random | half split) or the update (hard elimination)."""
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
        j = int(rng.choice(np.flatnonzero(~g.asked))) if policy == "random" else int(e.argmax()) if policy == "eig" \
            else int(np.where(g.asked, np.inf, np.abs(np.exp(g.log_pi) @ theta - 0.5)).argmin())
        (eliminate if hard else en.observe)(g, theta, C, j, ans(rng, target, j, rho))


def eliminate(g: en.Game, theta: F64, _C: F64, j: int, a: int) -> None:
    """Hard-filter baseline: yes-ish drops theta < 0.5, no-ish drops theta > 0.5, unknown keeps all. The x1e-9 penalty
    is effectively hard but keeps log_pi finite; theta = 0.5 (no label, open world) survives both."""
    bad = theta[:, j] < 0.5 if a < 2 else theta[:, j] > 0.5 if a > 2 else np.zeros(len(theta), np.bool_)
    g.log_pi = en.normalize(g.log_pi + bad * np.log(1e-9))
    g.asked[j], g.turn = True, g.turn + 1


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


def run(tg: I64, theta: F64, h: F64, C: F64, lp: F64, cfg: en.EngineConfig, ans: Answer, rho: float, seed: int,
        cat: I64, p_cat_sim: float, policy: str = "eig", hard: bool = False, workers: int = 1
        ) -> tuple[npt.NDArray[np.bool_], I64]:
    """Games in parallel only for the player sim (I/O-bound on Ollama); pairing survives since rng is per game."""
    def one(k: int) -> tuple[bool, int]:
        return play(int(tg[k]), theta, h, C, lp, cfg, ans, rho, np.random.default_rng([seed, k]), cat, p_cat_sim,
                    policy, hard)
    with ThreadPoolExecutor(workers) as ex:
        res = list(ex.map(one, range(len(tg))))
    return np.array([r[0] for r in res]), np.array([r[1] for r in res], np.int64)


def _md(rows: list[dict[str, Any]]) -> str:
    def fmt(v: Any) -> str:
        return f"{v:.3f}" if isinstance(v, float) else (f"[{v[0]:.3f}, {v[1]:.3f}]" if isinstance(v, list) else str(v))

    return "\n".join(["| " + " | ".join(rows[0]) + " |", "|" + "---|" * len(rows[0])]
                     + ["| " + " | ".join(fmt(v) for v in r.values()) + " |" for r in rows])


def quality(theta: F64, A: npt.NDArray[np.int8], C: F64) -> dict[str, float]:
    """Label quality against player answers, no games: firm-answer agreement and mean log-likelihood under C."""
    m = A >= 0
    a, t = A[m].astype(np.intp), theta[m]
    return {"agreement": float(((t > 0.5) == (a < 2))[a != player.UNKNOWN].mean()),
            "loglik": float(np.log(C[0, a] + t * (C[1, a] - C[0, a])).mean())}


def main() -> None:
    mcfg, ecfg = config.load("model.yaml"), config.load("eval.yaml")
    corpus, tc, seed, n = config.ROOT / mcfg["corpus_dir"], mcfg["theta"], ecfg["seed"], ecfg["n_games"]
    ents, qs = pl.read_parquet(corpus / "entities.parquet"), pl.read_parquet(corpus / "questions.parquet")
    wd, ens = pl.read_parquet(corpus / "labels_wikidata.parquet"), list[str](ecfg.get("ensemble") or [])
    lab = {p: pl.read_parquet(corpus / f"labels_{p}.parquet") for p in sorted({*tc["sources"], *ens})}
    srcs = [lab[p]["source"][0] for p in tc["sources"]]
    floor = mcfg["emission"]["floor"]
    C, C_sim = en.emission(mcfg["emission"]["C"], floor), np.asarray(ecfg["C_sim"], np.float64)
    full = np.load(corpus / "theta.npy").astype(np.float64)
    cal = assemble(ents, qs, wd, [lab[p] for p in tc["sources"]], np.load(corpus / "calibration_c.npy"), tc).astype(
        np.float64)
    raw = assemble(ents, qs, wd, [lab[p] for p in tc["sources"]], tc["raw_map"], tc).astype(np.float64)
    rel_on = bool(tc.get("reliability", {}).get("enabled"))
    tune, test = split(ents, ecfg["tune_frac"], np.random.default_rng(seed))
    pans: npt.NDArray[np.int8] | None = None
    ans: Answer
    if ecfg["sim"] == "player":
        pl_lab = pl.read_parquet(corpus / "labels_player.parquet")  # `make player`
        sim_src = "llm:" + pl_lab["source"][0].removeprefix("player:")
        pans = matrix(pl_lab, qs, ents.height)
        hyb = bool(ecfg["player"].get("wikidata_numeric"))
        if hyb:  # rho still models a human who half-remembers the year
            num = wd.filter(pl.col("source") == "wikidata").join(qs.filter(pl.col("kind") == "numeric"),
                                                                on="question_key", how="semi")
            wn = matrix(num, qs, ents.height)
            pans = np.where(wn >= 0, wn, pans)
        # ponytail: cells the dense run skipped answer like a cooperative player: other category -> no, else unknown
        filled = np.where(pans >= 0, pans, np.where(applicable(ents, qs), player.UNKNOWN, NO))

        def dense(rng: np.random.Generator, t: int, j: int, rho: float) -> int:
            return int(rng.integers(5)) if rng.random() < rho else int(filled[t, j])
        ans, sim_desc = dense, f"{pl_lab['source'][0]} (enwiki article, dense labels_player)" + (
            " + Wikidata numeric facts" if hyb else "")
    else:
        lab_b = pl.read_parquet(corpus / "labels_llm_b.parquet")
        sim_src, th_sim = lab_b["source"][0], sim.theta_sim(ents, qs, wd, lab_b, srcs, tc)

        def llm_b(rng: np.random.Generator, t: int, j: int, rho: float) -> int:
            return sim.answer(rng, float(th_sim[t, j]), C_sim, rho)
        ans, sim_desc = llm_b, "wikidata + labels_llm_b (raw map)"
    if sim_src in srcs:
        raise ValueError(f"the simulator's model {sim_src} also labeled theta {srcs}; use a different family")
    sl = ents["sitelinks"].to_numpy().astype(np.float64)
    base = en.EngineConfig.from_dict(mcfg["engine"])
    cat, pcs, eps = category_codes(ents), ecfg["p_cat_sim"], mcfg["prior"]["epsilon"]

    h_full, tune_tg = en.h_theta(full, C), targets(tune, sl, ecfg["gamma_sim"], n, seed, popular=True)
    grid: list[dict[str, Any]] = [{"gamma": g, "tau_guess": t, **summarize(*run(
        tune_tg, full, h_full, C, log_prior(sl, g, eps), replace(base, tau_guess=t), ans, ecfg["tune_rho"], seed, cat,
        pcs), ecfg["bootstrap"], seed)} for g in ecfg["grid"]["gamma"] for t in ecfg["grid"]["tau_guess"]]
    best = max(grid, key=lambda r: (r["success"], -r["questions"]))
    cfg = replace(base, tau_guess=best["tau_guess"])
    lp = log_prior(sl, best["gamma"], eps)

    def system(th: F64 = full, c: F64 = C, p: F64 = lp, e: en.EngineConfig = cfg, policy: str = "eig",
               hard: bool = False) -> System:
        return th, en.h_theta(th, c), c, p, e, policy, hard
    systems: dict[str, System] = {
        "Full": system(),
        "Calibrated c": system(cal),
        **({"Raw map (no reliability)": system(raw)} if rel_on else {}),
        "Full, gamma=0": system(p=log_prior(sl, 0.0, eps)),
        **{f"Full, t_max {t}": system(e=replace(cfg, t_max=t)) for t in list[int](ecfg.get("t_max") or [])},
        "B0 random question": system(policy="random"),
        "B2 prior only": system(e=replace(cfg, t_max=0, extend=0)),  # guesses straight after the category turn
        "B3 hard elimination": system(hard=True),
        "B4 half-split question": system(policy="half")}
    report: list[str] = []
    if pans is not None:  # theta -> player-answer channel, fit on tuning entities only
        C_fit = en.fit_emission(full[tune], pans[tune], floor)
        systems["Full, fitted C"] = system(c=C_fit)
        report += ["## Fitted emission (tuning entities; rows: truth no, yes)", _md(
            [{"C": k, **{a: float(v) for a, v in zip(ANSWERS, r, strict=True)}}
             for k, m in (("config", C), ("fit", C_fit)) for r in m])]
    if ens:  # mean of the raw map over several labelers; flagged when one of them is the simulator's own model
        th_e = assemble(ents, qs, wd, [lab[p] for p in ens], tc["raw_map"], tc).astype(np.float64)
        leak = " (shares the simulator's model)" if sim_src in [lab[p]["source"][0] for p in ens] else ""
        systems["Ensemble " + "+".join(ens) + leak] = system(th_e)
    if ref := ecfg.get("reference"):  # a served bundle exactly as deployed: its theta, prior, knobs
        rm = json.loads((config.ROOT / ref / "manifest.json").read_text())
        th_ref = np.load(config.ROOT / ref / "theta.npy").astype(np.float64)
        if (rm.get("masks") or {}).get("enabled"):
            raise ValueError(f"{ref} serves question masks, which the engine no longer has")
        systems[f"{rm['version']} bundle"] = system(
            th_ref, p=np.load(config.ROOT / ref / "log_prior.npy"), e=en.EngineConfig.from_dict(rm["engine"]))
    if keep := ecfg.get("systems"):
        systems = {k: v for k, v in systems.items() if k in keep}
    if pans is not None:
        thetas = {k: v[0] for k, v in systems.items() if k == "Full" or k.startswith(("Calibrated", "Ensemble", "Raw"))}
        report += ["## Label quality vs player (test entities, applicable cells)",
                   _md([{"theta": k, **quality(th[test], pans[test], C)} for k, th in thetas.items()])]

    rows: list[dict[str, Any]] = []
    for popular in (True, False):
        tg = targets(test, sl, ecfg["gamma_sim"], n, seed, popular)
        for rho in ecfg["rho"]:
            out = {k: run(tg, th, h, c, p, e, ans, rho, seed, cat, pcs, pol, hd)
                   for k, (th, h, c, p, e, pol, hd) in systems.items()}
            rows += [{"targets": "popularity" if popular else "uniform", "rho": rho, "system": k,
                      **summarize(*v, ecfg["bootstrap"], seed),
                      "p_vs_full": mcnemar(out["Full"][0], v[0]) if k != "Full" else float("nan")}
                     for k, v in out.items()]

    slug = f"-{sys.argv[1]}" if len(sys.argv) > 1 else ""
    run_dir = config.ROOT / "train/runs" / f"{date.today()}-eval-{corpus.name}{slug}"
    run_dir.mkdir(parents=True, exist_ok=True)
    prov = {"config_hash": config.config_hash(mcfg, ecfg), "git_sha": config.git_sha(), "corpus": mcfg["corpus_dir"],
            "llm": ", ".join(srcs), "sim": sim_desc,
            "theta_sha256": hashlib.sha256(np.load(corpus / "theta.npy").tobytes()).hexdigest()}
    (run_dir / "config.yaml").write_text(yaml.safe_dump({"model": mcfg, "eval": ecfg, "provenance": prov, "tuned": {
        "gamma": best["gamma"], "tau_guess": best["tau_guess"]}}, sort_keys=False))
    (run_dir / "metrics.json").write_text(json.dumps({"provenance": prov, "tuning": grid, "test": rows}, indent=1))
    cols = ("targets", "rho", "system", "success", "success_ci", "questions", "questions_ci", "p_vs_full")
    (config.ROOT / "reports/eval.md").write_text("\n\n".join([
        "# Simulated-player evaluation", "Generated by `make eval`. Do not edit by hand.",
        "\n".join(f"- **{k}**: `{v}`" for k, v in prov.items()),
        f"Entities: {len(tune)} tuning / {len(test)} test, stratified by category. {n} games per condition, paired "
        "across systems. Success = correct guess within the game (category turn first, not counted; 3 guesses; "
        f"{cfg.t_max} questions unless the system says otherwise, +{cfg.extend} per rejected guess). "
        "Questions = mean over successful games. CIs: Wilson (success), bootstrap (questions). "
        "`p_vs_full`: exact McNemar on paired successes.",
        f"## Tuning (tuning split, popularity targets, rho = {ecfg['tune_rho']})",
        f"Chosen: gamma = {best['gamma']}, tau_guess = {best['tau_guess']}.",
        _md([{k: r[k] for k in ("gamma", "tau_guess", "success", "success_ci", "questions")} for r in grid]),
        *report, "## Test split", _md([{k: r[k] for k in cols} for r in rows]),
    ]) + "\n")
    print(f"tuned gamma={best['gamma']} tau={best['tau_guess']}; reports/eval.md, {run_dir}")
    for r in rows:
        print(f"{r['targets']:>10} rho={r['rho']:.1f} {r['system']:<26} "
              f"success={r['success']:.3f} q={r['questions']:.1f}")


if __name__ == "__main__":
    main()
