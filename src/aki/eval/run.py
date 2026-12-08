# AI was used to assist with code generation in this package.
"""Eval runner: tune gamma x tau_guess on the tuning split, then Full, ablations, baselines.
Arms are paired by common random numbers: answer and category noise are keyed by (response seed, attempt, target)."""

import argparse
import functools
import hashlib
import json
import math
import re
import sys
from collections.abc import Callable, Iterable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import polars as pl
import yaml

from aki import config
from aki.data import schema
from aki.data.schema import CATEGORIES, category_codes, split
from aki.eval import pins, player, sim
from aki.eval.stats import cluster_diff, holm
from aki.labeling.ollama import ANSWERS
from aki.model import engine as en
from aki.model import stack
from aki.model.prior import log_prior
from aki.model.theta import NO, applicable, assemble, fit_reliability, matrix
from aki.report import header, md, rows_json

type F64 = npt.NDArray[np.float64]
type I64 = npt.NDArray[np.int64]
type I8 = npt.NDArray[np.int8]
type Bool = npt.NDArray[np.bool_]
type Answer = Callable[[F64, int, int, float], int]  # (the game's keyed uniform table, target, question, rho) -> code
type Mask = Bool
type System = tuple[F64, F64, F64, F64, en.EngineConfig, str, bool, Mask | None, float]  # ..., hard, never, beta
N_CAT = len(CATEGORIES)
NAN = float("nan")
VARIANT_KEYS = {"name", "map", "reliability", "drop", "drop_annotators", "anchor", "oracle_flip"}


@dataclass(slots=True)
class Trace:
    """One game. ranks: the target's rank after the category turn and after each question; conf: pi at each guess."""
    won: bool = False
    turns: int = 0
    wrong_sure: int = 0  # rejected guesses made at pi >= tau_guess, not forced by the budget or the EIG floor
    asked: list[int] = field(default_factory=list[int])
    answers: list[int] = field(default_factory=list[int])
    ranks: list[int] = field(default_factory=list[int])
    guessed: list[int] = field(default_factory=list[int])
    conf: list[float] = field(default_factory=list[float])


@dataclass(frozen=True, slots=True)
class Games:
    target: I64
    rep: I64  # attempt: k-th game on this target, which picks its noise draws
    ok: Bool
    turns: I64
    guesses: I64  # -1 where the player does not report them (LLM guesser)
    wrong_sure: I64  # -1 likewise
    traces: list[Trace]

    @classmethod
    def of(cls, tg: I64, rep: I64, tr: list[Trace]) -> "Games":
        return cls(tg, rep, np.array([t.won for t in tr], np.bool_), np.array([t.turns for t in tr], np.int64),
                   np.array([len(t.guessed) for t in tr], np.int64), np.array([t.wrong_sure for t in tr], np.int64), tr)


def draws(seed: int, rep: int, target: int, m: int) -> tuple[F64, np.random.Generator]:
    """3 uniforms per question (last row: category turn), the same whatever a policy asks first; plus policy draws."""
    u = np.random.default_rng([seed, 0, rep, target]).random((m + 1, 3))
    return u, np.random.default_rng([seed, 1, rep, target])


def families(qs: pl.DataFrame) -> I64:
    """Numeric template code per question (siblings share one underlying fact), -1 for every other kind."""
    num = (qs["kind"] == "numeric").to_numpy()
    codes = qs["template_id"].cast(pl.Categorical).to_physical().to_numpy().astype(np.int64)
    return np.where(num, codes, -1)


def attempts(tg: I64) -> I64:
    """0-based occurrence of each target within tg: a repeat or census attempt draws fresh noise."""
    o = np.argsort(tg, kind="stable")
    s, i = tg[o], np.arange(len(tg))
    out = np.empty(len(tg), np.int64)
    out[o] = i - np.maximum.accumulate(np.where(np.r_[True, s[1:] != s[:-1]], i, 0))
    return out


def play(target: int, theta: F64, h: F64, C: F64, lp: F64, cfg: en.EngineConfig, ans: Answer, rho: float, u: F64,
         rng: np.random.Generator, cat: I64, p_cat_sim: float, policy: str = "eig", hard: bool = False,
         never: Mask | None = None, sib: tuple[I64, F64, F64] | None = None) -> Trace:
    """Category turn first and the EIG stop rule in every system; baselines swap the question policy (random | half
    split) or the update (hard elimination). `never` questions start as asked. sib = (families, C_beta, h_beta):
    once a family has an answer, its siblings are scored and updated through the flattened channel."""
    g, tr, seen = en.new_game(lp, theta.shape[1], cfg), Trace(), set[int]()
    if never is not None:
        g.asked |= never
    en.observe_category(g, cat, sim.category(u[-1], int(cat[target]), N_CAT, p_cat_sim, rho), N_CAT, cfg.p_cat)
    tr.ranks.append(int((g.log_pi > g.log_pi[target]).sum()))
    while True:
        e = en.eig(g, theta, h, C)
        if sib is not None and seen and len(cols := np.flatnonzero(np.isin(sib[0], list(seen)) & ~g.asked)):
            e[cols] = en.info(np.exp(g.log_pi), theta[:, cols], sib[2][:, cols], sib[1])
        if (i := en.maybe_guess(g, float(e.max()), cfg)) is not None:
            tr.guessed.append(i)
            tr.conf.append(float(np.exp(g.log_pi[i])))
            tr.turns, tr.won = g.turn, i == target
            if tr.won:
                return tr
            tr.wrong_sure += int(g.log_pi[i] >= np.log(cfg.tau_guess))
            en.reject(g, i, cfg)
            if g.guesses_left == 0:
                return tr
            continue
        j = int(rng.choice(np.flatnonzero(~g.asked))) if policy == "random" else int(e.argmax()) if policy == "eig" \
            else int(np.where(g.asked, np.inf, np.abs(np.exp(g.log_pi) @ theta - 0.5)).argmin())
        a, f = ans(u, target, j, rho), -1 if sib is None else int(sib[0][j])
        (eliminate if hard else en.observe)(g, theta, sib[1] if sib is not None and f in seen else C, j, a)
        if f >= 0:
            seen.add(f)
        tr.asked.append(j)
        tr.answers.append(a)
        tr.ranks.append(int((g.log_pi > g.log_pi[target]).sum()))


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


def summarize(gm: Games, cat: I64, boots: int, seed: int) -> dict[str, Any]:
    """Primary success plus 03's secondary endpoints; `questions` is over successful games, `questions_all` over all."""
    ok, qa, tc = gm.ok, gm.turns.astype(np.float64), cat[gm.target]
    lo, hi = wilson(int(ok.sum()), len(ok))
    succ = qa[ok]
    bs = np.random.default_rng(seed).choice(succ, (boots, len(succ))).mean(1) if len(succ) else np.array([NAN])
    _, inv = np.unique(gm.target, return_inverse=True)
    per = np.bincount(inv, ok) / np.bincount(inv)
    return {"n": len(ok), "success": float(ok.mean()), "success_ci": [lo, hi],
            "questions": float(succ.mean()) if len(succ) else NAN,
            "questions_ci": [float(np.quantile(bs, 0.025)), float(np.quantile(bs, 0.975))],
            "questions_all": float(qa.mean()), "questions_p90": float(np.quantile(qa, 0.9)),
            "first_guess": float((ok & (gm.guesses == 1)).mean()) if (gm.guesses >= 0).all() else NAN,
            **{f"success@{t}": float((ok & (gm.turns <= t)).mean()) for t in (10, 20, 30)},
            "wrong_sure": float(gm.wrong_sure.mean()) if (gm.wrong_sure >= 0).all() else NAN,
            "macro_entity": float(per.mean()), "all_fail": float((per == 0).mean()),
            **{f"success_{c}": float(ok[tc == k].mean()) if (tc == k).any() else NAN for k, c in enumerate(CATEGORIES)}}


def run(tg: I64, theta: F64, h: F64, C: F64, lp: F64, cfg: en.EngineConfig, ans: Answer, rho: float, seed: int,
        cat: I64, p_cat_sim: float, policy: str = "eig", hard: bool = False, never: Mask | None = None,
        workers: int = 1, beta: float = 1.0, fam: I64 | None = None) -> Games:
    """Games in parallel only for the live player (I/O-bound on Ollama); pairing survives since draws are keyed."""
    rep, Cb = attempts(tg), en.temper(C, beta)
    sib = (fam, Cb, en.h_theta(theta, Cb)) if fam is not None and beta < 1 else None

    def one(k: int) -> Trace:
        u, rng = draws(seed, int(rep[k]), int(tg[k]), theta.shape[1])
        return play(int(tg[k]), theta, h, C, lp, cfg, ans, rho, u, rng, cat, p_cat_sim, policy, hard, never, sib)
    with ThreadPoolExecutor(workers) as ex:
        return Games.of(tg, rep, list(ex.map(one, range(len(tg)))))


def trace_frame(targets: str, rho: float, system: str, gm: Games) -> pl.DataFrame:
    t, ls = gm.traces, pl.List
    return pl.DataFrame({
        "game": np.arange(len(t)), "target": gm.target, "rep": gm.rep, "ok": gm.ok, "turns": gm.turns,
        "guesses": gm.guesses, "wrong_sure": gm.wrong_sure, "asked": [x.asked for x in t],
        "answers": [x.answers for x in t], "ranks": [x.ranks for x in t], "guessed": [x.guessed for x in t],
        "conf": [x.conf for x in t]}, schema_overrides={"asked": ls(pl.Int16), "answers": ls(pl.Int8),
                                                       "ranks": ls(pl.Int32), "guessed": ls(pl.Int32),
                                                       "conf": ls(pl.Float32)}
    ).with_columns(targets=pl.lit(targets), rho=pl.lit(rho), system=pl.lit(system))


def p_cat(p: float) -> float:
    """Model p_cat in [1/n, 1): 1/n is no category evidence (values within 1e-3 snap to it); 1 would log 0."""
    p = 1 / N_CAT if abs(p - 1 / N_CAT) < 1e-3 else float(p)
    if not 1 / N_CAT <= p < 1:
        raise ValueError(f"p_cat {p} outside [1/{N_CAT}, 1)")
    return p


def quality(theta: F64, A: npt.NDArray[np.int8], C: F64) -> dict[str, float]:
    """Label quality against player answers, no games: firm-answer agreement and mean log-likelihood under C."""
    m = A >= 0
    a, t = A[m].astype(np.intp), theta[m]
    return {"agreement": float(((t > 0.5) == (a < 2))[a != player.UNKNOWN].mean()),
            "loglik": float(np.log(C[0, a] + t * (C[1, a] - C[0, a])).mean())}


def truth_quality(th: F64, W: I8) -> dict[str, float]:
    """LLM-only theta scored on cells Wikidata decides (W: 0 yes, 4 no, -1 none): simulator-free label quality."""
    m = W >= 0
    y, p = (W[m] == 0).astype(np.float64), np.clip(th[m], 1e-3, 1 - 1e-3)
    r = np.argsort(np.argsort(p)) + 1.0
    n1 = y.sum()
    auc = (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * (len(y) - n1))
    return {"cells": int(m.sum()), "logloss": float(-(y * np.log(p) + (1 - y) * np.log(1 - p)).mean()),
            "brier": float(((p - y) ** 2).mean()), "auc": float(auc)}


def scaling(n: int, top: Mask, tg: I64, full: Games, gm: Games, boots: int, seed: int) -> dict[str, Any]:
    """Corpus of the n most-linked entities: coverage of the targets, success overall and on covered targets (paired
    against Full on the same games, so the gain is discrimination among fewer look-alikes)."""
    c = top[tg]
    d = cluster_diff(tg[c], full.ok[c].astype(np.float64), gm.ok[c].astype(np.float64), boots, seed)
    return {"corpus_n": n, "coverage": float(c.mean()), "success": float(gm.ok.mean()), "success_covered": float(
        gm.ok[c].mean()), "full_covered": float(full.ok[c].mean()), "diff_covered": d["diff"], "diff_ci": d["diff_ci"],
            "questions_covered": float(gm.turns[c].mean())}


def _pos(ref: list[str], cur: list[str]) -> npt.NDArray[np.int64]:
    at = dict(zip(ref, range(len(ref)), strict=True))
    return np.array([at.get(k, -1) for k in cur], np.int64)


def align(th_ref: F64, lp_ref: F64, ref_qids: list[str], qids: list[str], ref_keys: list[str], keys: list[str],
          na: float) -> tuple[F64, F64, Mask]:
    """A bundle laid out on the current corpus by QID and question key. Entities it lacks get prior 0 (it can never
    guess them, as when served); questions it lacks get `na` and are never asked."""
    row, col = _pos(ref_qids, qids), _pos(ref_keys, keys)
    th = np.where(col >= 0, th_ref[np.maximum(row, 0)][:, np.maximum(col, 0)], na)
    return np.where(row[:, None] >= 0, th, na), np.where(row >= 0, lp_ref[np.maximum(row, 0)], -np.inf), col < 0


def family(src: str, fams: dict[str, str] | None = None) -> str:
    """Model family of a label source ("llm:qwen3:8b" -> qwen): eval.families overrides (distills), else the name's
    leading letters, so qwen2.5 and qwen3 are one family."""
    m = src.split(":", 1)[-1].lower()
    return (fams or {}).get(m) or (x.group() if (x := re.match(r"[a-z]+", m)) else m)


def check_independence(sim_src: str, model_sources: Sequence[str], annotator_sources: Sequence[str] = (),
                       fams: dict[str, str] | None = None, allow: bool = False) -> bool:
    """Refuse a simulator whose model family also feeds theta, directly or as a Dawid-Skene reliability annotator.
    allow (a declared leakage study only) returns True instead, and the run stamps it."""
    s = family(sim_src, fams)
    for srcs, why in ((model_sources, "also labeled theta"), (annotator_sources, "is a reliability annotator")):
        if s in {family(x, fams) for x in srcs}:
            if allow:
                return True
            raise ValueError(f"the simulator's model {sim_src} {why} {list(srcs)} (family {s}); leakage")
    return False


def fill(pans: I8, ents: pl.DataFrame, qs: pl.DataFrame) -> I8:
    """Cells the dense run skipped answer like a cooperative player: other category -> no, else unknown."""
    return np.where(pans >= 0, pans, np.where(applicable(ents, qs), player.UNKNOWN, NO)).astype(np.int8)


def oracle(filled: I8, raw_map: list[float], flip: float, seed: int) -> F64:
    """theta = raw map of the simulator's own answers with a keyed fraction of cells mirrored (yes <-> no): label
    noise on a perfect knowledge base (replaces the hard-coded flip curve)."""
    f = np.random.default_rng([seed, 3, round(flip * 1e4)]).random(filled.shape) < flip
    return np.asarray(raw_map, np.float64)[np.where(f, 4 - filled, filled)]


def simulator(ecfg: dict[str, Any], ents: pl.DataFrame, qs: pl.DataFrame, wd: pl.DataFrame,
              rd: Callable[[str], pl.DataFrame], srcs: list[str], tc: dict[str, Any],
              ann_srcs: Sequence[str] = ()) -> tuple[Answer, str, str, I8 | None, bool]:
    """(answer fn, description, its model as a label source, dense player answers or None, leak allowed and
    present); refuses theta's model family unless eval.allow_shared_sim."""
    # ponytail: per-kind slip stands in for humans who half-know numbers the hybrid sim reads off Wikidata
    extra = qs["kind"].replace_strict(ecfg.get("rho_kind") or {}, default=0.0, return_dtype=pl.Float64).to_numpy(
        writable=False)
    if ecfg["sim"] == "player":
        stem = str(ecfg["player"].get("labels") or "player")  # `make player [PLAYER=name]` -> labels_<stem>
        pl_lab = rd(stem)
        sim_src, pans = "llm:" + pl_lab["source"][0].removeprefix("player:"), matrix(pl_lab, qs, ents.height)
        if hyb := bool(ecfg["player"].get("wikidata_numeric")):  # rho still models a human half-remembering the year
            num = wd.filter(pl.col("source") == "wikidata").join(qs.filter(pl.col("kind") == "numeric"),
                                                                on="question_key", how="semi")
            wn = matrix(num, qs, ents.height)
            pans = np.where(wn >= 0, wn, pans)
        filled = fill(pans, ents, qs)

        fam, shift, th = families(qs), float(ecfg["player"].get("numeric_shift") or 0.0), qs["threshold"].to_numpy()
        order = {f: np.flatnonzero(fam == f)[np.argsort(th[fam == f])] for f in set(fam.tolist()) - {-1}}
        pos = np.zeros(qs.height, np.int64)
        for o in order.values():
            pos[o] = np.arange(len(o))

        # ponytail: a misremembered value moves its family's yes/no step one threshold, for the whole game
        def dense(u: F64, t: int, j: int, rho: float) -> int:
            if u[j, 0] < rho + extra[j]:
                return int(u[j, 1] * 5)
            if (f := int(fam[j])) < 0 or shift == 0:
                return int(filled[t, j])
            o, v = order[f], float(u[order[f][0], 2])
            k = -1 if v < shift / 2 else 1 if v < shift else 0
            return int(filled[t, o[min(max(int(pos[j]) + k, 0), len(o) - 1)]])
        ans, desc = dense, f"{pl_lab['source'][0]} (enwiki article, dense labels_{stem})" + (
            " + Wikidata numeric facts" if hyb else "") + (f", numeric step shift p={shift}" if shift else "")
    else:
        lab_b, pans, C_sim = rd("llm_b"), None, np.asarray(ecfg["C_sim"], np.float64)
        sim_src, th_sim = lab_b["source"][0], sim.theta_sim(ents, qs, wd, lab_b, srcs, tc)

        def llm_b(u: F64, t: int, j: int, rho: float) -> int:
            return sim.answer(u[j], float(th_sim[t, j]), C_sim, rho + extra[j])
        ans, desc = llm_b, "wikidata + labels_llm_b (raw map)"
    leak = check_independence(sim_src, srcs, ann_srcs, ecfg.get("families"), bool(ecfg.get("allow_shared_sim")))
    return ans, desc, sim_src, pans, leak


def references(ref: str | list[str | dict[str, str]] | None) -> list[dict[str, str]]:
    """eval.reference: a bundle path, or a list of paths / {path, knobs: served | full, name}. knobs full = the
    bundle's theta under Full's prior, knobs and exclusions (isolates the labels from the rest of a release)."""
    rs = [] if ref is None else [ref] if isinstance(ref, str) else ref
    return [{"path": r, "knobs": "served"} if isinstance(r, str) else {"knobs": "served", **r} for r in rs]


def bundle(ref: Path, ents: pl.DataFrame, qs: pl.DataFrame, na: float
           ) -> tuple[str, F64, F64, F64, en.EngineConfig, Mask]:
    """(name, theta, log prior, C, knobs, never-asked) of a served bundle exactly as deployed, on the current corpus."""
    rm = json.loads((ref / "manifest.json").read_text())
    if (rm.get("masks") or {}).get("enabled"):
        raise ValueError(f"{ref} serves question masks, which the engine no longer has")
    th, lp, nv = align(np.load(ref / "theta.npy").astype(np.float64), np.load(ref / "log_prior.npy"),
                       pl.read_parquet(ref / "entities.parquet")["qid"].to_list(), ents["qid"].to_list(),
                       pl.read_parquet(ref / "questions.parquet")["question_key"].to_list(),
                       qs["question_key"].to_list(), na)
    if lost := int(np.isinf(lp).sum()):
        print(f"{ref}: {lost} current entities are not in the bundle; it can never guess them")
    C, cfg = np.asarray(rm["C"], np.float64), en.EngineConfig.from_dict(rm["engine"])
    return f"{rm['version']} bundle", th, lp, C, cfg, nv


def _sha(xs: Iterable[str]) -> str:
    return hashlib.sha256("\n".join(xs).encode()).hexdigest()


def main(argv: list[str]) -> None:
    ap = argparse.ArgumentParser(prog="aki.eval.run")
    ap.add_argument("slug", nargs="?", default="")
    ap.add_argument("--study", help="YAML with model:/eval: sections deep-merged over configs/ (configs/studies/)")
    ap.add_argument("--rep", type=int, help="replicate r: target and response seeds = r, run dir suffix -r<r>")
    ap.add_argument("--no-report", action="store_true", help="skip reports/eval.md (array tasks; the reduce writes it)")
    args = ap.parse_args(argv)
    mcfg, ecfg = config.study(args.study, "model.yaml", "eval.yaml")
    if args.rep is not None:
        ecfg["seeds"] = {"target": args.rep, "response": args.rep}
    pinned = pins.verify(ecfg["pins"]) if ecfg.get("pins") else None
    if mcfg["theta"] != config.load("model.yaml")["theta"]:
        raise ValueError("a study cannot change model.theta (Full is theta.npy as built); use eval.theta_variants")
    corpus, tc, seed, n = config.ROOT / mcfg["corpus_dir"], mcfg["theta"], ecfg["seed"], ecfg["n_games"]
    tseed, rseed, boots = ecfg["seeds"]["target"], ecfg["seeds"]["response"], ecfg["bootstrap"]
    ents, qs = pl.read_parquet(corpus / "entities.parquet"), pl.read_parquet(corpus / "questions.parquet")

    @functools.cache
    def rd(p: str) -> pl.DataFrame:
        return schema.read_labels(corpus / f"labels_{p}.parquet", ents)

    wd, ens, rc = rd("wikidata"), list[str](ecfg.get("ensemble") or []), dict[str, Any](tc.get("reliability") or {})
    srcs, rel_on = [rd(p)["source"][0] for p in tc["sources"]], bool(rc.get("enabled"))
    floor = mcfg["emission"]["floor"]
    C = en.emission(mcfg["emission"]["C"], floor)
    full = schema.load_theta(corpus, ents).astype(np.float64)
    ann_srcs = [rd(a)["source"][0] for a in list[str](rc.get("annotators") or [])] if rel_on else []
    tune, test = split(ents, ecfg["tune_frac"], np.random.default_rng(seed))
    never, fam = en.excluded(qs["question_key"].to_list(), mcfg.get("exclude_questions")), families(qs)
    ans, sim_desc, sim_src, pans, leak = simulator(ecfg, ents, qs, wd, rd, srcs, tc, ann_srcs)
    if ff := ecfg.get("full_from"):  # Full must be the served bundle's theta; its tuned knobs unless fixed overrides
        ecfg["fixed"] = ecfg.get("fixed") or pins.bundle_knobs(ff, corpus, list(mcfg.get("exclude_questions") or []))
        pins.check_bundle(ff, mcfg, ecfg["fixed"], args.study)
    sl = ents["sitelinks"].to_numpy().astype(np.float64)
    base = en.EngineConfig.from_dict(mcfg["engine"])
    base = replace(base, p_cat=p_cat(base.p_cat))
    cat, pcs, eps = category_codes(ents), ecfg["p_cat_sim"], mcfg["prior"]["epsilon"]

    h_full = en.h_theta(full, C)
    if fx := ecfg.get("fixed"):  # frozen knobs: sensitivity studies must not retune per arm
        grid, best = list[dict[str, Any]](), {"gamma": fx["gamma"], "tau_guess": fx["tau_guess"]}
    else:
        tune_tg = targets(tune, sl, ecfg["gamma_sim"], n, tseed, popular=True)
        gg = ecfg["grid"]
        grid = [{"gamma": g, "tau_guess": t, **summarize(run(
            tune_tg, full, h_full, C, log_prior(sl, g, eps), replace(base, tau_guess=t), ans, ecfg["tune_rho"], rseed,
            cat, pcs, never=never), cat, boots, rseed)} for g in gg["gamma"] for t in gg["tau_guess"]]
        best = max(grid, key=lambda r: (r["success"], -r["questions"]))
    cfg = replace(base, tau_guess=best["tau_guess"])
    lp = log_prior(sl, best["gamma"], eps)

    def system(th: F64 = full, c: F64 = C, p: F64 = lp, e: en.EngineConfig = cfg, policy: str = "eig",
               hard: bool = False, nv: Mask | None = never, beta: float = 1.0) -> System:
        return th, (h_full if th is full and c is C else en.h_theta(th, c)), c, p, e, policy, hard, nv, beta

    llm_only: dict[str, F64] = {}  # theta from LLM labels alone, for the Wikidata-truth table

    def variant(v: dict[str, Any]) -> tuple[F64, list[str]]:
        """theta rebuilt in memory (theta.npy untouched) and the label profiles behind it. anchor: the reliability
        fit's latent truth is pinned to Wikidata yes/no on tuning cells instead of inferred from annotator agreement."""
        if bad := set(v) - VARIANT_KEYS:
            raise ValueError(f"theta_variants {v.get('name')}: unknown keys {sorted(bad)}")
        drop = set[str](v.get("drop") or [])
        kept = [p for p in tc["sources"] if p not in drop]
        ann = [a for a in list[str](rc.get("annotators") or []) if a not in drop | set(v.get("drop_annotators") or [])]
        rel = fit_reliability(ents, qs, corpus, kept, {**rc, "annotators": ann, "anchor": v.get(
            "anchor", rc.get("anchor", False))}, ecfg) if v.get("reliability", rel_on) else None
        c = np.load(corpus / "calibration_c.npy") if v.get("map", "raw") == "calibrated" else tc["raw_map"]
        llm_only[v["name"]] = assemble(ents, qs, wd.head(0), [rd(p) for p in kept], c, tc, rel).astype(np.float64)
        return assemble(ents, qs, wd, [rd(p) for p in kept], c, tc, rel).astype(np.float64), [*kept, *(
            ann if rel else [])]

    keep = set[str](ecfg.get("systems") or [])

    rank = np.argsort(np.argsort(-sl, kind="stable"))  # 0 = most sitelinks: a smaller corpus keeps the famous end
    tops = {int(k): rank < int(k) for k in list[int](ecfg.get("corpus_n") or []) if int(k) < ents.height}

    def want(name: str) -> bool:  # skip building (and loading the artifacts of) systems the run drops
        return not keep or name in keep
    systems: dict[str, System] = {
        "Full": system(),
        "Full, gamma=0": system(p=log_prior(sl, 0.0, eps)),
        **{f"Full, t_max {t}": system(e=replace(cfg, t_max=t)) for t in list[int](ecfg.get("t_max") or [])},
        **{f"Full, p_cat {p_cat(p):.3g}": system(e=replace(cfg, p_cat=p_cat(p))) for p in list[float](
            ecfg.get("p_cat") or [])},
        "B0 random question": system(policy="random"),
        "B2 prior only": system(e=replace(cfg, t_max=0, extend=0)),  # guesses straight after the category turn
        "B3 hard elimination": system(hard=True),
        "B4 half-split question": system(policy="half"),
        **{f"Full, sibling beta {b:g}": system(beta=float(b)) for b in list[float](ecfg.get("beta_sibling") or [])},
        **{f"Full, corpus top {k}": system(p=np.where(tops[k], lp, -np.inf)) for k in tops}}
    full_lin = [*list[str](tc["sources"]), *(list[str](rc.get("annotators") or []) if rel_on else [])]
    lineage: dict[str, list[str] | None] = {}
    if never.any():
        systems["Full, all questions"] = system(nv=None)
    for v in (v for v in list[dict[str, Any]](ecfg.get("theta_variants") or []) if want(v["name"])):
        if "oracle_flip" in v:
            if pans is None:
                raise ValueError(f"{v['name']}: oracle_flip needs the dense player (sim: player)")
            systems[v["name"]] = system(oracle(fill(pans, ents, qs), tc["raw_map"], float(v["oracle_flip"]), seed))
            lineage[v["name"]] = [str(ecfg["player"].get("labels") or "player")]
            continue
        th, lineage[v["name"]] = variant(v)
        systems[v["name"]] = system(th)
    if kinds := list[str](ecfg.get("stack") or []):  # supervised theta (aki.model.stack), fit on gold cells only
        sc: dict[str, Any] = tc["stack"]
        if leaked := [p for p in sc["sources"] if rd(p)["source"][0] == sim_src]:
            raise ValueError(f"stack features {leaked} are the simulator's own model")
        _, _, cs, jr, hard = stack.load(mcfg)
        for k in (k for k in kinds if want(f"Stack: {k}")):
            systems[f"Stack: {k}"] = system(stack.theta(cs, full.shape, stack.fitter(sc, k), sc, tc, jr, hard).astype(
                np.float64))
            lineage[f"Stack: {k}"] = [*sc["sources"], sc["judge"]]
    report: list[str] = []
    if pans is not None:  # theta -> player-answer channel, fit on tuning entities only
        C_fit = en.fit_emission(full[tune], pans[tune], floor)
        systems["Full, fitted C"] = system(c=C_fit)
        report += ["## Fitted emission (tuning entities; rows: truth no, yes)", md(
            [{"C": k, **{a: float(v) for a, v in zip(ANSWERS, r, strict=True)}}
             for k, m in (("config", C), ("fit", C_fit)) for r in m])]
    if ens and want("Ensemble " + "+".join(ens)):  # raw-map mean over labelers: a simulator-overlap diagnostic
        name = "Ensemble " + "+".join(ens)
        systems[name], lineage[name] = system(assemble(ents, qs, wd, [rd(p) for p in ens], tc["raw_map"], tc).astype(
            np.float64)), ens
    for r in references(ecfg.get("reference")):
        name, th_ref, lp_ref, C_ref, e_ref, nv_ref = bundle(config.ROOT / r["path"], ents, qs, float(tc["na"]))
        if r["knobs"] == "full":  # entities the bundle lacks stay unguessable; questions it lacks stay unasked
            name = r.get("name") or f"{name.removesuffix(' bundle')} theta @ Full knobs"
            systems[name] = system(th_ref, p=np.where(np.isinf(lp_ref), -np.inf, lp), nv=never | nv_ref)
        else:
            systems[r.get("name") or name] = system(th_ref, C_ref, lp_ref, e_ref, nv=nv_ref)
        lineage[r.get("name") or name] = None
    if keep:
        systems = {k: v for k, v in systems.items() if k in keep}
    if "Full" not in systems:
        raise ValueError("eval.systems must keep Full: every paired difference is against it")
    fams, sim_fam = ecfg.get("families"), family(sim_src, ecfg.get("families"))
    shares = {k: None if (lin := lineage.get(k, full_lin)) is None else any(
        family(rd(p)["source"][0], fams) == sim_fam for p in lin) for k in systems}
    variant({"name": "Full"})
    W = matrix(wd.filter(pl.col("source") == "wikidata"), qs, ents.height)[test]
    lq: dict[str, Any] = {"truth": {k: truth_quality(th[test], W) for k, th in llm_only.items() if k in systems}}
    report += ["## Label quality vs Wikidata truth (test cells Wikidata decides; theta from LLM labels alone)",
               md([{"theta": k, **v} for k, v in lq["truth"].items()])]
    if pans is not None:
        thetas = {k: systems[k][0] for k in systems if k == "Full" or lineage.get(k) is not None}
        lq["player"] = {k: quality(th[test], pans[test], C) for k, th in thetas.items()}
        report += ["## Label quality vs player (test entities, applicable cells)",
                   md([{"theta": k, **v} for k, v in lq["player"].items()])]

    if (ts := ecfg.get("target_split", "test")) not in ("test", "tune"):
        raise ValueError(f"eval.target_split {ts!r}: test | tune")
    pool = tune if ts == "tune" else test  # tune: entities theta was never selected on (05 selection-bias check)
    sets = {"popularity": targets(pool, sl, ecfg["gamma_sim"], n, tseed, True),
            "uniform": np.repeat(pool, c) if (c := ecfg.get("census")) else targets(pool, sl, 0, n, tseed, False)}
    pc: dict[str, Any] = ecfg.get("primary") or {}
    contrasts = [(str(a), str(b)) for a, b in list[list[str]](pc.get("contrasts") or [])]
    if missing := {k for x in contrasts for k in x} - set(systems):
        raise ValueError(f"primary contrasts name systems not in this run: {sorted(missing)}")
    if contrasts and (pc["targets"] not in sets or pc["rho"] not in ecfg["rho"]):
        raise ValueError(f"primary condition {pc['targets']}, rho {pc['rho']} is not evaluated")
    rows, prim, frames = list[dict[str, Any]](), list[dict[str, Any]](), list[pl.DataFrame]()
    scale = list[dict[str, Any]]()
    for tname, tg in sets.items():
        for rho in ecfg["rho"]:
            out = {k: run(tg, th, h, c, p, e, ans, rho, rseed, cat, pcs, pol, hd, nv, beta=b, fam=fam)
                   for k, (th, h, c, p, e, pol, hd, nv, b) in systems.items()}
            f = out["Full"].ok.astype(np.float64)
            for k, gm in out.items():
                d = cluster_diff(tg, f, gm.ok.astype(np.float64), boots, rseed) if k != "Full" else {
                    "diff": NAN, "diff_ci": None, "p": NAN}
                rows.append({"targets": tname, "rho": rho, "system": k, "shares_sim_model": shares[k],
                             **summarize(gm, cat, boots, rseed), "diff_vs_full": d["diff"], "diff_ci": d["diff_ci"],
                             "p_vs_full": d["p"]})
                frames.append(trace_frame(tname, rho, k, gm))
            scale += [{"targets": tname, "rho": rho, **scaling(k, tops[k], tg, out["Full"], out[s], boots, rseed)}
                      for k in tops if (s := f"Full, corpus top {k}") in out]
            if tname == pc.get("targets") and rho == pc.get("rho"):
                for a, b in contrasts:
                    s, q = (cluster_diff(tg, getattr(out[a], m).astype(np.float64), getattr(out[b], m).astype(
                        np.float64), boots, rseed) for m in ("ok", "turns"))
                    prim.append({"contrast": f"{b} - {a}", "success_b": float(out[b].ok.mean()), "diff": s["diff"],
                                 "diff_ci": s["diff_ci"], "p": s["p"], "dq_all": q["diff"], "dq_ci": q["diff_ci"]})
    for r, p in zip(prim, holm([r["p"] for r in prim]), strict=True):
        r["p_holm"] = p

    slug = f"-{args.slug or Path(args.study or '').stem}".rstrip("-") + ("" if args.rep is None else f"-r{args.rep}")
    run_dir = config.run_dir(f"eval-{corpus.name}{slug}")
    (run_dir / "artifacts").mkdir(parents=True, exist_ok=True)
    qids, theta_sha = ents["qid"].to_list(), hashlib.sha256(np.load(corpus / "theta.npy").tobytes()).hexdigest()
    manifest = {"split_seed": seed, "tune_frac": ecfg["tune_frac"], "seeds": ecfg["seeds"],
                "census": ecfg.get("census"),
                "entities_sha256": schema.corpus_sha(ents), "questions_sha256": _sha(qs["question_key"].to_list()),
                "split_sha256": _sha(["tune", *(qids[i] for i in tune), "test", *(qids[i] for i in test)]),
                "theta_sha256": theta_sha, "labels_sha256": {f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f
                                                             in sorted(corpus.glob("labels_*.parquet"))},
                "tune": [qids[i] for i in tune], "test": [qids[i] for i in test]}
    prov = {"config_hash": config.config_hash(mcfg, ecfg), "git_sha": config.git_sha(), "study": args.study,
            "corpus": mcfg["corpus_dir"], "llm": ", ".join(srcs), "sim": sim_desc, "theta_sha256": theta_sha,
            "split_sha256": manifest["split_sha256"], "seeds": f"split {seed}, target {tseed}, response {rseed}",
            "full_from": ecfg.get("full_from"), "target_split": ts, "shared_sim_allowed": leak,
            **({"pins": pinned} if pinned else {})}
    (run_dir / "split.json").write_text(rows_json(manifest))
    (run_dir / "config.yaml").write_text(yaml.safe_dump({"model": mcfg, "eval": ecfg, "provenance": prov, "tuned": {
        "gamma": best["gamma"], "tau_guess": best["tau_guess"]}}, sort_keys=False))
    (run_dir / "metrics.json").write_text(rows_json({"provenance": prov, "tuning": grid, "test": rows,
                                                     "primary": prim, "scaling": scale, "label_quality": lq}))
    tr = pl.concat(frames)
    tr.with_columns(target_qid=pl.Series(qids).gather(tr["target"])).write_parquet(run_dir / "artifacts/traces.parquet")
    cols = ("targets", "rho", "system", "success", "success_ci", "questions_all", "questions", "diff_vs_full",
            "diff_ci", "p_vs_full", "shares_sim_model")
    sec = ("targets", "rho", "system", "first_guess", "success@10", "success@20", "success@30", "questions_p90",
           "wrong_sure", "macro_entity", "all_fail", *(f"success_{c}" for c in CATEGORIES))
    if pinned:
        (run_dir / "pins.json").write_text(rows_json(pinned))
    print(f"tuned gamma={best['gamma']} tau={best['tau_guess']}; {run_dir}")
    for r in rows:
        print(f"{r['targets']:>10} rho={r['rho']:.1f} {r['system']:<32} success={r['success']:.3f} "
              f"q_all={r['questions_all']:.1f} d={r['diff_vs_full']:+.3f}")
    if args.no_report:
        return
    (rpt := config.ROOT / "reports/eval.md").parent.mkdir(parents=True, exist_ok=True)
    rpt.write_text("\n\n".join([
        *header("Simulated-player evaluation", "make eval", prov),
        f"Entities: {len(tune)} tuning / {len(test)} test, stratified by category. {n} games per condition"
        + (f" ({c} attempts per test entity for uniform targets)" if (c := ecfg.get("census")) else "")
        + ". Arms share targets and keyed answer noise (common random numbers). Success = correct guess within the "
        f"game (category turn first, not counted; 3 guesses; {cfg.t_max} questions unless the system says otherwise, "
        f"+{cfg.extend} per rejected guess). `questions` = mean over successful games, `questions_all` over all. "
        "CIs: Wilson (success). `diff_vs_full`: paired success difference vs Full with a target-clustered bootstrap "
        "CI and sign-flip p, exploratory (uncorrected). `shares_sim_model`: a label profile behind this theta "
        f"(source or reliability annotator) is the simulator's model. {int(never.sum())} questions never asked "
        "(model.yaml exclude_questions) except in `Full, all questions`; extra slip by question kind on top of rho: "
        f"{ecfg.get('rho_kind') or {}}.",
        *([f"## Primary contrasts ({pc['targets']} targets, rho = {pc['rho']}; Holm over this family)", md(prim)]
          if prim else []),
        *([f"## Tuning (tuning split, popularity targets, rho = {ecfg['tune_rho']})",
           f"Chosen: gamma = {best['gamma']}, tau_guess = {best['tau_guess']}.",
           md([{k: r[k] for k in ("gamma", "tau_guess", "success", "success_ci", "questions")} for r in grid])]
          if grid else [f"## Tuning\n\nFixed by config: gamma = {best['gamma']}, tau_guess = {best['tau_guess']}."]),
        *report, *(["## Corpus size (theta and questions fixed; the prior is cut to the n most-linked entities)",
                    "Targets outside the cut count as failures in `success`; `success_covered` and `diff_covered` "
                    "(vs Full, paired) use only targets inside it.", md(scale)] if scale else []),
        "## Test split", md([{k: r[k] for k in cols} for r in rows]),
        "## Secondary endpoints", md([{k: r[k] for k in sec} for r in rows]),
    ]) + "\n")


if __name__ == "__main__":
    main(sys.argv[1:])
