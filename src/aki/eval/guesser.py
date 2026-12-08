# AI was used to assist with code generation in this package.
"""LLM asker baselines against the granite player under play()'s budget. bank: picks unasked bank
questions by id, answered from the same dense player table and keyed noise as the engine, so games pair exactly with
`make eval`; free: asks anything, answered live. Guesses are matched to corpus labels; an unmatched guess is spent.
`agree` (J9) measures how often the live one-question player matches its dense 40-question labels; `live` replays the
engines on the free games' targets with live answers, so engine vs free asker hear the same channel."""

import argparse
import functools
import json
import os
import re
import sys
import zlib
from collections import defaultdict
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from difflib import get_close_matches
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
from aki.eval.run import (
    F64,
    I64,
    N_CAT,
    Games,
    Trace,
    attempts,
    check_independence,
    draws,
    family,
    run,
    simulator,
    summarize,
    targets,
    trace_frame,
)
from aki.eval.stats import cluster_diff, mcnemar
from aki.labeling.ollama import Ollama, OllamaConfig
from aki.model import engine as en
from aki.model.prior import log_prior
from aki.model.theta import assemble, matrix
from aki.report import rows_json

SYSTEM = (Path(__file__).parent / "guesser_prompt.txt").read_text()
SAY = ("Yes", "Probably", "Don't know", "Probably not", "No")
type Ask = Callable[[F64, int, int | str, float], int]  # the game's keyed uniform table, target, bank id or free text
type Move = Callable[[int, list[str], list[int], int, int], tuple[str, str, str]]  # category, transcript, allowed, q, g


def norm(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", s.casefold()).strip()


class Guesser:
    def __init__(self, llm: Ollama, ents: pl.DataFrame, qs: pl.DataFrame, bank: bool,
                 never: npt.NDArray[np.bool_] | None = None) -> None:
        self.llm, self.bank, self.text = llm, bank, qs["text"].to_list()
        self.by_label: defaultdict[str, list[int]] = defaultdict(list)
        for i, lab in enumerate(ents["label"].to_list()):
            self.by_label[norm(lab)].append(i)
        off = np.zeros(qs.height, np.bool_) if never is None else never  # the engine's excluded questions are off too
        self.app = [[j for j, a in enumerate(qs["applies_to"].to_list()) if c in a and not off[j]] for c in CATEGORIES]
        self.system = [SYSTEM.format(category=c, rules=(
            "Pick your question by id from this list:\n" + "\n".join(f"q{j}: {self.text[j]}" for j in self.app[k]))
            if bank else f"Ask yes/no questions about the {c}.") for k, c in enumerate(CATEGORIES)]
        self.failed = 0

    def match(self, guess: str) -> list[int]:
        """Entities whose normalized label is the guess (or within difflib 0.9); labels are not unique."""
        hit = get_close_matches(norm(guess), list(self.by_label), n=1, cutoff=0.9)
        return self.by_label[hit[0]] if hit else []

    def move(self, k: int, log: list[str], allowed: list[int], q_left: int, g_left: int) -> tuple[str, str, str]:
        q = {"type": "string", "enum": [f"q{j}" for j in allowed]} if self.bank else {"type": "string"}
        fmt = {"type": "object", "required": ["action", "question", "guess"], "properties": {
            "action": {"type": "string", "enum": ["ask", "guess"] if q_left > 0 else ["guess"]}, "question": q,
            "guess": {"type": "string"}}}
        user = "\n".join(["Transcript so far:", *(log or ["(none)"]), "",
                          f"{q_left} questions and {g_left} guesses left. Your move."])
        try:
            out = json.loads(self.llm.chat(self.system[k], user, [], fmt))
            return str(out["action"]), str(out["question"]), str(out["guess"])
        except (json.JSONDecodeError, KeyError, TypeError):
            self.failed += 1  # reported in provenance; the turn becomes an empty, spent guess
            return "guess", "", ""


def play_llm(move: Move, match: Callable[[str], list[int]], ans: Ask, text: list[str], bank: bool, target: int,
             k: int, cfg: en.EngineConfig, rho: float, u: F64, allowed: list[int]) -> tuple[bool, int, int, list[str]]:
    """(won, questions, guesses, transcript) under play()'s budget: t_max questions, max_guesses, +extend per wrong
    guess. Category k is already named. ans gets the game's keyed table u, as the engine's answers do."""
    log, asked, turn, t_max, g_left = list[str](), set[int](), 0, cfg.t_max, cfg.max_guesses
    while g_left > 0:
        act, q, g = move(k, log, [j for j in allowed if j not in asked], t_max - turn, g_left)
        if act == "ask" and turn < t_max:
            j = int(q[1:]) if bank else -1
            a = ans(u, target, j if bank else q, rho)
            asked.add(j)
            log.append(f"Q{turn + 1}: {text[j] if bank else q} -> {SAY[a]}")
            turn += 1
        elif target in match(g):
            return True, turn, cfg.max_guesses - g_left + 1, [*log, f"Guess: {g} -> Yes"]
        else:
            log.append(f"Guess: {g or '(none)'} -> No, that's not it.")
            g_left, t_max = g_left - 1, t_max + cfg.extend
    return False, turn, cfg.max_guesses, log


def free_answer(pl_sim: player.Player, rseed: int, rep: int) -> Ask:
    """Live answers to free text; slip draws keyed by (response seed, attempt, target, question text)."""
    def ans(_u: F64, t: int, q: int | str, rho: float) -> int:
        key = zlib.crc32(norm(str(q)).encode())
        return pl_sim.answer(np.random.default_rng([rseed, 2, rep, t, key]).random(3), t, q, rho)
    return ans


def uniform_subset(test: I64, n: int, tseed: int) -> I64:
    """n distinct test entities, keyed: with census targets each plays attempt 0, so it pairs with the eval run."""
    return np.random.default_rng([tseed, 4]).permutation(test)[:n]


def main(argv: list[str]) -> None:
    ap = argparse.ArgumentParser(prog="aki.eval.guesser")
    ap.add_argument("mode", choices=["bank", "free", "agree", "live"])
    ap.add_argument("--study", help="YAML overlay (configs/studies/)")
    ap.add_argument("--asker", help="Ollama model tag; default eval.guesser.model")
    ap.add_argument("--rep", type=int, help="replicate: target and response seeds = r (pair with eval --rep r)")
    args = ap.parse_args(argv)
    mcfg, ecfg = config.study(args.study, "model.yaml", "eval.yaml")
    if args.rep is not None:
        ecfg["seeds"] = {"target": args.rep, "response": args.rep}
    pinned = pins.verify(ecfg["pins"]) if ecfg.get("pins") else None
    gc, corpus, seed, tc = ecfg["guesser"], config.ROOT / mcfg["corpus_dir"], ecfg["seed"], mcfg["theta"]
    tseed, rseed, boots, fams = ecfg["seeds"]["target"], ecfg["seeds"]["response"], ecfg["bootstrap"], ecfg.get(
        "families")
    ents, qs = pl.read_parquet(corpus / "entities.parquet"), pl.read_parquet(corpus / "questions.parquet")

    @functools.cache
    def rd(p: str) -> pl.DataFrame:
        return schema.read_labels(corpus / f"labels_{p}.parquet", ents)
    rc = dict[str, Any](tc.get("reliability") or {})
    if rc.get("enabled"):
        raise ValueError("guesser engines rebuild theta as a raw map; reliability-enabled theta is not supported")
    wd, srcs = rd("wikidata"), [rd(p)["source"][0] for p in tc["sources"]]
    dense, sim_desc, sim_src, _, _ = simulator(ecfg, ents, qs, wd, rd, srcs, tc)
    live = "player:" + str(ecfg["player"]["model"])
    check_independence(live, srcs, (), fams)
    if family(live, fams) != family(sim_src, fams):
        raise ValueError(f"live player {live} and dense player {sim_src} are different families")
    pl_sim = player.load(ents, qs, ecfg["player"]) if args.mode != "bank" else None
    name = args.asker or str(gc["model"])
    tag = args.mode + ("" if args.mode in ("agree", "live") else f"-{re.sub(r'[^a-z0-9.]+', '_', name.lower())}") \
        + ("" if args.rep is None else f"-r{args.rep}")
    run_dir = config.run_dir(f"guesser-{tag}")
    (run_dir / "artifacts").mkdir(parents=True, exist_ok=True)
    prov: dict[str, Any] = {"config_hash": config.config_hash(mcfg, ecfg), "git_sha": config.git_sha(),
                            "sim": sim_desc, "live_player": live, "seeds": ecfg["seeds"], "study": args.study,
                            **({"pins": pinned} if pinned else {})}
    if pinned:
        (run_dir / "pins.json").write_text(rows_json(pinned))
    if args.mode == "agree":
        assert pl_sim is not None
        lab = matrix(rd(str(ecfg["player"]["labels"])), qs, ents.height)
        cells = np.argwhere(lab >= 0)
        pick = cells[np.random.default_rng([seed, 5]).choice(len(cells), int(gc["agree_cells"]), replace=False)]
        qtext = [qs["text"][j] for j in pick[:, 1].tolist()]
        with ThreadPoolExecutor(int(gc["workers"])) as ex:
            got = np.array(list(ex.map(pl_sim.ask, pick[:, 0].tolist(), qtext)), np.int8)
        want = lab[pick[:, 0], pick[:, 1]]
        firm = (want != player.UNKNOWN) & (got != player.UNKNOWN)
        res = {"cells": len(pick), "exact": float((got == want).mean()),
               "polarity_on_firm": float(((got < 2) == (want < 2))[firm].mean()), "firm_both": float(firm.mean()),
               "confusion": np.histogram2d(want, got, bins=[np.arange(6)] * 2)[0].astype(int).tolist(),
               "live_parse_failures": len(pl_sim.failed), "player_digest": pl_sim.llm.digest}
        (run_dir / "metrics.json").write_text(rows_json({"provenance": prov, "agreement": res}))
        print(f"live vs dense: exact {res['exact']:.3f}, polarity on firm {res['polarity_on_firm']:.3f} -> {run_dir}")
        return

    lab_cfg, host = config.load("labeling.yaml"), os.environ.get("AKI_ASKER_HOST") or gc.get("host")  # SCC: own GPU
    llm = None if args.mode == "live" else Ollama(OllamaConfig.from_cfg(
        lab_cfg, name, options=gc["options"], max_retries=gc["max_retries"], **({"host": host} if host else {})))
    if llm and family("llm:" + name, fams) == family(live, fams):
        raise ValueError(f"asker {name} shares the player's family: it would be answering itself")
    if ff := ecfg.get("full_from"):
        knobs = pins.bundle_knobs(ff, corpus, list(mcfg.get("exclude_questions") or []))
        pins.check_bundle(ff, mcfg, knobs, args.study)
    else:
        knobs = yaml.safe_load((config.ROOT / gc["run"] / "config.yaml").read_text())["tuned"]
    never = en.excluded(qs["question_key"].to_list(), mcfg.get("exclude_questions"))
    bank = args.mode == "bank"
    gs = Guesser(llm, ents, qs, bank, never) if llm else None
    cat, sl, text = category_codes(ents), ents["sitelinks"].to_numpy().astype(np.float64), qs["text"].to_list()
    _, test = split(ents, ecfg["tune_frac"], np.random.default_rng(seed))
    cfg = replace(en.EngineConfig.from_dict(mcfg["engine"]), tau_guess=knobs["tau_guess"])
    lp, pcs = log_prior(sl, knobs["gamma"], mcfg["prior"]["epsilon"]), ecfg["p_cat_sim"]
    C = en.emission(mcfg["emission"]["C"], mcfg["emission"]["floor"])
    full = schema.load_theta(corpus, ents).astype(np.float64)
    b2 = replace(cfg, t_max=0, extend=0)  # run.py's baselines on Full theta: same constructions, same keyed games
    specs = list[dict[str, Any]](gc.get("engines") or [])
    engines: dict[str, tuple[F64, en.EngineConfig, str, bool]] = {"Full": (full, cfg, "eig", False), **{
        e["name"]: (assemble(ents, qs, wd, [rd(p) for p in tc["sources"] if p not in e["drop"]], tc["raw_map"], tc)
                    .astype(np.float64) if e.get("drop") else full, b2 if e.get("prior_only") else cfg,
                    str(e.get("policy", "eig")), bool(e.get("hard"))) for e in specs}}
    system = f"LLM asker {args.mode} ({name})"
    if gs is None:  # live: engines named in live_engines only, answered by the live player on dense's keyed slips
        assert pl_sim is not None
        engines = {f"{k} (live player)": engines[k] for k in list[str](gc["live_engines"])}

    def bank_ans(u: F64, t: int, q: int | str, rho: float) -> int:
        return dense(u, t, int(q), rho)

    def live_ans(u: F64, t: int, j: int, rho: float) -> int:
        assert pl_sim is not None
        return pl_sim.answer(u[j], t, j, rho)
    rows, games, frames = list[dict[str, Any]](), list[dict[str, Any]](), list[pl.DataFrame]()
    for tname in ("popularity", "uniform"):
        for cond in list[dict[str, Any]](gc["conditions"]):
            rho, n = float(cond["rho"]), int(cond["n"])
            tg: I64 = targets(test, sl, ecfg["gamma_sim"], ecfg["n_games"], tseed, True)[:n] if tname == "popularity" \
                else uniform_subset(test, n, tseed) if ecfg.get("census") else targets(
                    test, sl, 0, ecfg["n_games"], tseed, False)[:n]
            rep, cond_tag = attempts(tg), {"targets": tname, "rho": rho}
            if gs is None:
                for ename, (th, ecf, pol, hard) in engines.items():
                    eg = run(tg, th, en.h_theta(th, C), C, lp, ecf, live_ans, rho, rseed, cat, pcs, pol, hard, never,
                             workers=int(gc["workers"]))
                    rows.append({**cond_tag, "system": ename, **summarize(eg, cat, boots, rseed)})
                    frames.append(trace_frame(tname, rho, ename, eg))
                    print(f"{cond_tag} {ename}={eg.ok.mean():.3f}", flush=True)
                continue
            assert gs is not None

            def one(i: int, tg: I64 = tg, rho: float = rho, rep: I64 = rep) -> tuple[bool, int, int, list[str]]:
                u, _ = draws(rseed, int(rep[i]), int(tg[i]), qs.height)
                k = sim.category(u[-1], int(cat[tg[i]]), N_CAT, pcs, rho)
                ans: Ask = bank_ans if pl_sim is None else free_answer(pl_sim, rseed, int(rep[i]))
                return play_llm(gs.move, gs.match, ans, text, bank, int(tg[i]), k, cfg, rho, u, gs.app[k])
            with ThreadPoolExecutor(int(gc["workers"])) as ex:
                res = list(ex.map(one, range(len(tg))))
            na = np.full(len(tg), -1, np.int64)
            llm_g = Games(tg, rep, np.array([r[0] for r in res]), np.array([r[1] for r in res], np.int64),
                          np.array([r[2] for r in res], np.int64), na, [Trace(won=r[0], turns=r[1]) for r in res])
            rows.append({**cond_tag, "system": system, **summarize(llm_g, cat, boots, rseed)})
            frames.append(trace_frame(tname, rho, system, llm_g))
            for ename, (th, ecf, pol, hard) in engines.items():
                eg = run(tg, th, en.h_theta(th, C), C, lp, ecf, dense, rho, rseed, cat, pcs, pol, hard, never)
                d = cluster_diff(tg, llm_g.ok.astype(np.float64), eg.ok.astype(np.float64), boots, rseed)
                rows.append({**cond_tag, "system": ename, **summarize(eg, cat, boots, rseed),
                             "diff_vs_llm": d["diff"], "diff_ci": d["diff_ci"], "p_vs_llm": d["p"],
                             "p_mcnemar": mcnemar(llm_g.ok, eg.ok)})
                frames.append(trace_frame(tname, rho, ename, eg))
                print(f"{cond_tag} {ename}={eg.ok.mean():.3f} LLM={llm_g.ok.mean():.3f} p={d['p']:.3g}", flush=True)
            games += [{**cond_tag, "target": str(ents["qid"][int(t)]), "label": str(ents["label"][int(t)]),
                       "rep": int(r), "won": bool(x[0]), "log": x[3]} for t, r, x in zip(tg, rep, res, strict=True)]
    prov |= {**({"asker": name, "asker_digest": llm.digest, "asker_parse_failures": gs.failed} if llm and gs else {}),
             "knobs": knobs, "engines": list(engines), "full_from": ff or gc["run"],
             **({"player_digest": pl_sim.llm.digest, "player_parse_failures": len(pl_sim.failed)} if pl_sim else {})}
    (run_dir / "config.yaml").write_text(yaml.safe_dump({"model": mcfg, "eval": ecfg, "provenance": prov},
                                                        sort_keys=False))
    (run_dir / "metrics.json").write_text(rows_json({"provenance": prov, "test": rows}))
    (run_dir / "transcripts.jsonl").write_text("".join(json.dumps(g) + "\n" for g in games))
    tr = pl.concat(frames)
    tr.with_columns(target_qid=pl.Series(ents["qid"].to_list()).gather(tr["target"])).write_parquet(
        run_dir / "artifacts/traces.parquet")
    print(f"-> {run_dir}")


if __name__ == "__main__":
    main(sys.argv[1:])
