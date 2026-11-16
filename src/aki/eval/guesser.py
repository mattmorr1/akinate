"""LLM guesser baselines (E-05): an LLM plays the asker against the article-reading player under play()'s rules.

bank: picks an unasked question of the named category by id (schema enum; player answers stay cached per cell).
free: asks anything. Guesses are free text matched to corpus labels; an unmatched guess is spent.
"""

import json
import re
import sys
from collections import defaultdict
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from datetime import date
from difflib import get_close_matches
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import yaml

from aki import config
from aki.data import schema
from aki.data.schema import CATEGORIES, category_codes, split
from aki.eval import player, sim
from aki.eval.run import I64, N_CAT, mcnemar, run, summarize, targets
from aki.labeling.ollama import Ollama, OllamaConfig
from aki.model import engine as en
from aki.model.prior import log_prior

SYSTEM = (Path(__file__).parent / "guesser_prompt.txt").read_text()
SAY = ("Yes", "Probably", "Don't know", "Probably not", "No")
type Ask = Callable[[np.random.Generator, int, int | str, float], int]  # bank question id or free text
type Move = Callable[[int, list[str], list[int], int, int], tuple[str, str, str]]  # category, transcript, allowed, q, g


def norm(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", s.casefold()).strip()


class Guesser:
    def __init__(self, llm: Ollama, ents: pl.DataFrame, qs: pl.DataFrame, bank: bool) -> None:
        self.llm, self.bank, self.text = llm, bank, qs["text"].to_list()
        self.by_label: defaultdict[str, list[int]] = defaultdict(list)
        for i, lab in enumerate(ents["label"].to_list()):
            self.by_label[norm(lab)].append(i)
        self.app = [[j for j, a in enumerate(qs["applies_to"].to_list()) if c in a] for c in CATEGORIES]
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


def play_llm(move: Move, match: Callable[[str], list[int]], ans: Ask, text: list[str], bank: bool,
             target: int, k: int, cfg: en.EngineConfig, rho: float, rng: np.random.Generator,
             allowed: list[int]) -> tuple[bool, int, list[str]]:
    """Same budget as play(): t_max questions, max_guesses, +extend per wrong guess. Category k is already named."""
    log, asked, turn, t_max, g_left = list[str](), set[int](), 0, cfg.t_max, cfg.max_guesses
    while g_left > 0:
        act, q, g = move(k, log, [j for j in allowed if j not in asked], t_max - turn, g_left)
        if act == "ask" and turn < t_max:
            j = int(q[1:]) if bank else -1
            a = ans(rng, target, j if bank else q, rho)
            asked.add(j)
            log.append(f"Q{turn + 1}: {text[j] if bank else q} -> {SAY[a]}")
            turn += 1
        elif target in match(g):
            return True, turn, [*log, f"Guess: {g} -> Yes"]
        else:
            log.append(f"Guess: {g or '(none)'} -> No, that's not it.")
            g_left, t_max = g_left - 1, t_max + cfg.extend
    return False, turn, log


def main(mode: str) -> None:
    mcfg, ecfg = config.load("model.yaml"), config.load("eval.yaml")
    gc, corpus, seed = ecfg["guesser"], config.ROOT / mcfg["corpus_dir"], ecfg["seed"]
    tuned = yaml.safe_load((config.ROOT / gc["run"] / "config.yaml").read_text())["tuned"]
    ents, qs = pl.read_parquet(corpus / "entities.parquet"), pl.read_parquet(corpus / "questions.parquet")
    lab = config.load("labeling.yaml")
    llm = Ollama(OllamaConfig(host=gc["host"], model=gc["model"], cache_dir=config.ROOT / lab["cache_dir"],
                              options=gc["options"], timeout_s=lab["timeout_s"], max_retries=gc["max_retries"]))
    gs, pl_sim, bank = Guesser(llm, ents, qs, mode == "bank"), player.load(ents, qs, ecfg["player"]), mode == "bank"
    cat, sl, text = category_codes(ents), ents["sitelinks"].to_numpy().astype(np.float64), qs["text"].to_list()
    _, test = split(ents, ecfg["tune_frac"], np.random.default_rng(seed))
    cfg = replace(en.EngineConfig.from_dict(mcfg["engine"]), tau_guess=tuned["tau_guess"])
    lp = log_prior(sl, tuned["gamma"], mcfg["prior"]["epsilon"])
    C, full = en.emission(mcfg["emission"]["C"], mcfg["emission"]["floor"]), schema.load_theta(corpus, ents).astype(
        np.float64)
    rows, games = list[dict[str, Any]](), list[dict[str, Any]]()
    for popular in (True, False):
        tg: I64 = targets(test, sl, ecfg["gamma_sim"], ecfg["n_games"], seed, popular)[: gc["n_games"]]
        for rho in gc["rho"]:
            def one(i: int, tg: I64 = tg, rho: float = rho) -> tuple[bool, int, list[str]]:
                rng = np.random.default_rng([seed, i])
                k = sim.category(rng, int(cat[tg[i]]), N_CAT, ecfg["p_cat_sim"], rho)
                return play_llm(gs.move, gs.match, pl_sim.answer, text, bank, int(tg[i]), k, cfg, rho, rng, gs.app[k])
            with ThreadPoolExecutor(gc["workers"]) as ex:
                res = list(ex.map(one, range(len(tg))))
            ok, qn = np.array([r[0] for r in res]), np.array([r[1] for r in res], np.int64)
            fok, fqn = run(tg, full, en.h_theta(full, C), C, lp, cfg, pl_sim.answer, rho, seed, cat,
                           ecfg["p_cat_sim"], workers=ecfg["player"]["workers"])
            tag = {"targets": "popularity" if popular else "uniform", "rho": rho}
            rows += [{**tag, "system": f"LLM guesser ({mode})", **summarize(ok, qn, ecfg["bootstrap"], seed),
                      "p_vs_full": mcnemar(fok, ok)},
                     {**tag, "system": "Full", **summarize(fok, fqn, ecfg["bootstrap"], seed),
                      "p_vs_full": float("nan")}]
            games += [{**tag, "target": str(ents["qid"][int(t)]), "label": str(ents["label"][int(t)]),
                       "won": bool(r[0]), "log": r[2]} for t, r in zip(tg, res, strict=True)]
            print(f"{tag} LLM={ok.mean():.3f} Full={fok.mean():.3f} p={mcnemar(fok, ok):.3g}", flush=True)
    run_dir = config.ROOT / "train/runs" / f"{date.today()}-guesser-{mode}"
    run_dir.mkdir(parents=True, exist_ok=True)
    prov = {"config_hash": config.config_hash(mcfg, ecfg), "git_sha": config.git_sha(), "guesser": gc["model"],
            "guesser_digest": llm.digest, "guesser_parse_failures": gs.failed, "player": ecfg["player"]["model"],
            "player_digest": pl_sim.llm.digest, "player_parse_failures": len(pl_sim.failed), "tuned_from": gc["run"]}
    (run_dir / "config.yaml").write_text(yaml.safe_dump({"model": mcfg, "eval": ecfg, "provenance": prov},
                                                        sort_keys=False))
    (run_dir / "metrics.json").write_text(json.dumps({"provenance": prov, "test": rows}, indent=1))
    (run_dir / "transcripts.jsonl").write_text("".join(json.dumps(g) + "\n" for g in games))
    print(f"-> {run_dir}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "bank")
