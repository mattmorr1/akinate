"""LLM player sim (E-04): the player reads its target's Wikipedia article and answers one question per call.

Temperature 0 + the prompt cache make an answer a fixed function of (entity, question), so tuning grids rerun
offline. No Wikidata override: the model's template labels come from Wikidata, so the player must not.
"""

import threading
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from aki import config
from aki.data import wikipedia
from aki.labeling.ollama import Ollama, OllamaConfig

PROMPT = (Path(__file__).parent / "player_prompt.txt").read_text()
UNKNOWN = 2


class Player:
    def __init__(self, llm: Ollama, ents: pl.DataFrame, qs: pl.DataFrame, arts: dict[str, str], chars: int) -> None:
        self.llm, self.text, self.lock = llm, qs["text"].to_list(), threading.Lock()
        self.system = [PROMPT.format(category=e["category"], label=e["label"], description=e["description"],
                                     article=arts[e["qid"]][:chars] if e["qid"] in arts else "(no article)")
                       for e in ents.iter_rows(named=True)]
        self.failed: set[tuple[int, str]] = set()

    def ask(self, t: int, text: str) -> int:
        """Answer code for target t; an unparseable reply counts as "unknown" and is reported."""
        user = f'{text}\nReturn JSON: {{"answers": {{"answer": "<answer>"}}}}'
        got = self.llm.answer(self.system[t], user, ["answer"])
        if "answer" not in got:
            with self.lock:
                self.failed.add((t, text))
        return got.get("answer", UNKNOWN)

    def __call__(self, t: int, j: int) -> int:
        return self.ask(t, self.text[j])

    def answer(self, rng: np.random.Generator, t: int, q: int | str, rho: float) -> int:
        """Bank question id or free text; same rho slip as sim.answer, the player's own hedging replaces C_sim."""
        return int(rng.integers(5)) if rng.random() < rho else self.ask(t, q if isinstance(q, str) else self.text[q])


def load(ents: pl.DataFrame, qs: pl.DataFrame, pcfg: dict[str, Any]) -> Player:
    lab = config.load("labeling.yaml")
    llm = Ollama(OllamaConfig(host=lab["host"], model=pcfg["model"], cache_dir=config.ROOT / lab["cache_dir"],
                              options=lab["options"], timeout_s=lab["timeout_s"], max_retries=pcfg["max_retries"]))
    return Player(llm, ents, qs, wikipedia.articles(wikipedia.client(), ents["qid"].to_list()), pcfg["article_chars"])
