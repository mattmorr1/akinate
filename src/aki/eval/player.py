# AI was used to assist with code generation in this package.
"""Article-reading LLM player. `make player` answers every applicable cell once into labels_player.parquet so
evals are pure NumPy; never overridden by Wikidata, since theta's template labels already come from it."""

import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import polars as pl

from aki import config
from aki.data import schema, wikipedia
from aki.labeling import runner
from aki.labeling.ollama import Ollama, OllamaConfig

PROMPT = (Path(__file__).parent / "player_prompt.txt").read_text()
UNKNOWN = 2


class Player:
    def __init__(self, llm: Ollama, ents: pl.DataFrame, qs: pl.DataFrame, arts: dict[str, str], chars: int) -> None:
        self.llm, self.text, self.lock = llm, qs["text"].to_list(), threading.Lock()
        self.system: list[str] = [PROMPT.format(category=e["category"], label=e["label"], description=e["description"],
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

    def answer(self, u: npt.NDArray[np.float64], t: int, q: int | str, rho: float) -> int:
        """Bank question id or free text; same rho slip as sim.answer, the player's own hedging replaces C_sim."""
        return int(u[1] * 5) if u[0] < rho else self.ask(t, q if isinstance(q, str) else self.text[q])


def load(ents: pl.DataFrame, qs: pl.DataFrame, pcfg: dict[str, Any], **options: Any) -> Player:
    """options override labeling.yaml's Ollama options (the dense run needs a larger num_ctx for 40 questions)."""
    lab = config.load("labeling.yaml")
    llm = Ollama(OllamaConfig.from_cfg(lab, pcfg["model"], options=lab["options"] | options,
                                       max_retries=pcfg["max_retries"]))
    arts = wikipedia.articles(wikipedia.client(), ents["qid"].to_list(), ents["label"].to_list())
    return Player(llm, ents, qs, arts, pcfg["article_chars"])


def main(name: str = "") -> None:
    """Dense player labels -> labels_player.parquet; a profile name merges eval.players[name] over eval.player and
    writes labels_player_<name>.parquet (an independent simulator family for the A1 leak check)."""
    ecfg = config.load("eval.yaml")
    pcfg: dict[str, Any] = {**ecfg["player"], **(ecfg["players"][name] if name else {})}
    mcfg = config.load("model.yaml")
    corpus = config.ROOT / mcfg["corpus_dir"]
    ents, qs = pl.read_parquet(corpus / "entities.parquet"), pl.read_parquet(corpus / "questions.parquet")
    p, work = load(ents, qs, pcfg, num_ctx=pcfg["dense_ctx"]), list(runner.tasks(ents, qs, pcfg["batch"]))
    rows: list[tuple[int, str, int]] = []

    def call(w: tuple[runner.Row, list[runner.Row]]) -> list[tuple[int, str, int]]:
        return runner.label(p.llm, w[0], w[1], p.system[int(w[0]["entity_id"])])
    with ThreadPoolExecutor(pcfg["workers"]) as ex:
        for i, rs in enumerate(ex.map(call, work)):
            rows += rs
            if i % 250 == 0:
                print(f"{i}/{len(work)} calls", flush=True)
    asked = sum(len(q) for _, q in work)
    df = pl.DataFrame(rows, schema=["entity_id", "question_key", "answer"], orient="row").with_columns(
        pl.lit(f"player:{pcfg['model']}").alias("source"))
    prov = {"config_hash": config.config_hash(pcfg), "git_sha": config.git_sha(), "model_digest": p.llm.digest,
            "entities_sha256": schema.corpus_sha(ents)}
    schema.write(df, corpus / f"labels_player{'_' + name if name else ''}.parquet", schema.LABELS, **prov)
    dist = np.bincount(df["answer"].to_numpy(), minlength=5) / max(len(rows), 1)
    print(f"player ({pcfg['model']}): {len(work)} calls, {len(rows)}/{asked} cells; answers {dist.round(3).tolist()}")


if __name__ == "__main__":
    main(*sys.argv[1:2])
