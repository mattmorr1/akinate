"""Labeling runner (L-01, planning/02 §1): `python -m aki.labeling.runner <profile>` -> labels_<profile>.parquet.

One call per (entity, chunk of <= batch applicable questions). Missing answers get one retry with only those keys.
"""

import sys
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import polars as pl

from aki import config
from aki.data import schema
from aki.labeling.ollama import Ollama, OllamaConfig

PROMPT = (config.ROOT / "src/aki/labeling/prompt.txt").read_text()
type Row = dict[str, Any]


def user_prompt(e: Row, qs: list[Row]) -> str:
    lines = "\n".join(f"q{q['question_id']}: {q['text']}" for q in qs)
    return f"{e['category']}: {e['label']} — {e['description']}\nQuestions:\n{lines}\n" \
           'Return JSON: {"answers": {"q<id>": "<answer>", ...}}'


def tasks(ents: pl.DataFrame, qs: pl.DataFrame, batch: int) -> Iterator[tuple[Row, list[Row]]]:
    for e in ents.iter_rows(named=True):
        app = [q for q in qs.iter_rows(named=True) if e["category"] in q["applies_to"]]
        yield from ((e, app[i : i + batch]) for i in range(0, len(app), batch))


def label(llm: Ollama, e: Row, qs: list[Row], system: str | None = None) -> list[tuple[int, str, int]]:
    """system defaults to the labeler prompt; the dense player run passes its article prompt instead."""
    system, by_key = system or PROMPT.format(category=e["category"]), {f"q{q['question_id']}": q for q in qs}
    got = llm.answer(system, user_prompt(e, qs), list(by_key))
    if missing := [k for k in by_key if k not in got]:
        got |= llm.answer(system, user_prompt(e, [by_key[k] for k in missing]), missing)
    return [(e["entity_id"], by_key[k]["question_key"], a) for k, a in got.items()]


def main(profile: str) -> None:
    cfg = config.load("labeling.yaml")
    prof, corpus = cfg["profiles"][profile], config.ROOT / cfg["corpus_dir"]
    llm = Ollama(OllamaConfig(host=cfg["host"], model=prof["model"], cache_dir=config.ROOT / cfg["cache_dir"],
                              options=cfg["options"], timeout_s=cfg["timeout_s"]))
    ents, qs = pl.read_parquet(corpus / "entities.parquet"), pl.read_parquet(corpus / "questions.parquet")
    work = list(tasks(ents, qs, cfg["batch"]))
    with ThreadPoolExecutor(cfg["workers"]) as ex:
        rows = [r for rs in ex.map(label, [llm] * len(work), *zip(*work, strict=True)) for r in rs]
    asked = sum(len(q) for _, q in work)
    df = pl.DataFrame(rows, schema=["entity_id", "question_key", "answer"], orient="row").with_columns(
        pl.lit(f"llm:{prof['model']}").alias("source"))
    prov = {"config_hash": config.config_hash(cfg), "git_sha": config.git_sha(), "model_digest": llm.digest,
            "entities_sha256": schema.corpus_sha(ents)}
    schema.write(df, corpus / f"labels_{profile}.parquet", schema.LABELS, **prov)
    fail = 1 - len(rows) / asked
    print(f"{profile} ({prof['model']}): {len(work)} calls, {len(rows)}/{asked} cells, parse failures {fail:.2%}")
    if fail > cfg["max_fail_frac"]:
        print(f"WARNING: parse-failure rate {fail:.2%} > {cfg['max_fail_frac']:.0%}", file=sys.stderr)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "llm")
