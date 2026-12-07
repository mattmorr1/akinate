"""Player: article lookup goes QID -> enwiki title -> extract; the player answers per cell, cached, rho slips."""

import json
from pathlib import Path

import httpx
import numpy as np
import polars as pl

from aki.data import wikipedia
from aki.data.wikidata import Wikidata, WikidataConfig
from aki.eval.player import UNKNOWN, Player
from aki.labeling.ollama import Ollama, OllamaConfig
from aki.model.theta import matrix

ENTS = pl.DataFrame({"entity_id": [0, 1], "qid": ["Q1", "Q2"], "label": ["Ada", "Bob"], "description": ["a", "b"],
                     "category": ["person", "person"]})
QS = pl.DataFrame({"text": ["Is your person alive?", "Is your person a scientist?"]})


def test_articles_skip_entities_without_enwiki(tmp_path: Path) -> None:
    def h(r: httpx.Request) -> httpx.Response:
        if r.url.host == "www.wikidata.org":
            return httpx.Response(200, json={"entities": {"Q1": {"sitelinks": {"enwiki": {"title": "Ada"}}},
                                                          "Q2": {"sitelinks": {}}}})
        assert r.url.params["titles"] == "Ada"
        return httpx.Response(200, json={"query": {"pages": [{"extract": "Ada was a mathematician."}]}})
    wd = Wikidata(WikidataConfig(user_agent="t", cache_dir=tmp_path), httpx.Client(transport=httpx.MockTransport(h)))
    assert wikipedia.articles(wd, ["Q2", "Q1"]) == {"Q1": "Ada was a mathematician."}


def test_player_answers_per_cell_cached_with_rho(tmp_path: Path) -> None:
    seen: list[dict[str, list[dict[str, str]]]] = []

    def h(r: httpx.Request) -> httpx.Response:
        if r.url.path == "/api/tags":
            return httpx.Response(200, json={"models": [{"name": "m", "digest": "d"}]})
        body = json.loads(r.content)
        seen.append(body)
        ok = "alive" in body["messages"][1]["content"]
        return httpx.Response(200, json={"message": {"content": '{"answers": {"answer": "probably_not"}}' if ok
                                                     else "garbage"}})
    llm = Ollama(OllamaConfig("http://x", "m", tmp_path, {"temperature": 0}),
                 httpx.Client(base_url="http://x", transport=httpx.MockTransport(h)))
    p = Player(llm, ENTS, QS, {"Q1": "x" * 100}, chars=10)
    alive, sci = QS["text"].to_list()
    assert p.ask(0, alive) == 3 and p.ask(0, alive) == 3 and len(seen) == 1  # second ask is a cache hit
    assert "x" * 10 + "\n" in seen[0]["messages"][0]["content"] and "x" * 11 not in seen[0]["messages"][0]["content"]
    assert p.ask(1, sci) == UNKNOWN and p.failed == {(1, sci)} and "(no article)" in p.system[1]
    rng = np.random.default_rng(0)
    assert {p.answer(rng.random(3), 0, 0, 1.0) for _ in range(200)} == set(range(5))


def test_matrix_marks_uncovered_cells() -> None:
    qs = pl.DataFrame({"question_key": ["a", "b"], "question_id": [0, 1]})
    lab = pl.DataFrame({"entity_id": [0, 1], "question_key": ["b", "a"], "answer": [3, 0]})
    assert matrix(lab, qs, 2).tolist() == [[-1, 3], [0, -1]]
