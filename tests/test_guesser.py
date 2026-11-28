"""E-05: the LLM guesser obeys play()'s budget, bank mode constrains ids by schema, guesses match corpus labels."""

import json
from pathlib import Path

import httpx
import numpy as np
import polars as pl

from aki.eval.guesser import Guesser, norm, play_llm
from aki.labeling.ollama import Ollama, OllamaConfig
from aki.model import engine as en

ENTS = pl.DataFrame({"label": ["Barack Obama", "Ada Lovelace", "Lima"]})
QS = pl.DataFrame({"text": ["Alive?", "Scientist?", "Capital?"],
                   "applies_to": [["person"], ["person"], ["place"]]})
U = np.random.default_rng(0).random((4, 3))


def yes(*_a: object) -> int:
    return 0


def always_ask(*_a: object) -> tuple[str, str, str]:
    return "ask", "q0", ""


def test_play_llm_budget_and_extend() -> None:
    script = iter([("ask", "q0", ""), ("ask", "q1", ""), ("guess", "", "Ada Lovelace"), ("guess", "", "Obama")])
    seen: list[list[int]] = []

    def move(_k: int, _log: list[str], allowed: list[int], _q: int, _g: int) -> tuple[str, str, str]:
        seen.append(allowed)
        return next(script)
    match = {"ada lovelace": [1], "obama": [0]}
    ok, q, log = play_llm(move, lambda g: match.get(norm(g), []), yes, QS["text"].to_list(), True, 0, 0,
                          en.EngineConfig(), 0.0, U, np.random.default_rng(0), [0, 1])
    assert ok and q == 2 and seen[1] == [1]
    assert log[-2:] == ["Guess: Ada Lovelace -> No, that's not it.", "Guess: Obama -> Yes"]
    out = play_llm(always_ask, lambda _g: [], yes, QS["text"].to_list(), True, 0, 0,
                   en.EngineConfig(t_max=1, max_guesses=1, extend=0), 0.0, U, np.random.default_rng(0), [0])
    assert out[0] is False and out[1] == 1  # an "ask" past the budget is spent as a guess


def test_move_schema_and_match(tmp_path: Path) -> None:
    bodies: list[dict[str, object]] = []

    def h(r: httpx.Request) -> httpx.Response:
        if r.url.path == "/api/tags":
            return httpx.Response(200, json={"models": [{"name": "m", "digest": "d"}]})
        bodies.append(json.loads(r.content))
        return httpx.Response(200, json={"message": {"content": '{"action": "guess", "question": "q0", '
                                                                '"guess": "barack  obama!"}'}})
    llm = Ollama(OllamaConfig("http://x", "m", tmp_path, {}), httpx.Client(base_url="http://x",
                                                                         transport=httpx.MockTransport(h)))
    gs = Guesser(llm, ENTS, QS, bank=True)
    act, _, g = gs.move(0, [], [1], 0, 3)
    fmt = bodies[0]["format"]
    assert isinstance(fmt, dict) and "q1: Scientist?" in str(bodies[0]["messages"]) and "Capital" not in str(
        bodies[0]["messages"])
    assert fmt["properties"]["question"]["enum"] == ["q1"] and fmt["properties"]["action"]["enum"] == ["guess"]  # pyright: ignore[reportIndexIssue, reportUnknownMemberType]
    assert act == "guess" and gs.match(g) == [0] and gs.match("Lim") == [] and gs.app == [[0, 1], [2], []]
