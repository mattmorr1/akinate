"""LLM guesser: the guesser obeys play()'s budget, bank mode constrains ids by schema, guesses match corpus labels."""

import json
from pathlib import Path

import httpx
import numpy as np
import numpy.typing as npt
import polars as pl

from aki.eval.guesser import Guesser, free_answer, norm, play_llm, uniform_subset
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
    ok, q, g, log = play_llm(move, lambda g: match.get(norm(g), []), yes, QS["text"].to_list(), True, 0, 0,
                             en.EngineConfig(), 0.0, U, [0, 1])
    assert ok and q == 2 and g == 2 and seen[1] == [1]
    assert log[-2:] == ["Guess: Ada Lovelace -> No, that's not it.", "Guess: Obama -> Yes"]
    out = play_llm(always_ask, lambda _g: [], yes, QS["text"].to_list(), True, 0, 0,
                   en.EngineConfig(t_max=1, max_guesses=1, extend=0), 0.0, U, [0])
    assert out[0] is False and out[1] == 1 and out[2] == 1  # an "ask" past the budget is spent as a guess


def test_bank_answers_use_the_games_keyed_table() -> None:
    seen: list[tuple[int, int | str]] = []

    def dense(u: npt.NDArray[np.float64], t: int, q: int | str, _rho: float) -> int:
        seen.append((t, q))
        assert u is U  # the same table the engine's play() reads, so answers pair cell for cell
        return 0
    script = iter([("ask", "q1", ""), ("guess", "", "Ada Lovelace")])

    def move(_k: int, _log: list[str], _al: list[int], _q: int, _g: int) -> tuple[str, str, str]:
        return next(script)
    play_llm(move, lambda _g: [1], dense, QS["text"].to_list(), True, 1, 0, en.EngineConfig(),
             0.0, U, [0, 1])
    assert seen == [(1, 1)]


def test_free_answers_are_keyed_by_text() -> None:
    draws: list[float] = []

    class P:
        def answer(self, u: npt.NDArray[np.float64], _t: int, _q: int | str, _rho: float) -> int:
            draws.append(float(u[0]))
            return 0
    ans = free_answer(P(), 0, 0)  # type: ignore[arg-type]
    for q in ("Is it alive?", "is it  ALIVE", "Is it red?"):
        ans(U, 1, q, 0.1)
    assert draws[0] == draws[1] != draws[2]


def test_excluded_questions_leave_the_bank() -> None:
    llm = Ollama.__new__(Ollama)
    gs = Guesser(llm, ENTS, QS, bank=True, never=np.array([False, True, False]))
    assert gs.app == [[0], [2], []] and "Scientist" not in gs.system[0]


def test_uniform_subset_is_distinct_and_keyed() -> None:
    test = np.arange(100, 200)
    a = uniform_subset(test, 30, 1)
    assert len(set(a.tolist())) == 30 and np.array_equal(a, uniform_subset(test, 30, 1))
    assert not np.array_equal(a, uniform_subset(test, 30, 2))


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
