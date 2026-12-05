"""Eval baselines: hard elimination keeps open-world cells; prior-only guesses the top prior with no questions."""

from dataclasses import replace

import numpy as np
import numpy.typing as npt
import polars as pl
import pytest

from aki.eval import sim
from aki.eval.run import (
    Answer,
    Games,
    align,
    attempts,
    check_independence,
    draws,
    eliminate,
    families,
    family,
    oracle,
    play,
    references,
    run,
    summarize,
)
from aki.eval.stats import ci_ratio, cluster_diff, holm, mcnemar, tost
from aki.model import engine as en


def yes(*_a: object) -> int:
    return 0

THETA = np.array([[0.9, 0.5], [0.5, 0.5], [0.1, 0.5]])
C = en.emission([[0.03, 0.04, 0.08, 0.15, 0.70], [0.70, 0.15, 0.08, 0.04, 0.03]], 1e-3)


def test_eliminate() -> None:
    g = en.new_game(np.zeros(3), 2, en.EngineConfig())
    eliminate(g, THETA, C, 0, 0)  # "yes": entity 2 (theta 0.1) drops, entity 1 (unlabeled) survives
    assert np.allclose(np.exp(g.log_pi), [0.5, 0.5, 0], atol=1e-8) and g.turn == 1
    eliminate(g, THETA, C, 1, 2)  # "unknown" removes nobody
    assert np.allclose(np.exp(g.log_pi), [0.5, 0.5, 0], atol=1e-8)


def test_prior_only_asks_nothing() -> None:
    cfg, cat = replace(en.EngineConfig(), t_max=0, extend=0), np.array([0, 0, 1])
    lp = np.log([0.2, 0.5, 0.3])
    u, rng = draws(0, 0, 1, 2)
    tr = play(1, THETA, en.h_theta(THETA, C), C, lp, cfg, yes, 0.0, u, rng, cat, 1.0)
    assert tr.won and tr.turns == 0 and tr.guessed == [1] and tr.ranks == [0] and tr.wrong_sure == 0


def test_never_questions_are_not_asked() -> None:
    asked: list[int] = []

    def rec(_u: object, _t: int, j: int, _rho: float) -> int:
        asked.append(j)
        return 0
    th = np.array([[0.9, 0.6], [0.1, 0.4], [0.5, 0.5]])
    cfg = replace(en.EngineConfig(), tau_guess=0.999, t_max=3, max_guesses=1, extend=0)
    play(0, th, en.h_theta(th, C), C, np.zeros(3), cfg, rec, 0.0, *draws(0, 0, 0, 2), np.zeros(3, np.int64), 1.0,
         never=np.array([True, False]))
    assert asked and 0 not in asked


def test_align_maps_bundle_by_qid_and_key() -> None:
    th, lp, never = align(np.array([[0.9, 0.1], [0.8, 0.2]]), np.log([0.4, 0.6]), ["Q1", "Q2"], ["Q2", "Q9"],
                          ["c", "a"], ["a", "b", "c"], 0.05)
    assert th.tolist() == [[0.2, 0.05, 0.8], [0.05, 0.05, 0.05]] and never.tolist() == [False, True, False]
    assert lp[0] == np.log(0.6) and lp[1] == -np.inf


def test_attempts_count_repeats_in_order() -> None:
    assert attempts(np.array([5, 2, 5, 5, 2, 9])).tolist() == [0, 0, 1, 2, 1, 0]


def test_draws_are_keyed_by_game_not_policy() -> None:
    a, _ = draws(3, 1, 7, 4)
    assert np.array_equal(a, draws(3, 1, 7, 4)[0]) and not np.array_equal(a, draws(3, 2, 7, 4)[0])
    noisy = [sim.answer(u, 0.9, C, 0.3) for u in np.random.default_rng(0).random((2000, 3))]
    assert set(noisy) == set(range(5)) and np.mean(np.array(noisy) < 2) > 0.5
    assert {sim.category(u, 1, 3, 1.0, 0.0) for u in a} == {1}


def test_arms_share_answer_noise_per_question() -> None:
    seen: dict[str, dict[tuple[int, int], int]] = {"eig": {}, "half": {}}

    def rec(pol: str) -> Answer:
        def ans(u: npt.NDArray[np.float64], t: int, j: int, _rho: float) -> int:
            a = sim.answer(u[j], float(THETA[t, j]), C, 0.5)
            seen[pol][t, j] = a
            return a
        return ans
    cfg, tg = replace(en.EngineConfig(), t_max=2, extend=0, tau_guess=0.999), np.array([0, 2, 0])
    for pol in seen:
        run(tg, THETA, en.h_theta(THETA, C), C, np.zeros(3), cfg, rec(pol), 0.5, 0, np.zeros(3, np.int64), 1.0, pol)
    shared = seen["eig"].keys() & seen["half"].keys()
    assert shared and all(seen["eig"][k] == seen["half"][k] for k in shared)


def test_temper_and_families() -> None:
    assert np.allclose(en.temper(C, 1.0), C) and np.allclose(en.temper(C, 0.0), 0.2)
    t = en.temper(C, 0.5)
    assert np.allclose(t.sum(1), 1) and t[1, 0] < C[1, 0] and t[0, 0] > C[0, 0]
    qs = pl.DataFrame({"kind": ["numeric", "category", "numeric", "numeric"], "template_id": ["b", "c", "a", "b"]})
    f = families(qs)
    assert f[1] == -1 and f[0] == f[3] != f[2] >= 0


def test_tempered_siblings_update_less() -> None:
    th = np.array([[0.9, 0.9], [0.1, 0.1], [0.5, 0.5]])
    cfg, tg, fam = replace(en.EngineConfig(), t_max=2, extend=0, tau_guess=0.999), np.array([0]), np.array([0, 0])
    full, temp = (run(tg, th, en.h_theta(th, C), C, np.zeros(3), cfg, yes, 0.0, 0, np.zeros(3, np.int64), 1.0, "eig",
                      beta=b, fam=fam) for b in (1.0, 0.5))
    assert full.ok.shape == temp.ok.shape == (1,)
    g1, g2 = en.new_game(np.zeros(3), 2, cfg), en.new_game(np.zeros(3), 2, cfg)
    for g, c in ((g1, C), (g2, en.temper(C, 0.5))):
        en.observe(g, th, C, 0, 0)
        en.observe(g, th, c, 1, 0)
    assert np.exp(g2.log_pi)[0] < np.exp(g1.log_pi)[0]


def test_summarize_and_cluster_stats() -> None:
    tg = np.array([0, 0, 1, 2])
    ok = np.array([True, False, True, False])
    gm = Games(tg, attempts(tg), ok, np.array([5, 30, 12, 40]), np.array([1, 3, 2, 3]), np.array([0, 1, 0, 2]), [])
    s = summarize(gm, np.array([0, 1, 2]), 50, 0)
    assert s["success"] == 0.5 and s["first_guess"] == 0.25 and s["success@10"] == 0.25 and s["questions_all"] == 21.75
    assert s["macro_entity"] == 0.5 and s["all_fail"] == 1 / 3 and s["success_person"] == 0.5
    d = cluster_diff(tg, ok.astype(float), np.ones(4), 200, 0)
    assert d["diff"] == 0.5 and d["diff_ci"][0] >= 0 and d["p"] <= 1
    assert cluster_diff(tg, ok.astype(float), ok.astype(float), 200, 0)["p"] == 1.0
    assert np.allclose(holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])


def test_check_independence_rejects_annotator_leakage() -> None:
    check_independence("llm:llama3.1:8b", ["llm:qwen3:8b"], ["llm:qwen3:8b", "judge:claude"])
    with pytest.raises(ValueError, match="reliability annotator"):
        check_independence("llm:llama3.1:8b", ["llm:qwen3:8b"], ["llm:qwen3:8b", "player:llama3.1:8b"])
    with pytest.raises(ValueError, match="also labeled theta"):
        check_independence("player:qwen3:8b", ["llm:qwen3:8b"], [])


def test_independence_is_by_family() -> None:
    assert family("llm:qwen2.5:7b") == family("player:qwen3:8b") == "qwen"
    assert family("judge:claude-opus-5-5") == "claude"
    with pytest.raises(ValueError, match="family qwen"):
        check_independence("player:qwen2.5:7b", ["llm:qwen3:8b"], [])
    with pytest.raises(ValueError, match="also labeled"):  # a distill declared as its base family
        check_independence("player:deepseek-r1:8b", ["llm:qwen3:8b"], [], {"deepseek-r1:8b": "qwen"})
    assert check_independence("player:granite3.3:8b", ["llm:qwen3:8b", "llm:gemma2:9b"], []) is False
    assert check_independence("player:llama3.1:8b", ["llm:llama3.1:8b"], [], allow=True) is True


def test_oracle_flips_are_keyed_mirrors() -> None:
    filled = np.random.default_rng(0).integers(0, 5, (50, 40)).astype(np.int8)
    rm = [0.95, 0.75, 0.5, 0.25, 0.05]
    clean, noisy = oracle(filled, rm, 0.0, 0), oracle(filled, rm, 0.1, 0)
    assert np.array_equal(clean, np.asarray(rm)[filled]) and np.array_equal(noisy, oracle(filled, rm, 0.1, 0))
    moved = clean != noisy
    assert 0.05 < moved.mean() < 0.15 and np.allclose(noisy[moved], 1 - clean[moved])


def test_references_normalize() -> None:
    assert references(None) == [] and references("b/v4") == [{"path": "b/v4", "knobs": "served"}]
    assert references(["b/v4", {"path": "b/v4", "knobs": "full", "name": "x"}])[1] == {
        "knobs": "full", "path": "b/v4", "name": "x"}


def test_mcnemar_tost_and_ci_ratio() -> None:
    a, b = np.array([True] * 10 + [False] * 10), np.array([True] * 10 + [True] * 8 + [False] * 2)
    assert mcnemar(a, b) == 2 * 1 / 2**8 and mcnemar(a, a) == 1.0
    tg = np.arange(400) % 200
    x = np.random.default_rng(1).random(400) < 0.7
    d = cluster_diff(tg, x.astype(float), x.astype(float), 500, 0)
    assert tost(d, 0.02) and not tost({"diff_ci90": [-0.03, 0.01]}, 0.02)
    y = x.copy()
    y[:20] = ~y[:20]
    assert 0 < ci_ratio(cluster_diff(tg, x.astype(float), y.astype(float), 500, 0), x, y) < 1
