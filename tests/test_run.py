"""Eval baselines: hard elimination keeps open-world cells; prior-only guesses the top prior with no questions."""

from dataclasses import replace

import numpy as np

from aki.eval.run import align, eliminate, play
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
    ok, q = play(1, THETA, en.h_theta(THETA, C), C, lp, cfg, yes, 0.0, np.random.default_rng(0), cat, 1.0)
    assert ok and q == 0


def test_never_questions_are_not_asked() -> None:
    asked: list[int] = []

    def rec(_rng: object, _t: int, j: int, _rho: float) -> int:
        asked.append(j)
        return 0
    th = np.array([[0.9, 0.6], [0.1, 0.4], [0.5, 0.5]])
    cfg = replace(en.EngineConfig(), tau_guess=0.999, t_max=3, max_guesses=1, extend=0)
    play(0, th, en.h_theta(th, C), C, np.zeros(3), cfg, rec, 0.0, np.random.default_rng(0), np.zeros(3, np.int64), 1.0,
         never=np.array([True, False]))
    assert asked and 0 not in asked


def test_align_maps_bundle_by_qid_and_key() -> None:
    th, lp, never = align(np.array([[0.9, 0.1], [0.8, 0.2]]), np.log([0.4, 0.6]), ["Q1", "Q2"], ["Q2", "Q9"],
                          ["c", "a"], ["a", "b", "c"], 0.05)
    assert th.tolist() == [[0.2, 0.05, 0.8], [0.05, 0.05, 0.05]] and never.tolist() == [False, True, False]
    assert lp[0] == np.log(0.6) and lp[1] == -np.inf
