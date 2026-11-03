"""Eval baselines: hard elimination keeps open-world cells; prior-only guesses the top prior with no questions."""

from dataclasses import replace

import numpy as np

from aki.eval.run import eliminate, play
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
