"""Stacker: isotonic is monotone and pools violators, logistic learns the answer signal, folds keep groups apart,
theta applies the judge and hard Wikidata overrides last."""

from collections.abc import Callable

import numpy as np
import pytest

from aki.model import stack
from aki.model.stack import Cells

TC = {"na": 0.05, "wd_yes": 0.97, "wd_no": 0.03, "raw_map": [0.95, 0.75, 0.5, 0.25, 0.05]}


def synth(n: int = 400, seed: int = 0) -> Cells:
    """n cells over 40 entities x 10 questions; truth drives the first answer code with 10% flips."""
    r = np.random.default_rng(seed)
    e, j = np.arange(n) // 10, np.arange(n) % 10
    y = (r.random(n) < 0.4).astype(np.float64)
    code = np.where((y == 1) ^ (r.random(n) < 0.1), 0, 4).astype(np.int64)
    cat = np.column_stack([code, j, j % 3, j % 2, e % 3])
    return Cells(e, j, cat, r.normal(size=(n, 2)), y, np.ones(n), np.zeros(n, np.int64))


def test_isotonic_monotone_and_pools() -> None:
    f = stack.isotonic(np.array([0.1, 0.2, 0.3, 0.4]), np.array([0.0, 1.0, 0.0, 1.0]), np.ones(4))
    out = f(np.linspace(0, 1, 11))
    assert np.all(np.diff(out) >= 0) and out[0] == 0 and out[-1] == 1
    assert f(np.array([0.25]))[0] == pytest.approx(0.5)


def test_logistic_learns_answer_signal() -> None:
    c = synth()
    p = stack.oof(stack.logistic(1.0), c, c.e, 5, 0)
    assert stack.logloss(p, c.y, c.w) < 0.45 and p[c.cat[:, 0] == 0].mean() > 0.7 > 0.3 > p[c.cat[:, 0] == 4].mean()


def test_oof_keeps_groups_apart() -> None:
    c, seen = synth(), list[set[int]]()

    def fit(c2: Cells, tr: stack.I64) -> Callable[[Cells, stack.I64], stack.F64]:
        seen.append(set(c2.e[tr].tolist()))
        return lambda c3, idx: np.full(len(idx), 0.5)

    p = stack.oof(fit, c, c.e, 4, 0)
    assert not np.isnan(p).any() and len(seen) == 4
    assert all(len(set(range(40)) - s) == 10 for s in seen)


def test_theta_overrides_judge_then_wikidata() -> None:
    c = synth()
    jr, hard = np.full((40, 10), np.nan), np.full((40, 10), -1, np.int8)
    jr[0, 0], jr[1, 1], hard[1, 1] = 0.05, 0.95, 4
    th = stack.theta(c, (41, 10), stack.logistic(1.0), {"folds": 4, "seed": 0}, TC, np.vstack([jr, np.full((1, 10),
                     np.nan)]), np.vstack([hard, np.full((1, 10), -1, np.int8)]))
    assert th[0, 0] == pytest.approx(0.05) and th[1, 1] == pytest.approx(0.03) and th[40, 0] == pytest.approx(0.05)
    assert ((th[:40] >= 0.03) & (th[:40] <= 0.97)).all()
