"""S-01 acceptance (planning/02 §3): belief invariants, EIG vs brute force, noise-free toy game."""

import numpy as np
import pytest

from aki.model import engine as en

RNG = np.random.default_rng(0)
C = en.emission([[0.03, 0.04, 0.08, 0.15, 0.70], [0.70, 0.15, 0.08, 0.04, 0.03]], 1e-3)
CFG = en.EngineConfig()


def setup(n: int = 50, m: int = 30) -> tuple[en.Game, np.ndarray, np.ndarray]:
    theta = RNG.random((n, m))
    return en.new_game(RNG.normal(size=n), m, CFG), theta, en.h_theta(theta, C)


def test_update_invariants() -> None:
    g, theta, _ = setup()
    en.observe(g, theta, C, 3, 0)
    assert abs(np.exp(g.log_pi).sum() - 1) < 1e-9 and g.asked[3] and g.turn == 1
    flat = C.copy()
    flat[:, 2] = 0.1
    before = g.log_pi.copy()
    en.observe(g, theta, flat, 4, 2)
    assert np.allclose(g.log_pi, before)


def test_answer_order_does_not_matter() -> None:
    g1, theta, _ = setup()
    g2 = en.new_game(g1.log_pi, theta.shape[1], CFG)
    for j, a in [(1, 0), (5, 4), (7, 1)]:
        en.observe(g1, theta, C, j, a)
    for j, a in [(7, 1), (1, 0), (5, 4)]:
        en.observe(g2, theta, C, j, a)
    assert np.allclose(g1.log_pi, g2.log_pi)


def test_eig_matches_brute_force() -> None:
    g, theta, h = setup()
    pi = np.exp(g.log_pi)
    p = theta[..., None] * C[1] + (1 - theta[..., None]) * C[0]
    marg = np.einsum("e,eqa->qa", pi, p)
    brute = -(marg * np.log(marg)).sum(1) + np.einsum("e,eqa->q", pi, p * np.log(p))
    fast = en.eig(g, theta, h, C)
    assert np.allclose(fast, brute, atol=1e-9) and (fast >= 0).all() and (fast <= np.log(5)).all()
    en.observe(g, theta, C, 0, 0)
    assert en.eig(g, theta, h, C)[0] == -np.inf


def test_reject_removes_entity_and_extends() -> None:
    g, _, _ = setup()
    i = int(g.log_pi.argmax())
    en.reject(g, i, CFG)
    assert g.log_pi[i] == -np.inf and g.guesses_left == CFG.max_guesses - 1 and g.t_max == CFG.t_max + CFG.extend


def test_noise_free_toy_game_is_near_log2n() -> None:
    n, m = 1024, 60
    theta = RNG.integers(0, 2, (n, m)).astype(np.float64)
    hard = en.emission([[0, 0, 0, 0, 1], [1, 0, 0, 0, 0]], 1e-9)
    h = en.h_theta(theta, hard)
    turns: list[int] = []
    for target in RNG.choice(n, 50, replace=False):
        g = en.new_game(np.zeros(n), m, en.EngineConfig(tau_guess=0.99, t_max=60))
        while (e := en.eig(g, theta, h, hard)).max() > 1e-3 and g.log_pi.max() < np.log(0.99):
            j = int(e.argmax())
            en.observe(g, theta, hard, j, 0 if theta[target, j] else 4)
        assert g.log_pi.argmax() == target
        turns.append(g.turn)
    assert np.mean(turns) <= np.log2(n) + 3


def test_category_is_soft_evidence_and_not_a_turn() -> None:
    g, _, _ = setup(n=6, m=4)
    cat = np.array([0, 0, 1, 1, 2, 2])
    before = np.exp(g.log_pi)
    en.observe_category(g, cat, 1, 3, 0.95)
    after = np.exp(g.log_pi)
    assert g.turn == 0 and g.category == 1 and abs(after.sum() - 1) < 1e-9
    assert after[cat == 1].sum() > before[cat == 1].sum() and (after[cat != 1] > 0).all()


def test_applies_is_category_by_question() -> None:
    app = en.applies([["person"], ["person", "place"], ["thing"]], ("person", "place", "thing"))
    assert app.tolist() == [[True, True, False], [False, True, False], [False, False, True]]


def test_fit_emission_recovers_the_channel() -> None:
    rng = np.random.default_rng(0)
    C = en.emission([[0.03, 0.04, 0.08, 0.15, 0.70], [0.70, 0.15, 0.08, 0.04, 0.03]], 1e-3)
    theta = np.where(rng.random((600, 80)) < 0.2, 0.95, 0.05)  # soft truth: 5% of cells go against their label
    z = rng.random(theta.shape) < theta
    ans = np.where(z, rng.choice(5, z.shape, p=C[1]), rng.choice(5, z.shape, p=C[0])).astype(np.int8)
    assert np.allclose(en.fit_emission(theta, ans, 1e-3), C, atol=0.02)
    ans[:, :10] = -1  # skipped cells do not move the fit
    assert np.allclose(en.fit_emission(theta, ans, 1e-3), C, atol=0.02)



def test_excluded_marks_keys_and_rejects_typos() -> None:
    assert en.excluded(["a", "b", "c"], ["c", "a"]).tolist() == [True, False, True]
    assert not en.excluded(["a"], None).any()
    with pytest.raises(ValueError):
        en.excluded(["a"], ["b"])
