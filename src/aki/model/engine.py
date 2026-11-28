"""Game engine (S-01, planning/02 §3): Bayes update over entities, EIG question selection, guess policy. theta and C
are fixed, so per-cell answer entropies are computed once and a turn is two mat-vecs, O(N·M)."""

from dataclasses import dataclass
from typing import Any

import numpy as np
import numpy.typing as npt

type F64 = npt.NDArray[np.float64]


@dataclass(frozen=True, slots=True)
class EngineConfig:
    tau_guess: float = 0.85
    t_max: int = 20
    max_guesses: int = 3
    extend: int = 5
    eig_min: float = 1e-3
    p_cat: float = 0.95  # P(player names the entity's own category); the rest splits over the others

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "EngineConfig":
        return cls(**d)


@dataclass(slots=True)
class Game:
    log_pi: F64
    asked: npt.NDArray[np.bool_]
    turn: int
    t_max: int
    guesses_left: int
    category: int = -1  # -1 until the category turn


def emission(rows: Any, floor: float) -> F64:
    """C[z, a], floored so no single answer can zero out an entity, then row-normalized."""
    c = np.maximum(np.asarray(rows, np.float64), floor)
    return c / c.sum(axis=1, keepdims=True)


def temper(C: F64, beta: float) -> F64:
    """Flattened channel C^beta, rows renormalized: evidence from a question that mostly repeats an earlier one."""
    t = C**beta
    return t / t.sum(1, keepdims=True)


def normalize(log_pi: F64) -> F64:
    m = log_pi[np.isfinite(log_pi)].max()
    return log_pi - (m + np.log(np.exp(log_pi - m).sum()))


def h_theta(theta: F64, C: F64) -> F64:
    """H(theta·C[1] + (1-theta)·C[0]) per cell, accumulated per answer to avoid an [N, M, 5] temporary."""
    h = np.zeros_like(theta)
    for a in range(C.shape[1]):
        p = C[0, a] + theta * (C[1, a] - C[0, a])
        h -= p * np.log(p)
    return h


def new_game(log_prior: F64, n_questions: int, cfg: EngineConfig) -> Game:
    return Game(normalize(log_prior.astype(np.float64, copy=True)), np.zeros(n_questions, np.bool_), 0, cfg.t_max,
                cfg.max_guesses)


def observe(g: Game, theta: F64, C: F64, j: int, a: int) -> None:
    g.log_pi = normalize(g.log_pi + np.log(C[0, a] + theta[:, j] * (C[1, a] - C[0, a])))
    g.asked[j], g.turn = True, g.turn + 1


def observe_category(g: Game, cat: npt.NDArray[np.int64], k: int, n_cat: int, p_cat: float) -> None:
    """Soft evidence, not a filter, and not a turn: a borderline pick (Eiffel Tower, place or thing?) can recover."""
    lo = float(np.log((1 - p_cat) / (n_cat - 1)))
    g.log_pi = normalize(g.log_pi + lo + (cat == k) * (float(np.log(p_cat)) - lo))
    g.category = k


def eig(g: Game, theta: F64, h: F64, C: F64) -> F64:
    """EIG(q) = H(sum_e pi(e) P(.|e,q)) - sum_e pi(e) H(P(.|e,q)); asked questions get -inf."""
    out = info(np.exp(g.log_pi), theta, h, C)
    out[g.asked] = -np.inf
    return out


def info(pi: F64, theta: F64, h: F64, C: F64) -> F64:
    """Unmasked EIG per question (nats) under belief pi; also scores candidate questions on a subset of entities."""
    m = C[0] + np.outer(pi @ theta, C[1] - C[0])
    return -(m * np.log(m)).sum(axis=1) - pi @ h


def fit_emission(theta: F64, ans: npt.NDArray[np.int8], floor: float, iters: int = 100) -> F64:
    """MLE of C under P(a | theta) = theta·C[1, a] + (1 - theta)·C[0, a], by EM started from theta as the truth.
    Cells with ans < 0 are skipped. This is the theta -> answer channel, so it absorbs labeler error."""
    a, t = ans[ans >= 0].astype(np.intp), theta[ans >= 0]
    r, c = t, np.empty((2, 5))
    for _ in range(iters):
        c = emission(np.stack([np.bincount(a, weights=w, minlength=5) / w.sum() for w in (1 - r, r)]), floor)
        r = t * c[1, a] / (t * c[1, a] + (1 - t) * c[0, a])
    return c


def applies(applies_to: list[list[str]], categories: tuple[str, ...]) -> npt.NDArray[np.bool_]:
    """[n_cat, M]: question j applies to category k."""
    return np.array([[c in a for a in applies_to] for c in categories])


def excluded(keys: list[str], drop: list[str] | None) -> npt.NDArray[np.bool_]:
    """[M]: question j is never asked. A key not in the bank raises: a typo would silently keep the question."""
    if missing := sorted(set(drop or ()) - set(keys)):
        raise ValueError(f"exclude_questions not in the question bank: {missing}")
    return np.isin(np.asarray(keys), np.asarray(drop or [], dtype=str))


def maybe_guess(g: Game, best_eig: float, cfg: EngineConfig) -> int | None:
    """argmax pi once confident, out of turns, or nothing left worth asking; None while guesses remain unused."""
    if g.guesses_left > 0 and (g.log_pi.max() >= np.log(cfg.tau_guess) or g.turn >= g.t_max or best_eig < cfg.eig_min):
        return int(g.log_pi.argmax())
    return None


def reject(g: Game, i: int, cfg: EngineConfig) -> None:
    g.log_pi[i] = -np.inf
    g.log_pi = normalize(g.log_pi)
    g.guesses_left, g.t_max = g.guesses_left - 1, g.t_max + cfg.extend
