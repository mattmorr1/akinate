"""Game engine (S-01, planning/02 §3): Bayes update over entities, EIG question selection, guess policy.

theta and C are fixed, so per-cell answer entropies h_theta are computed once; a turn is two mat-vecs, O(N·M).
"""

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
    blocked: npt.NDArray[np.bool_]  # never asked: other-category or sibling questions; belief stays soft
    category: int = -1  # -1 until the category turn


def emission(rows: Any, floor: float) -> F64:
    """C[z, a], floored so no single answer can zero out an entity, then row-normalized."""
    c = np.maximum(np.asarray(rows, np.float64), floor)
    return c / c.sum(axis=1, keepdims=True)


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
                cfg.max_guesses, np.zeros(n_questions, np.bool_))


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
    pi = np.exp(g.log_pi)
    m = C[0] + np.outer(pi @ theta, C[1] - C[0])
    out = -(m * np.log(m)).sum(axis=1) - pi @ h
    out[g.asked | g.blocked] = -np.inf
    return out


def block(g: Game, mask: npt.NDArray[np.bool_]) -> None:
    g.blocked |= mask


def applies(applies_to: list[list[str]], categories: tuple[str, ...]) -> npt.NDArray[np.bool_]:
    """[n_cat, M]: question j applies to category k. Block ~applies[k] once k is named."""
    return np.array([[c in a for a in applies_to] for c in categories])


type Masks = tuple[npt.NDArray[np.bool_], npt.NDArray[np.bool_]] | None  # (applies [n_cat, M], siblings [M, M])


def masks(applies_to: list[list[str]], categories: tuple[str, ...], theta: F64, cat: npt.NDArray[np.int64],
          cfg: dict[str, Any] | None) -> Masks:
    """None when cfg (model.yaml masks) is absent or disabled, e.g. a v1 bundle."""
    if not cfg or not cfg["enabled"]:
        return None
    app = applies(applies_to, categories)
    return app, siblings(theta, cat, app, cfg["sibling_corr"])


def siblings(theta: F64, cat: npt.NDArray[np.int64], app: npt.NDArray[np.bool_], thr: float) -> npt.NDArray[np.bool_]:
    """[M, M]: |corr| > thr over the entities of a shared category. Near-duplicates ("American?" vs "US citizen?")
    look like fresh evidence to a model that assumes independent answers; block j's siblings once j is asked."""
    sib = np.zeros((theta.shape[1],) * 2, np.bool_)
    for k in range(len(app)):
        J = np.flatnonzero(app[k])
        X = theta[cat == k][:, J]
        with np.errstate(invalid="ignore", divide="ignore"):
            R = np.nan_to_num(np.corrcoef(X.T))
        sib[np.ix_(J, J)] |= np.abs(R) > thr
    np.fill_diagonal(sib, False)
    return sib


def maybe_guess(g: Game, best_eig: float, cfg: EngineConfig) -> int | None:
    """argmax pi once confident, out of turns, or nothing left worth asking; None while guesses remain unused."""
    if g.guesses_left > 0 and (g.log_pi.max() >= np.log(cfg.tau_guess) or g.turn >= g.t_max or best_eig < cfg.eig_min):
        return int(g.log_pi.argmax())
    return None


def reject(g: Game, i: int, cfg: EngineConfig) -> None:
    g.log_pi[i] = -np.inf
    g.log_pi = normalize(g.log_pi)
    g.guesses_left, g.t_max = g.guesses_left - 1, g.t_max + cfg.extend
