"""Simulated player (E-01, planning/02 §5): answers from Wikidata + LLM-B, never from the model's LLM labels."""

from typing import Any

import numpy as np
import numpy.typing as npt
import polars as pl

from aki.model.theta import assemble

type F64 = npt.NDArray[np.float64]


def theta_sim(ents: pl.DataFrame, qs: pl.DataFrame, wd: pl.DataFrame, llm_b: pl.DataFrame, model_sources: list[str],
              theta_cfg: dict[str, Any]) -> F64:
    """Wikidata where it decides, else LLM-B through the raw (uncalibrated) map."""
    if llm_b["source"].is_in(model_sources).any():
        raise ValueError(f"simulator labels come from one of the model's own LLMs {model_sources}; use another family")
    return assemble(ents, qs, wd, [llm_b], theta_cfg["raw_map"], theta_cfg).astype(np.float64)


def answer(rng: np.random.Generator, p_true: float, C_sim: F64, rho: float) -> int:
    """z ~ Bernoulli(theta_sim), a ~ C_sim[z]; with prob. rho the answer is uniform noise."""
    if rng.random() < rho:
        return int(rng.integers(C_sim.shape[1]))
    k, row = int(C_sim.shape[1]), C_sim[int(rng.random() < p_true)]
    return int(rng.choice(k, p=row))


def category(rng: np.random.Generator, k: int, n_cat: int, p: float, rho: float) -> int:
    """The target's category with prob. p, else one of the others; with prob. rho uniform noise, as in answer()."""
    if rng.random() < rho:
        return int(rng.integers(n_cat))
    return k if rng.random() < p else int((k + 1 + rng.integers(n_cat - 1)) % n_cat)
