"""Entity popularity prior (planning/02 §3)."""

import numpy as np
import numpy.typing as npt


def log_prior(sitelinks: npt.ArrayLike, gamma: float = 0.7, epsilon: float = 0.05) -> npt.NDArray[np.float64]:
    """log pi_0 = log((1 - eps) * softmax(gamma * log1p(sitelinks)) + eps / N); sums to 1 in prob space."""
    z = gamma * np.log1p(np.asarray(sitelinks, dtype=np.float64))
    p = np.exp(z - z.max())
    return np.log((1 - epsilon) * p / p.sum() + epsilon / p.size)
