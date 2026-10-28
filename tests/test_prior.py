import numpy as np

from aki.model.prior import log_prior


def test_prior_normalized_floored_monotone() -> None:
    lp = log_prior([0, 10, 1000], gamma=0.7, epsilon=0.05)
    assert np.isclose(np.exp(lp).sum(), 1.0)
    assert np.all(np.diff(lp) > 0) and np.exp(lp).min() >= 0.05 / 3
    assert np.allclose(log_prior([5, 500], gamma=0.0), np.log(0.5))
