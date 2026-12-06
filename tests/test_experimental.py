import numpy as np
import pytest

from scidataguard.exceptions import UncertaintyError
from scidataguard.experimental import monte_carlo_normal


def test_seeded_monte_carlo_against_linear_solution():
    def model(draws):
        return draws[:, 0] + 2 * draws[:, 1]

    first = monte_carlo_normal(model, [3, 5], [2, 1], seed=21, draws=100_000)
    assert first == monte_carlo_normal(model, [3, 5], [2, 1], seed=21, draws=100_000)
    assert first.mean == pytest.approx(13, abs=0.04)
    assert first.sample_std == pytest.approx(np.sqrt(8), rel=0.015)
    assert first.quantiles[1] == pytest.approx(13, abs=0.05)
    assert first.retained == first.draws


def test_monte_carlo_invalid_policy():
    def model(draws):
        return np.where(draws[:, 0] > 0, draws[:, 0], np.nan)

    with pytest.raises(UncertaintyError):
        monte_carlo_normal(model, [0], [1], seed=7)
    conditioned = monte_carlo_normal(model, [0], [1], seed=7, invalid="drop")
    assert 0 < conditioned.retained < conditioned.draws
    assert conditioned.mean == pytest.approx(np.sqrt(2 / np.pi), abs=0.03)
    with pytest.raises(UncertaintyError, match="one real number"):
        monte_carlo_normal(lambda sample: sample, [0], [1], seed=7)
