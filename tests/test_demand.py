import math

import numpy as np
import pytest

from bond_engine.demand import clearing_price, fit_constant_elasticity, synthetic_bids


def test_noiseless_demand_recovers_elasticity_exactly():
    prices = np.linspace(95.0, 105.0, 11)
    qty = 500.0 * (prices / 100.0) ** -25.0
    fit = fit_constant_elasticity(prices, qty)
    assert fit.elasticity == pytest.approx(-25.0, abs=1e-9)
    assert fit.r2 == pytest.approx(1.0, abs=1e-12)


def test_confidence_interval_covers_true_elasticity_about_95_percent():
    covered = 0
    for seed in range(200):
        prices, qty = synthetic_bids(40, elasticity=-25.0, seed=seed)
        fit = fit_constant_elasticity(prices, qty)
        covered += fit.ci_low <= -25.0 <= fit.ci_high
    assert 0.90 <= covered / 200 <= 0.99


def test_clearing_price_round_trips_through_the_fitted_curve():
    prices, qty = synthetic_bids(60, elasticity=-18.0, seed=4)
    fit = fit_constant_elasticity(prices, qty)
    p = clearing_price(fit, 450.0)
    assert fit.quantity(p) == pytest.approx(450.0, rel=1e-12)


@pytest.mark.parametrize(
    "prices, qty",
    [
        ([100.0, 101.0], [1.0, 2.0]),               # too few points
        ([100.0, 101.0, 102.0], [1.0, 2.0]),        # length mismatch
        ([100.0, -1.0, 102.0], [1.0, 2.0, 3.0]),    # non-positive price
        ([100.0, 101.0, 102.0], [1.0, math.nan, 3.0]),
        ([100.0, 100.0, 100.0], [1.0, 2.0, 3.0]),   # no price variation
    ],
)
def test_invalid_inputs_raise(prices, qty):
    with pytest.raises(ValueError):
        fit_constant_elasticity(prices, qty)
