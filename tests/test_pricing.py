import math
from datetime import date

import pytest

from bond_engine.bond import Bond, Compounding
from bond_engine.calendars import BusinessCalendar
from bond_engine.daycount import DayCount
from bond_engine.pricing import (
    ConvergenceError, ZeroCurve, accrued_per_100, clean_price, curve_dirty_price, dirty_price,
    solve_decreasing, yield_from_clean, z_spread,
)
from bond_engine.risk import analytics

CAL = BusinessCalendar()
GSEC = Bond.from_preset("GSEC", id="GS2033", issue=date(2023, 1, 15), maturity=date(2033, 1, 15), coupon=0.071)
CORP = Bond.from_preset("SEBI_CORP", id="NCD", issue=date(2024, 3, 28), maturity=date(2029, 3, 28), coupon=0.0925, freq=1)
ICMA = Bond("UST", date(2020, 2, 15), date(2030, 2, 15), 0.045, 2, DayCount.ACT_ACT_ICMA)
SETTLE = date(2026, 12, 7)


@pytest.mark.parametrize("bond, coupon_date", [(GSEC, date(2026, 7, 15)), (ICMA, date(2026, 8, 15))])
def test_par_bond_prices_at_100_on_a_coupon_date(bond, coupon_date):
    assert clean_price(bond, coupon_date, bond.coupon, CAL) == pytest.approx(100.0, abs=1e-10)


def test_zero_coupon_annual_compounding_closed_form():
    zero = Bond("ZCB", date(2025, 1, 1), date(2030, 1, 1), 0.0, 0, DayCount.ACT_365F,
                compounding=Compounding.ANNUAL)
    tau = (date(2030, 1, 1) - date(2026, 1, 1)).days / 365
    assert dirty_price(zero, date(2026, 1, 1), 0.07, CAL) == pytest.approx(100 / 1.07 ** tau, abs=1e-12)


def test_tbill_yield_matches_rbi_money_market_formula():
    tbill = Bond.from_preset("TBILL", id="91DTB", issue=date(2026, 10, 1), maturity=date(2026, 12, 31))
    y = yield_from_clean(tbill, date(2026, 10, 1), 98.5, CAL)
    assert y == pytest.approx((100 - 98.5) / 98.5 * 365 / 91, abs=1e-13)


@pytest.mark.parametrize("bond", [GSEC, CORP, ICMA])
@pytest.mark.parametrize("y", [-0.005, 0.0, 0.0712, 0.25])
def test_yield_price_round_trip(bond, y):
    clean = clean_price(bond, SETTLE, y, CAL)
    assert yield_from_clean(bond, SETTLE, clean, CAL) == pytest.approx(y, abs=1e-12)


def test_dirty_equals_clean_plus_accrued():
    y = 0.068
    assert dirty_price(GSEC, SETTLE, y, CAL) == pytest.approx(
        clean_price(GSEC, SETTLE, y, CAL) + accrued_per_100(GSEC, SETTLE, CAL), abs=1e-12)


@pytest.mark.parametrize("clean", [5.0, 300.0])
def test_yield_extremes_converge(clean):
    y = yield_from_clean(GSEC, SETTLE, clean, CAL)
    assert clean_price(GSEC, SETTLE, y, CAL) == pytest.approx(clean, rel=1e-10)


@pytest.mark.parametrize("clean", [0.0, -1.0, float("nan"), float("inf")])
def test_invalid_price_raises(clean):
    with pytest.raises(ValueError, match="price"):
        yield_from_clean(GSEC, SETTLE, clean, CAL)


def test_solver_raises_instead_of_guessing():
    with pytest.raises(ConvergenceError):
        solve_decreasing(lambda x: 1.0 - x, lambda x: -1e-30, 0.0, 10.0, 5.0, max_iter=3)


def test_risk_matches_finite_differences():
    y, h = 0.0705, 1e-5
    a = analytics(GSEC, SETTLE, y, CAL)
    up, down = dirty_price(GSEC, SETTLE, y + h, CAL), dirty_price(GSEC, SETTLE, y - h, CAL)
    assert a.dv01 == pytest.approx((down - up) / (2 * h) * 1e-4, rel=1e-7)
    assert a.convexity == pytest.approx((up - 2 * a.dirty + down) / (h * h) / a.dirty, rel=1e-4)
    assert a.modified == pytest.approx(a.macaulay / (1 + y / 2), rel=1e-12)
    assert a.elasticity == pytest.approx(-a.modified * y, rel=1e-12)
    assert a.ytm == y and a.dirty == pytest.approx(a.clean + a.accrued, abs=1e-12)


def test_zero_curve_interpolates_linearly_in_rate_times_time():
    curve = ZeroCurve((1.0, 2.0, 5.0), (0.06, 0.065, 0.07))
    assert curve.zero(2.0) == 0.065
    rt = 0.065 * 2 + (0.07 * 5 - 0.065 * 2) * (3.0 - 2.0) / 3.0
    assert curve.zero(3.0) == pytest.approx(rt / 3.0, abs=1e-15)
    assert curve.zero(0.25) == 0.06 and curve.zero(30.0) == 0.07  # flat extrapolation


@pytest.mark.parametrize("tenors, rates", [((), ()), ((1.0, 1.0), (0.06, 0.07)), ((1.0,), (0.06, 0.07)), ((0.0,), (0.06,))])
def test_zero_curve_validation(tenors, rates):
    with pytest.raises(ValueError):
        ZeroCurve(tenors, rates)


def test_flat_curve_equals_annual_yield_on_pay_dates():
    r = 0.07
    flat = ZeroCurve((1.0,), (r,))
    assert curve_dirty_price(CORP, SETTLE, flat, CAL) == pytest.approx(dirty_price(CORP, SETTLE, math.exp(r) - 1, CAL), abs=1e-12)


def test_z_spread_round_trip():
    curve = ZeroCurve((0.5, 1.0, 3.0, 10.0), (0.058, 0.061, 0.065, 0.069))
    clean = curve_dirty_price(CORP, SETTLE, curve, CAL, spread=0.015) - accrued_per_100(CORP, SETTLE, CAL)
    assert z_spread(CORP, SETTLE, clean, curve, CAL) == pytest.approx(0.015, abs=1e-12)


def test_solver_bisects_when_newton_crawls():
    # Steep convex f: from the left, Newton moves only ~1/1000 per step and would
    # need ~500 steps; the safeguard must switch to bisection instead.
    root = solve_decreasing(lambda x: math.exp(-1000 * x) - 1, lambda x: -1000 * math.exp(-1000 * x),
                            lo=-1.0, hi=1.0, x0=-0.5)
    assert root == pytest.approx(0.0, abs=1e-12)


LONG = Bond("LONG", date(2020, 1, 31), date(9999, 12, 31), 0.075, 1, DayCount.ACT_360)


@pytest.mark.parametrize("y", [0.0, 0.001, 0.01])
def test_very_long_bond_at_low_yield_round_trips(y):
    assert yield_from_clean(LONG, SETTLE, clean_price(LONG, SETTLE, y, CAL), CAL) == pytest.approx(y, abs=1e-10)


@pytest.mark.parametrize("s", [-0.12, -0.07])
def test_very_long_bond_z_spread_round_trips(s):
    curve = ZeroCurve((0.5, 10.0), (0.06, 0.07))
    clean = curve_dirty_price(LONG, SETTLE, curve, CAL, s) - accrued_per_100(LONG, SETTLE, CAL)
    assert z_spread(LONG, SETTLE, clean, curve, CAL) == pytest.approx(s, abs=1e-10)
