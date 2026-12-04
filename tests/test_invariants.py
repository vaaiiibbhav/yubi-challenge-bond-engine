"""Properties that must hold for every valid term sheet, settlement date and yield."""
import math

import pytest
from hypothesis import given

from bond_engine.bond import accrued, cash_flows, remaining, schedule
from bond_engine.pricing import accrued_per_100, clean_price, dirty_price, yield_from_clean
from bond_engine.risk import analytics
from strategies import CAL, bond_and_settle, bonds, yields


@given(case=bond_and_settle(), y=yields)
def test_yield_solver_reprices_exactly(case, y):
    bond, settle = case
    clean = clean_price(bond, settle, y, CAL)
    y_back = yield_from_clean(bond, settle, clean, CAL)
    assert clean_price(bond, settle, y_back, CAL) == pytest.approx(clean, rel=1e-12, abs=1e-11)


@given(case=bond_and_settle(), y=yields)
def test_price_strictly_decreasing_and_convex_in_yield(case, y):
    bond, settle = case
    lo, mid, hi = (dirty_price(bond, settle, y + d, CAL) for d in (-1e-3, 0.0, 1e-3))
    assert lo > mid > hi
    assert analytics(bond, settle, y, CAL).convexity > 0.0


@given(case=bond_and_settle(), y=yields)
def test_dirty_is_clean_plus_accrued(case, y):
    bond, settle = case
    assert dirty_price(bond, settle, y, CAL) == pytest.approx(
        clean_price(bond, settle, y, CAL) + accrued_per_100(bond, settle, CAL), abs=1e-11)


@given(case=bond_and_settle())
def test_accrued_is_between_zero_and_the_current_coupon(case):
    bond, settle = case
    a = accrued(bond, settle, CAL)
    current = remaining(bond, settle, CAL)[0]
    assert 0.0 <= a <= current.coupon
    if bond.coupon and settle > current.period.accrual_start:
        assert a < current.coupon


@given(case=bond_and_settle(), y=yields)
def test_positive_yield_never_prices_above_undiscounted_cash(case, y):
    bond, settle = case
    undiscounted = math.fsum(f.amount for f in remaining(bond, settle, CAL)) * 100 / bond.face
    if y > 0:
        assert dirty_price(bond, settle, y, CAL) < undiscounted


@given(bond=bonds())
def test_schedule_shape(bond):
    periods = schedule(bond, CAL)
    assert periods[0].sched_start == bond.issue and periods[-1].sched_end == bond.maturity
    assert all(a.sched_end == b.sched_start for a, b in zip(periods, periods[1:]))
    assert all(a.accrual_end == b.accrual_start for a, b in zip(periods, periods[1:]))
    assert all(p.accrual_end > p.accrual_start for p in periods)
    assert all(CAL.is_business_day(p.pay_date) or p.pay_date == p.sched_end for p in periods)


@given(bond=bonds())
def test_principal_sums_to_face_and_coupons_are_non_negative(bond):
    flows = cash_flows(bond, CAL)
    assert math.fsum(f.principal for f in flows) == bond.face
    assert all(f.coupon >= 0.0 for f in flows)
