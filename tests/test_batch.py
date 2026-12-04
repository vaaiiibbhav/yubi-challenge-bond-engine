import math
import random
from datetime import date

import numpy as np
import pytest

from bond_engine import batch
from bond_engine.bond import Compounding
from bond_engine.calendars import BusinessCalendar
from bond_engine.gen import random_universe
from bond_engine.pricing import clean_price, dirty_price
from bond_engine.risk import analytics

CAL = BusinessCalendar(frozenset({date(2026, 12, 25), date(2027, 1, 26)}))
SETTLE = date(2026, 12, 7)
BONDS = random_universe(2000, seed=7, settle=SETTLE, cal=CAL)
RNG = random.Random(11)
YIELDS = np.array([RNG.uniform(-0.01, 0.20) for _ in BONDS])
BOOK, ERRORS = batch.compile_book(BONDS, SETTLE, CAL)


def test_generated_universe_is_valid_and_mixed():
    assert ERRORS == [] and len(BOOK.ids) == 2000
    assert {b.compounding for b in BONDS} == set(Compounding)
    assert len({b.day_count for b in BONDS}) == 7


def test_batch_price_matches_scalar_reference():
    dirty = batch.price(BOOK, YIELDS)
    expected = np.array([dirty_price(b, SETTLE, y, CAL) for b, y in zip(BONDS, YIELDS)])
    np.testing.assert_allclose(dirty, expected, rtol=1e-12, atol=0)


def test_batch_yield_solver_recovers_yields():
    clean = np.array([clean_price(b, SETTLE, y, CAL) for b, y in zip(BONDS, YIELDS)])
    y, ok = batch.solve_yield(BOOK, clean)
    assert ok.all()
    np.testing.assert_allclose(batch.price(BOOK, y) - BOOK.accrued, clean, rtol=1e-12, atol=1e-11)


def test_batch_analytics_match_scalar():
    got = batch.analytics(BOOK, YIELDS)
    for i in range(0, len(BONDS), 97):
        ref = analytics(BONDS[i], SETTLE, YIELDS[i], CAL)
        for field in ("dirty", "clean", "accrued", "macaulay", "modified", "convexity", "dv01", "elasticity"):
            assert got[field][i] == pytest.approx(getattr(ref, field), rel=1e-10, abs=1e-12), field


def test_bad_prices_are_flagged_not_raised():
    clean = np.full(len(BONDS), 99.0)
    clean[[3, 10, 20]] = [0.0, math.nan, -5.0]
    y, ok = batch.solve_yield(BOOK, clean)
    assert not ok[[3, 10, 20]].any() and np.isnan(y[[3, 10, 20]]).all()
    assert ok.sum() == len(BONDS) - 3


def test_compile_isolates_bonds_that_cannot_settle():
    matured = random_universe(1, seed=1, settle=date(2010, 1, 1), cal=CAL)
    book, errors = batch.compile_book(BONDS[:5] + matured, date(2070, 1, 1), CAL)
    assert len(book.ids) == 0 and len(errors) == 6
    assert all("settle" in reason for _, _, reason in errors)


def test_empty_book():
    book, errors = batch.compile_book([], SETTLE, CAL)
    assert batch.price(book, np.array([])).shape == (0,) and errors == []


def test_batch_solver_bisects_when_newton_crawls():
    from bond_engine.bond import Bond
    from bond_engine.daycount import DayCount
    long_bond = Bond("LONG", date(2020, 1, 31), date(9999, 12, 31), 0.075, 1, DayCount.ACT_360)
    book, _ = batch.compile_book([long_bond] * 3, SETTLE, CAL)
    y = np.array([0.0, 0.001, 0.01])
    solved, ok = batch.solve_yield(book, batch.price(book, y) - book.accrued)
    assert ok.all() and np.allclose(solved, y, rtol=0, atol=1e-10)
