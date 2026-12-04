"""Numerical parity with QuantLib, an independent implementation, on random term sheets."""
import pytest
from hypothesis import given, settings

from bond_engine.daycount import DayCount
from bond_engine.pricing import accrued_per_100, clean_price, yield_from_clean
from strategies import CAL, QUANTLIB_DAY_COUNTS, bond_and_settle, yields

ql = pytest.importorskip("QuantLib")

FREQ = {1: ql.Annual, 2: ql.Semiannual, 4: ql.Quarterly, 12: ql.Monthly}
DAY_COUNT = {
    DayCount.ACT_ACT_ICMA: ql.ActualActual(ql.ActualActual.ISMA),
    DayCount.ACT_ACT_ISDA: ql.ActualActual(ql.ActualActual.ISDA),
    DayCount.ACT_365F: ql.Actual365Fixed(),
    DayCount.ACT_360: ql.Actual360(),
    DayCount.THIRTY_360: ql.Thirty360(ql.Thirty360.BondBasis),
    DayCount.THIRTY_E_360: ql.Thirty360(ql.Thirty360.European),
}


def qdate(d):
    return ql.Date(d.day, d.month, d.year)


def quantlib_bond(bond):
    rule = ql.DateGeneration.Backward if bond.rule == "backward" else ql.DateGeneration.Forward
    schedule = ql.Schedule(qdate(bond.issue), qdate(bond.maturity), ql.Period(FREQ[bond.freq]),
                           ql.NullCalendar(), ql.Unadjusted, ql.Unadjusted, rule, False)
    dc = DAY_COUNT[bond.day_count]
    return ql.FixedRateBond(0, 100.0, schedule, [bond.coupon], dc, ql.Unadjusted, 100.0, qdate(bond.issue)), dc


@settings(max_examples=300)
@given(case=bond_and_settle(day_counts=QUANTLIB_DAY_COUNTS, quantlib_compatible=True), y=yields)
def test_matches_quantlib(case, y):
    bond, settle = case
    qbond, dc = quantlib_bond(bond)
    ql.Settings.instance().evaluationDate = qdate(settle)
    freq = FREQ[bond.freq]

    q_clean = ql.BondFunctions.cleanPrice(qbond, y, dc, ql.Compounded, freq, qdate(settle))
    q_accrued = ql.BondFunctions.accruedAmount(qbond, qdate(settle))

    assert accrued_per_100(bond, settle, CAL) == pytest.approx(q_accrued, abs=1e-10)
    ours = clean_price(bond, settle, y, CAL)
    assert ours == pytest.approx(q_clean, rel=1e-11, abs=1e-10)
    # The solved yield must reprice to QuantLib's price
    y_back = yield_from_clean(bond, settle, q_clean, CAL)
    assert clean_price(bond, settle, y_back, CAL) == pytest.approx(q_clean, rel=1e-11, abs=1e-10)
