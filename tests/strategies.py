"""Hypothesis strategies for random, valid term sheets and settlement dates."""
from datetime import date, timedelta

from hypothesis import assume
from hypothesis import strategies as st

from bond_engine.bond import Bond, Compounding, cash_flows
from bond_engine.calendars import BusinessCalendar, Roll
from bond_engine.daycount import DayCount

CAL = BusinessCalendar(frozenset({date(2026, 1, 26), date(2026, 8, 15), date(2026, 10, 2), date(2026, 12, 25)}))
QUANTLIB_DAY_COUNTS = [
    DayCount.ACT_ACT_ICMA, DayCount.ACT_ACT_ISDA, DayCount.ACT_365F,
    DayCount.ACT_360, DayCount.THIRTY_360, DayCount.THIRTY_E_360,
]
ALL_DAY_COUNTS = QUANTLIB_DAY_COUNTS + [DayCount.ACT_ACT_SEBI]


@st.composite
def bonds(draw, day_counts=ALL_DAY_COUNTS, quantlib_compatible=False):
    dc = draw(st.sampled_from(day_counts))
    issue = draw(st.dates(date(2000, 1, 1), date(2026, 12, 31)))
    maturity = issue + timedelta(days=draw(st.integers(20, 365 * 40)))
    zero = not quantlib_compatible and draw(st.booleans()) and draw(st.booleans())
    if zero:
        return Bond(f"Z{issue}", issue, maturity, 0.0, 0, DayCount.ACT_365F,
                    compounding=draw(st.sampled_from([Compounding.ANNUAL, Compounding.SIMPLE])))
    rolls = [Roll.UNADJUSTED] if quantlib_compatible else list(Roll)
    bond = Bond(
        id=f"B{issue}",
        issue=issue,
        maturity=maturity,
        coupon=draw(st.integers(0, 2000)) / 10_000,
        freq=draw(st.sampled_from([1, 2, 4, 12])),
        day_count=dc,
        face=draw(st.sampled_from([100.0, 1000.0, 1_000_000.0])),
        pay_roll=draw(st.sampled_from(rolls)),
        maturity_roll=draw(st.sampled_from(rolls)),
        rule=draw(st.sampled_from(["backward", "forward"])),
        compounding=Compounding.PERIODIC if quantlib_compatible else draw(
            st.sampled_from([Compounding.PERIODIC, Compounding.ANNUAL])),
        accrue_to_paid=False if quantlib_compatible else draw(st.booleans()),
    )
    # A 1-2 day final stub can collapse when maturity rolls back over a weekend;
    # the engine rejects such term sheets (tested in test_schedule), so skip them here.
    try:
        cash_flows(bond, CAL)
    except ValueError:
        assume(False)
    return bond


@st.composite
def bond_and_settle(draw, **kwargs):
    bond = draw(bonds(**kwargs))
    last = cash_flows(bond, CAL)[-1].period.accrual_end
    settle = bond.issue + timedelta(days=draw(st.integers(0, (last - bond.issue).days - 1)))
    return bond, settle


yields = st.integers(-200, 3000).map(lambda bp: bp / 10_000)  # -2% .. 30%
