from datetime import date

import pytest

from bond_engine.daycount import DayCount, add_months, sebi_basis, year_fraction


def test_act_act_isda_splits_across_calendar_years():
    # ISDA 2006 example: 61 days in 2003 over 365, 121 days in 2004 over 366
    yf = year_fraction(DayCount.ACT_ACT_ISDA, date(2003, 11, 1), date(2004, 5, 1))
    assert yf == pytest.approx(61 / 365 + 121 / 366, abs=1e-15)


def test_act_act_icma_regular_period_is_exactly_one_over_freq():
    yf = year_fraction(
        DayCount.ACT_ACT_ICMA, date(2003, 11, 1), date(2004, 5, 1),
        ref_start=date(2003, 11, 1), ref_end=date(2004, 5, 1), freq=2,
    )
    assert yf == 0.5


def test_act_act_icma_short_stub_uses_notional_reference_period():
    # ISDA 2006 short first period example: 150 days in a 365-day annual reference period
    yf = year_fraction(
        DayCount.ACT_ACT_ICMA, date(1999, 2, 1), date(1999, 7, 1),
        ref_start=date(1998, 7, 1), ref_end=date(1999, 7, 1), freq=1,
    )
    assert yf == pytest.approx(150 / 365, abs=1e-15)


def test_act_act_icma_requires_reference_period():
    with pytest.raises(ValueError, match="ref"):
        year_fraction(DayCount.ACT_ACT_ICMA, date(2020, 1, 1), date(2020, 7, 1), freq=2)


@pytest.mark.parametrize(
    "start, end, days360",
    [
        (date(2007, 1, 31), date(2007, 2, 28), 28),  # D1=31 -> 30
        (date(2007, 1, 30), date(2007, 3, 31), 60),  # D2=31 and D1>=30 -> 30
        (date(2007, 1, 15), date(2007, 3, 31), 76),  # D2=31 stays when D1<30
    ],
)
def test_thirty_360_bond_basis(start, end, days360):
    assert year_fraction(DayCount.THIRTY_360, start, end) == pytest.approx(days360 / 360, abs=1e-15)


def test_thirty_e_360_always_caps_day_31():
    assert year_fraction(DayCount.THIRTY_E_360, date(2007, 1, 15), date(2007, 3, 31)) == pytest.approx(75 / 360, abs=1e-15)


def test_act_365_fixed_and_act_360():
    assert year_fraction(DayCount.ACT_365F, date(2024, 1, 1), date(2024, 12, 31)) == 1.0
    assert year_fraction(DayCount.ACT_360, date(2024, 1, 1), date(2024, 7, 1)) == pytest.approx(182 / 360, abs=1e-15)


def test_sebi_basis_uses_366_for_every_period_in_a_coupon_year_holding_feb_29():
    # SEBI CIR/IMD/DF-1/122/2016 example: issue 1 Jan 2016, semi-annual
    issue = date(2016, 1, 1)
    assert sebi_basis(issue, date(2016, 1, 1)) == 366
    assert sebi_basis(issue, date(2016, 7, 1)) == 366  # Jul-Jan period has no 29 Feb, still 366
    assert sebi_basis(issue, date(2017, 1, 1)) == 365


def test_sebi_basis_for_2013_annexure_coupon_years():
    # SEBI CIR/IMD/DF/18/2013 Annexure A: issue 13 Nov 2013, annual coupons
    issue = date(2013, 11, 13)
    assert sebi_basis(issue, date(2015, 11, 13)) == 366
    assert sebi_basis(issue, date(2016, 11, 13)) == 365


def test_sebi_basis_with_feb_29_anchor_does_not_crash():
    assert sebi_basis(date(2016, 2, 29), date(2017, 3, 1)) == 365
    assert sebi_basis(date(2016, 2, 29), date(2016, 3, 1)) == 366


def test_act_act_sebi_divides_actual_days_by_given_basis():
    yf = year_fraction(DayCount.ACT_ACT_SEBI, date(2015, 11, 13), date(2016, 11, 14), basis=366)
    assert yf == pytest.approx(367 / 366, abs=1e-15)
    with pytest.raises(ValueError, match="basis"):
        year_fraction(DayCount.ACT_ACT_SEBI, date(2015, 11, 13), date(2016, 11, 14))


def test_year_fraction_rejects_reversed_dates():
    with pytest.raises(ValueError):
        year_fraction(DayCount.ACT_365F, date(2024, 2, 1), date(2024, 1, 1))


@pytest.mark.parametrize(
    "d, n, eom, expected",
    [
        (date(2024, 1, 31), 1, False, date(2024, 2, 29)),
        (date(2023, 2, 28), 6, True, date(2023, 8, 31)),   # month-end stays month-end
        (date(2023, 2, 28), 6, False, date(2023, 8, 28)),
        (date(2024, 8, 31), -6, True, date(2024, 2, 29)),
        (date(2024, 3, 15), -12, False, date(2023, 3, 15)),
    ],
)
def test_add_months(d, n, eom, expected):
    assert add_months(d, n, eom) == expected
