import math
from datetime import date

import pytest

from bond_engine.bond import Bond, Compounding, accrued, cash_flows, remaining, round_amount
from bond_engine.calendars import BusinessCalendar, Roll
from bond_engine.daycount import DayCount

CAL = BusinessCalendar()


def gsec(**overrides):
    fields = dict(id="GS2033", issue=date(2023, 1, 15), maturity=date(2033, 1, 15), coupon=0.071)
    return Bond.from_preset("GSEC", **{**fields, **overrides})


def test_sebi_2013_annexure_cash_flows_to_the_rupee():
    # SEBI CIR/IMD/DF/18/2013 Annexure A, amounts rounded to the nearest rupee (FIMMDA)
    bond = Bond.from_preset(
        "SEBI_CORP", id="XYZ", issue=date(2013, 11, 13), maturity=date(2018, 11, 13),
        coupon=0.0895, freq=1, face=1_000_000, accrue_to_paid=True,
    )
    flows = cash_flows(bond, CAL)
    assert [round_amount(f.coupon) for f in flows] == [89_500, 89_500, 89_745, 89_255, 89_500]
    assert [f.period.pay_date for f in flows][2] == date(2016, 11, 14)
    assert round_amount(flows[-1].principal) == 1_000_000
    assert sum(round_amount(f.amount) for f in flows) == 1_447_500


def test_sebi_2016_example_coupons_accrue_to_scheduled_dates():
    bond = Bond.from_preset(
        "SEBI_CORP", id="EX-A", issue=date(2016, 7, 1), maturity=date(2018, 6, 30),
        coupon=0.08, freq=2, rule="forward",
    )
    flows = cash_flows(bond, CAL)
    assert flows[0].coupon == pytest.approx(100 * 0.08 * 184 / 365, abs=1e-12)  # to 1 Jan, paid 2 Jan
    assert flows[1].coupon == pytest.approx(100 * 0.08 * 181 / 365, abs=1e-12)
    assert flows[-1].coupon == pytest.approx(100 * 0.08 * 179 / 365, abs=1e-12)  # maturity Sat -> Fri 29 Jun
    assert flows[-1].period.pay_date == date(2018, 6, 29)


def test_gsec_accrued_uses_30_360():
    # Last coupon 15 Jul 2026, settle 7 Dec 2026: 30/360 days = 142
    assert accrued(gsec(), date(2026, 12, 7), CAL) == pytest.approx(100 * 0.071 * 142 / 360, abs=1e-12)


def test_settle_on_coupon_date_excludes_it():
    flows = remaining(gsec(), date(2026, 7, 15), CAL)
    assert flows[0].period.sched_start == date(2026, 7, 15)
    assert accrued(gsec(), date(2026, 7, 15), CAL) == 0.0


def test_settle_on_rolled_pay_date_still_excludes_that_coupon():
    # 15 Nov 2026 coupon date is a Sunday (paid Mon 16 Nov), take a bond paying 15 May/15 Nov
    bond = gsec(id="GS-NOV", issue=date(2021, 11, 15), maturity=date(2031, 11, 15))
    flows = remaining(bond, date(2026, 11, 16), CAL)
    assert flows[0].period.sched_end == date(2027, 5, 15)
    assert accrued(bond, date(2026, 11, 16), CAL) == pytest.approx(100 * 0.071 * 1 / 360, abs=1e-12)


@pytest.mark.parametrize("settle", [date(2023, 1, 14), date(2033, 1, 15), date(2034, 1, 1)])
def test_settle_bounds(settle):
    with pytest.raises(ValueError, match="settle"):
        remaining(gsec(), settle, CAL)


def test_principal_sums_to_face():
    flows = cash_flows(gsec(face=500.0), CAL)
    assert math.fsum(f.principal for f in flows) == 500.0


@pytest.mark.parametrize(
    "overrides, match",
    [
        ({"coupon": -0.01}, "coupon"),
        ({"coupon": float("nan")}, "coupon"),
        ({"face": 0.0}, "face"),
        ({"freq": 0}, "coupon"),
        ({"id": " "}, "id"),
        ({"maturity": date(2022, 1, 1)}, "maturity"),
    ],
)
def test_validation(overrides, match):
    with pytest.raises(ValueError, match=match):
        gsec(**overrides)


def test_zero_coupon_cannot_use_periodic_compounding():
    with pytest.raises(ValueError, match="compounding"):
        Bond("Z", date(2026, 1, 1), date(2027, 1, 1), 0.0, 0, DayCount.ACT_365F)


def test_presets():
    assert gsec().day_count is DayCount.THIRTY_360 and gsec().freq == 2
    tbill = Bond.from_preset("TBILL", id="TB", issue=date(2026, 10, 1), maturity=date(2026, 12, 31))
    assert tbill.compounding is Compounding.SIMPLE and tbill.freq == 0 and tbill.coupon == 0.0
    corp = Bond.from_preset("SEBI_CORP", id="C", issue=date(2026, 1, 1), maturity=date(2031, 1, 1), coupon=0.09, freq=1)
    assert corp.maturity_roll is Roll.PRECEDING and corp.day_count is DayCount.ACT_ACT_SEBI
    with pytest.raises(ValueError, match="preset"):
        Bond.from_preset("JUNK", id="X", issue=date(2026, 1, 1), maturity=date(2027, 1, 1))


def test_icma_long_first_stub_is_rejected():
    bond = Bond(
        "LONG", date(2024, 1, 10), date(2027, 1, 1), 0.05, 2, DayCount.ACT_ACT_ICMA,
        first_coupon=date(2025, 1, 1),
    )
    with pytest.raises(ValueError, match="long stub"):
        cash_flows(bond, CAL)
