from datetime import date

import pytest

from bond_engine.calendars import BusinessCalendar, Roll
from bond_engine.schedule import generate_schedule

CAL = BusinessCalendar()


def _ends(periods):
    return [p.sched_end for p in periods]


def test_sebi_2016_example_holiday_coupon_keeps_schedule_and_accrual():
    # CIR/IMD/DF-1/122/2016 example (a): 1 Jan 2017 is a Sunday
    periods = generate_schedule(
        date(2016, 7, 1), date(2018, 6, 30), 2, calendar=CAL,
        pay_roll=Roll.FOLLOWING, maturity_roll=Roll.PRECEDING, rule="forward",
    )
    assert _ends(periods) == [date(2017, 1, 1), date(2017, 7, 1), date(2018, 1, 1), date(2018, 6, 30)]
    first = periods[0]
    assert first.pay_date == date(2017, 1, 2)
    assert first.accrual_end == date(2017, 1, 1)  # interest only to the scheduled date
    assert periods[1].accrual_start == date(2017, 1, 1)
    # Maturity 30 Jun 2018 is a Saturday: redemption and interest on the previous working day
    last = periods[-1]
    assert last.pay_date == date(2018, 6, 29)
    assert last.accrual_end == date(2018, 6, 29)


def test_no_day_drift_from_month_end_anchor():
    periods = generate_schedule(
        date(2025, 8, 31), date(2026, 8, 31), 4, calendar=CAL,
        pay_roll=Roll.UNADJUSTED, maturity_roll=Roll.UNADJUSTED, eom=False,
    )
    assert _ends(periods) == [date(2025, 11, 30), date(2026, 2, 28), date(2026, 5, 31), date(2026, 8, 31)]


def test_feb_28_maturity_keeps_coupons_on_the_28th_by_default():
    # A bond paying on the 28th must not drift to 31 Aug just because 28 Feb is a month end
    periods = generate_schedule(
        date(2025, 8, 28), date(2027, 2, 28), 2, calendar=CAL,
        pay_roll=Roll.UNADJUSTED, maturity_roll=Roll.UNADJUSTED,
    )
    assert _ends(periods) == [date(2026, 2, 28), date(2026, 8, 28), date(2027, 2, 28)]


def test_backward_rule_gives_short_first_stub_with_notional_reference():
    periods = generate_schedule(
        date(2024, 3, 15), date(2027, 1, 1), 2, calendar=CAL,
        pay_roll=Roll.UNADJUSTED, maturity_roll=Roll.UNADJUSTED,
    )
    stub = periods[0]
    assert (stub.sched_start, stub.sched_end) == (date(2024, 3, 15), date(2024, 7, 1))
    assert (stub.ref_start, stub.ref_end) == (date(2024, 1, 1), date(2024, 7, 1))
    assert all((p.ref_start, p.ref_end) == (p.sched_start, p.sched_end) for p in periods[1:])


def test_first_coupon_date_drives_forward_schedule_with_short_last_stub():
    periods = generate_schedule(
        date(2024, 3, 15), date(2026, 12, 15), 2, calendar=CAL,
        pay_roll=Roll.UNADJUSTED, maturity_roll=Roll.UNADJUSTED, first_coupon=date(2024, 7, 1),
    )
    assert _ends(periods) == [
        date(2024, 7, 1), date(2025, 1, 1), date(2025, 7, 1),
        date(2026, 1, 1), date(2026, 7, 1), date(2026, 12, 15),
    ]
    assert (periods[0].ref_start, periods[0].ref_end) == (date(2024, 1, 1), date(2024, 7, 1))
    assert (periods[-1].ref_start, periods[-1].ref_end) == (date(2026, 7, 1), date(2027, 1, 1))


def test_single_irregular_period_takes_reference_ending_at_maturity_like_quantlib():
    # Whole life shorter than one coupon period: the reference period ends at maturity
    # whatever the generation rule (QuantLib FixedRateLeg convention).
    periods = generate_schedule(
        date(2000, 1, 1), date(2000, 1, 21), 1, calendar=CAL,
        pay_roll=Roll.UNADJUSTED, maturity_roll=Roll.UNADJUSTED, rule="forward",
    )
    assert (periods[0].ref_start, periods[0].ref_end) == (date(1999, 1, 21), date(2000, 1, 21))


def test_zero_coupon_is_one_period():
    periods = generate_schedule(
        date(2026, 1, 1), date(2026, 4, 2), 0, calendar=CAL,
        pay_roll=Roll.FOLLOWING, maturity_roll=Roll.FOLLOWING,
    )
    assert len(periods) == 1
    assert (periods[0].sched_start, periods[0].sched_end) == (date(2026, 1, 1), date(2026, 4, 2))


def test_accrue_to_paid_follows_adjusted_dates_like_sebi_2013_annexure():
    # CIR/IMD/DF/18/2013 Annexure A: 13 Nov 2016 is a Sunday, coupon runs 367 then 364 days
    periods = generate_schedule(
        date(2013, 11, 13), date(2018, 11, 13), 1, calendar=CAL,
        pay_roll=Roll.FOLLOWING, maturity_roll=Roll.PRECEDING, accrue_to_paid=True,
    )
    days = [(p.accrual_end - p.accrual_start).days for p in periods]
    assert days == [365, 365, 367, 364, 365]
    assert periods[2].pay_date == date(2016, 11, 14)
    assert periods[3].sched_start == date(2016, 11, 13)  # schedule itself is not disturbed


def test_final_stub_collapsing_over_a_weekend_is_rejected():
    # Last coupon Fri 4 Dec 2026, maturity Sun 6 Dec rolls back to Fri 4 Dec: nothing left to accrue
    with pytest.raises(ValueError, match="empty"):
        generate_schedule(
            date(2025, 12, 4), date(2026, 12, 6), 1, calendar=CAL,
            pay_roll=Roll.FOLLOWING, maturity_roll=Roll.PRECEDING, rule="forward",
        )


@pytest.mark.parametrize(
    "issue, maturity, freq, kwargs, match",
    [
        (date(2026, 1, 1), date(2026, 1, 1), 2, {}, "maturity"),
        (date(2026, 1, 1), date(2027, 1, 1), 5, {}, "freq"),
        (date(2026, 1, 1), date(2027, 1, 1), 2, {"first_coupon": date(2028, 1, 1)}, "first_coupon"),
        (date(2026, 1, 1), date(2027, 1, 1), 2, {"rule": "sideways"}, "rule"),
    ],
)
def test_invalid_inputs_raise(issue, maturity, freq, kwargs, match):
    with pytest.raises(ValueError, match=match):
        generate_schedule(
            issue, maturity, freq, calendar=CAL,
            pay_roll=Roll.UNADJUSTED, maturity_roll=Roll.UNADJUSTED, **kwargs,
        )
