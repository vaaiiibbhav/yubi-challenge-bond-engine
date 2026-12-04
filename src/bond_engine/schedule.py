"""Coupon schedule generation.

Scheduled dates are always computed from one anchor date plus k * period
(never by stepping from the previous date), so month-end dates cannot drift.

Each period keeps three kinds of dates apart:
  * scheduled dates - the term-sheet dates, never moved by holidays;
  * accrual dates   - the dates interest is counted between;
  * pay date        - when cash actually moves (business-day adjusted).

Default accrual follows SEBI CIR/IMD/DF-1/122/2016: interest runs to the
scheduled date even when payment rolls to the next working day. A maturity
paid early (PRECEDING) only accrues to the payment date. `accrue_to_paid`
reproduces the older CIR/IMD/DF/18/2013 practice of accruing to paid dates.
"""
from __future__ import annotations

from datetime import date
from typing import NamedTuple

from .calendars import BusinessCalendar, Roll
from .daycount import add_months

VALID_FREQS = (0, 1, 2, 3, 4, 6, 12)
RULES = ("backward", "forward")


class Period(NamedTuple):  # immutable record; a tuple builds ~5x faster than a frozen dataclass
    sched_start: date
    sched_end: date
    accrual_start: date
    accrual_end: date
    pay_date: date
    ref_start: date  # ACT/ACT-ICMA reference (notional) period
    ref_end: date


def _scheduled_dates(issue, maturity, months, rule, first_coupon, eom) -> list[date]:
    if first_coupon is not None:
        dates, k = [issue], 0
        while (d := add_months(first_coupon, k * months, eom)) < maturity:
            dates.append(d)
            k += 1
        return dates + [maturity]
    if rule == "forward":
        dates, k = [], 0
        while (d := add_months(issue, k * months, eom)) < maturity:
            dates.append(d)
            k += 1
        return dates + [maturity]
    dates, k = [], 0
    while (d := add_months(maturity, -k * months, eom)) > issue:
        dates.append(d)
        k += 1
    return [issue] + dates[::-1]


def _reference(start, end, months, eom, is_first, is_last, rule, first_coupon) -> tuple[date, date]:
    """Regular periods are their own reference; stubs get a notional full period.

    A lone irregular period (whole life under one coupon period) takes the
    reference ending at maturity whatever the rule, as QuantLib does.
    """
    full_from_end = add_months(end, -months, eom)
    full_from_start = add_months(start, months, eom)
    lone = is_first and is_last
    if is_first and full_from_end != start and (lone or rule == "backward" or first_coupon is not None):
        return full_from_end, end
    if is_last and full_from_start != end and (rule == "forward" or first_coupon is not None):
        return start, full_from_start
    return start, end


def generate_schedule(
    issue: date,
    maturity: date,
    freq: int,
    *,
    calendar: BusinessCalendar,
    pay_roll: Roll,
    maturity_roll: Roll,
    rule: str = "backward",
    first_coupon: date | None = None,
    eom: bool = False,
    accrue_to_paid: bool = False,
) -> tuple[Period, ...]:
    if maturity <= issue:
        raise ValueError(f"maturity {maturity} must be after issue {issue}")
    if freq not in VALID_FREQS:
        raise ValueError(f"freq must be one of {VALID_FREQS}, got {freq}")
    if rule not in RULES:
        raise ValueError(f"rule must be one of {RULES}, got {rule!r}")
    if first_coupon is not None and not issue < first_coupon <= maturity:
        raise ValueError(f"first_coupon {first_coupon} must be in (issue, maturity]")

    if freq == 0:
        dates, months = [issue, maturity], 0
    else:
        months = 12 // freq
        dates = _scheduled_dates(issue, maturity, months, rule, first_coupon, eom)

    n = len(dates) - 1
    periods = []
    prev_accrual_end = issue
    for i in range(n):
        start, end = dates[i], dates[i + 1]
        last = i == n - 1
        pay = calendar.adjust(end, maturity_roll if last else pay_roll)
        if accrue_to_paid:
            accrual_start, accrual_end = prev_accrual_end, pay
        else:
            accrual_start, accrual_end = start, min(end, pay) if last else end
        if accrual_end <= accrual_start:
            raise ValueError(f"empty accrual period {accrual_start}..{accrual_end}")
        if months and (i == 0 or last):  # only the first and last periods can be stubs
            ref = _reference(start, end, months, eom, i == 0, last, rule, first_coupon)
        else:
            ref = (start, end)
        periods.append(Period(start, end, accrual_start, accrual_end, pay, *ref))
        prev_accrual_end = accrual_end
    return tuple(periods)
