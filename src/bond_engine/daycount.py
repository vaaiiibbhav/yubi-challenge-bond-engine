"""Day-count conventions: the year fraction between two dates.

Every function is pure and works on `datetime.date`. Conventions follow the
ISDA 2006 definitions, plus ACT/ACT-SEBI from SEBI circular
CIR/IMD/DF-1/122/2016 (366-day basis for any coupon year containing 29 Feb).
"""
from __future__ import annotations

import calendar
from datetime import date
from enum import Enum


class DayCount(str, Enum):
    ACT_ACT_ICMA = "ACT/ACT-ICMA"
    ACT_ACT_ISDA = "ACT/ACT-ISDA"
    ACT_ACT_SEBI = "ACT/ACT-SEBI"
    ACT_365F = "ACT/365F"
    ACT_360 = "ACT/360"
    THIRTY_360 = "30/360"  # ISDA 2006 4.16(f) "bond basis"
    THIRTY_E_360 = "30E/360"  # ISDA 2006 4.16(g) "Eurobond basis"


_MONTH_DAYS = (31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31)


def _last_day(year: int, month: int) -> int:
    return 29 if month == 2 and calendar.isleap(year) else _MONTH_DAYS[month - 1]


def add_months(d: date, n: int, eom: bool = False) -> date:
    """Shift `d` by `n` months, clamping to month end.

    With `eom`, a month-end date maps to the month end of the target month.
    """
    y, m0 = divmod(d.month - 1 + n, 12)
    year, month = d.year + y, m0 + 1
    last = _last_day(year, month)
    if eom and d.day == _last_day(d.year, d.month):
        return date(year, month, last)
    return date(year, month, min(d.day, last))


def _contains_feb_29(start: date, end: date) -> bool:
    """True if some 29 Feb lies in [start, end)."""
    for year in range(start.year, end.year + 1):
        if calendar.isleap(year) and start <= date(year, 2, 29) < end:
            return True
    return False


def sebi_basis(anchor: date, period_start: date) -> int:
    """Denominator (365 or 366) for a coupon period under the SEBI rule.

    The coupon year is the anniversary year of `anchor` (the issue date)
    that contains `period_start`. If 29 Feb falls inside that year, every
    period starting in it uses 366.
    """
    k = period_start.year - anchor.year
    year_start = add_months(anchor, 12 * k)
    if year_start > period_start:
        k -= 1
        year_start = add_months(anchor, 12 * k)
    year_end = add_months(anchor, 12 * (k + 1))
    return 366 if _contains_feb_29(year_start, year_end) else 365


def _days_30_360(start: date, end: date, european: bool) -> int:
    d1, d2 = start.day, end.day
    if d1 == 31:
        d1 = 30
    if d2 == 31 and (european or d1 == 30):
        d2 = 30
    return 360 * (end.year - start.year) + 30 * (end.month - start.month) + (d2 - d1)


def _act_act_isda(start: date, end: date) -> float:
    total = 0.0
    cursor = start
    while cursor < end:
        boundary = min(date(cursor.year + 1, 1, 1), end)
        total += (boundary - cursor).days / (366 if calendar.isleap(cursor.year) else 365)
        cursor = boundary
    return total


def year_fraction(
    dc: DayCount,
    start: date,
    end: date,
    *,
    ref_start: date | None = None,
    ref_end: date | None = None,
    freq: int = 0,
    basis: int | None = None,
) -> float:
    """Year fraction from `start` to `end` under `dc`.

    ACT/ACT-ICMA needs the coupon reference period and frequency.
    ACT/ACT-SEBI needs `basis` (365 or 366, see `sebi_basis`).
    """
    if end < start:
        raise ValueError(f"end {end} is before start {start}")
    days = (end - start).days
    if dc is DayCount.ACT_365F:
        return days / 365
    if dc is DayCount.ACT_360:
        return days / 360
    if dc is DayCount.THIRTY_360:
        return _days_30_360(start, end, european=False) / 360
    if dc is DayCount.THIRTY_E_360:
        return _days_30_360(start, end, european=True) / 360
    if dc is DayCount.ACT_ACT_ISDA:
        return _act_act_isda(start, end)
    if dc is DayCount.ACT_ACT_ICMA:
        if ref_start is None or ref_end is None or freq <= 0:
            raise ValueError("ACT/ACT-ICMA needs ref_start, ref_end and freq > 0")
        return days / (freq * (ref_end - ref_start).days)
    if dc is DayCount.ACT_ACT_SEBI:
        if basis not in (365, 366):
            raise ValueError("ACT/ACT-SEBI needs basis of 365 or 366")
        return days / basis
    raise ValueError(f"unsupported day count {dc!r}")
