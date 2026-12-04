from datetime import date

import pytest

from bond_engine.calendars import BusinessCalendar, Roll

WEEKENDS_ONLY = BusinessCalendar()


def test_weekends_are_not_business_days():
    assert not WEEKENDS_ONLY.is_business_day(date(2017, 1, 1))  # Sunday
    assert WEEKENDS_ONLY.is_business_day(date(2017, 1, 2))


def test_following_skips_weekend_and_holiday():
    cal = BusinessCalendar(frozenset({date(2026, 1, 26)}))  # Republic Day, a Monday
    assert cal.adjust(date(2026, 1, 24), Roll.FOLLOWING) == date(2026, 1, 27)


def test_preceding_rolls_back():
    assert WEEKENDS_ONLY.adjust(date(2018, 6, 30), Roll.PRECEDING) == date(2018, 6, 29)


def test_modified_following_stays_in_month():
    # 31 Jan 2026 is a Saturday; following would be 2 Feb, so roll back to 30 Jan
    assert WEEKENDS_ONLY.adjust(date(2026, 1, 31), Roll.MODIFIED_FOLLOWING) == date(2026, 1, 30)
    assert WEEKENDS_ONLY.adjust(date(2026, 1, 3), Roll.MODIFIED_FOLLOWING) == date(2026, 1, 5)


def test_unadjusted_returns_same_date():
    assert WEEKENDS_ONLY.adjust(date(2017, 1, 1), Roll.UNADJUSTED) == date(2017, 1, 1)


def test_from_csv_reads_iso_dates(tmp_path):
    path = tmp_path / "holidays.csv"
    path.write_text("date,name\n2026-01-26,Republic Day\n2026-08-15,Independence Day\n")
    cal = BusinessCalendar.from_csv(path)
    assert cal.holidays == frozenset({date(2026, 1, 26), date(2026, 8, 15)})


def test_from_csv_rejects_bad_date(tmp_path):
    path = tmp_path / "holidays.csv"
    path.write_text("date\n26/01/2026\n")
    with pytest.raises(ValueError, match="line 2"):
        BusinessCalendar.from_csv(path)
