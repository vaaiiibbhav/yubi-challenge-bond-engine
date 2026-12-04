"""Business-day calendar: weekends plus a holiday list, and date-roll rules."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta
from enum import Enum

ONE_DAY = timedelta(days=1)


class Roll(str, Enum):
    UNADJUSTED = "UNADJUSTED"
    FOLLOWING = "FOLLOWING"
    MODIFIED_FOLLOWING = "MODIFIED_FOLLOWING"
    PRECEDING = "PRECEDING"


@dataclass(frozen=True)
class BusinessCalendar:
    holidays: frozenset[date] = frozenset()

    def is_business_day(self, d: date) -> bool:
        return d.weekday() < 5 and d not in self.holidays

    def _roll(self, d: date, step: timedelta) -> date:
        while not self.is_business_day(d):
            d += step
        return d

    def adjust(self, d: date, roll: Roll) -> date:
        if roll is Roll.UNADJUSTED:
            return d
        if roll is Roll.PRECEDING:
            return self._roll(d, -ONE_DAY)
        following = self._roll(d, ONE_DAY)
        if roll is Roll.MODIFIED_FOLLOWING and following.month != d.month:
            return self._roll(d, -ONE_DAY)
        return following
