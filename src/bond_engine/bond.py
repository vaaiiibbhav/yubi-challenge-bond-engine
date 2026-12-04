"""Bond term sheet, cash flows and accrued interest."""
from __future__ import annotations

import math
from dataclasses import dataclass, fields
from datetime import date
from decimal import ROUND_HALF_UP, Decimal
from enum import Enum
from functools import lru_cache
from typing import NamedTuple

from .calendars import BusinessCalendar, Roll
from .daycount import DayCount, sebi_basis, year_fraction
from .schedule import RULES, VALID_FREQS, Period, generate_schedule


class Compounding(str, Enum):
    PERIODIC = "periodic"  # compounded at the coupon frequency, bond day count (ICMA street)
    ANNUAL = "annual"      # (1 + y)^(-days/365) on cash-flow dates (XIRR style)
    SIMPLE = "simple"      # 1 / (1 + y * days/365), money market (T-bills)


@dataclass(frozen=True)
class Bond:
    id: str
    issue: date
    maturity: date
    coupon: float  # annual rate as a decimal, 0.0718 for 7.18%
    freq: int      # coupons per year, 0 for zero-coupon
    day_count: DayCount
    face: float = 100.0
    pay_roll: Roll = Roll.FOLLOWING
    maturity_roll: Roll = Roll.FOLLOWING
    rule: str = "backward"
    first_coupon: date | None = None
    eom: bool = False
    compounding: Compounding = Compounding.PERIODIC
    accrue_to_paid: bool = False

    def __post_init__(self):
        if not isinstance(self.id, str) or not self.id.strip():
            raise ValueError("id must be a non-empty string")
        if not (isinstance(self.issue, date) and isinstance(self.maturity, date)):
            raise ValueError("issue and maturity must be dates")
        if self.maturity <= self.issue:
            raise ValueError(f"maturity {self.maturity} must be after issue {self.issue}")
        if not (math.isfinite(self.coupon) and 0.0 <= self.coupon < 1.0):
            raise ValueError(f"coupon must be a decimal rate in [0, 1), got {self.coupon}")
        if not (math.isfinite(self.face) and self.face > 0.0):
            raise ValueError(f"face must be positive, got {self.face}")
        if self.freq not in VALID_FREQS:
            raise ValueError(f"freq must be one of {VALID_FREQS}, got {self.freq}")
        if self.freq == 0 and self.coupon != 0.0:
            raise ValueError("a coupon-paying bond needs freq > 0 (coupon set with freq 0)")
        if self.freq == 0 and self.compounding is Compounding.PERIODIC:
            raise ValueError("zero-coupon bonds need annual or simple compounding")
        if self.rule not in RULES:
            raise ValueError(f"rule must be one of {RULES}, got {self.rule!r}")
        for name, enum in (("day_count", DayCount), ("pay_roll", Roll), ("maturity_roll", Roll),
                           ("compounding", Compounding)):
            if not isinstance(getattr(self, name), enum):
                raise ValueError(f"{name} must be a {enum.__name__}")

    @classmethod
    def from_preset(cls, market: str, **overrides) -> Bond:
        """Build a bond from a market preset; explicit fields win over the preset."""
        if market not in PRESETS:
            raise ValueError(f"unknown preset {market!r}, expected one of {sorted(PRESETS)}")
        return cls(**{**PRESETS[market], **overrides})


PRESETS: dict[str, dict] = {
    # RBI: dated G-secs pay half-yearly, 30/360
    "GSEC": dict(freq=2, day_count=DayCount.THIRTY_360, pay_roll=Roll.FOLLOWING,
                 maturity_roll=Roll.FOLLOWING, compounding=Compounding.PERIODIC),
    # SEBI: ACT/ACT with the 366 rule, coupon next working day, maturity previous working day
    "SEBI_CORP": dict(day_count=DayCount.ACT_ACT_SEBI, pay_roll=Roll.FOLLOWING,
                      maturity_roll=Roll.PRECEDING, compounding=Compounding.ANNUAL),
    # RBI: T-bills are discount instruments, money-market actual/365
    "TBILL": dict(freq=0, coupon=0.0, day_count=DayCount.ACT_365F, pay_roll=Roll.FOLLOWING,
                  maturity_roll=Roll.FOLLOWING, compounding=Compounding.SIMPLE),
}
BOND_FIELDS = tuple(f.name for f in fields(Bond))


class CashFlow(NamedTuple):
    period: Period
    coupon: float      # currency amount for `face`
    principal: float
    accrual_yf: float  # year fraction of the whole accrual period, bond day count

    @property
    def amount(self) -> float:
        return self.coupon + self.principal


def period_year_fraction(bond: Bond, period: Period, start: date, end: date) -> float:
    """Year fraction inside `period` under the bond's day count."""
    basis = sebi_basis(bond.issue, period.sched_start) if bond.day_count is DayCount.ACT_ACT_SEBI else None
    return year_fraction(bond.day_count, start, end, ref_start=period.ref_start,
                         ref_end=period.ref_end, freq=bond.freq, basis=basis)


@lru_cache(maxsize=1 << 16)
def schedule(bond: Bond, cal: BusinessCalendar) -> tuple[Period, ...]:
    periods = generate_schedule(
        bond.issue, bond.maturity, bond.freq, calendar=cal, pay_roll=bond.pay_roll,
        maturity_roll=bond.maturity_roll, rule=bond.rule, first_coupon=bond.first_coupon,
        eom=bond.eom, accrue_to_paid=bond.accrue_to_paid,
    )
    if bond.day_count is DayCount.ACT_ACT_ICMA and any(
        p.sched_start < p.ref_start or p.sched_end > p.ref_end for p in periods
    ):
        raise ValueError("long stub periods are not supported for ACT/ACT-ICMA")
    return periods


@lru_cache(maxsize=1 << 16)
def cash_flows(bond: Bond, cal: BusinessCalendar) -> tuple[CashFlow, ...]:
    periods = schedule(bond, cal)
    flows = []
    for i, p in enumerate(periods):
        # Zero-coupon bonds have no accrual and may not even have a coupon frequency
        yf = period_year_fraction(bond, p, p.accrual_start, p.accrual_end) if bond.freq else 0.0
        principal = bond.face if i == len(periods) - 1 else 0.0
        flows.append(CashFlow(p, bond.face * bond.coupon * yf, principal, yf))
    return tuple(flows)


def remaining(bond: Bond, settle: date, cal: BusinessCalendar) -> tuple[CashFlow, ...]:
    """Cash flows the buyer receives when settling on `settle`.

    A coupon whose accrual ends on or before settlement belongs to the seller,
    even if its payment rolled past the settlement date.
    """
    flows = cash_flows(bond, cal)
    if settle < bond.issue:
        raise ValueError(f"settle {settle} is before issue {bond.issue}")
    if settle >= flows[-1].period.accrual_end:
        raise ValueError(f"settle {settle} is on or after the final accrual date {flows[-1].period.accrual_end}")
    return tuple(f for f in flows if f.period.accrual_end > settle)


def accrued(bond: Bond, settle: date, cal: BusinessCalendar) -> float:
    """Accrued interest (currency, for `face`) at settlement."""
    current = remaining(bond, settle, cal)[0].period
    if not bond.coupon or settle <= current.accrual_start:
        return 0.0
    return bond.face * bond.coupon * period_year_fraction(bond, current, current.accrual_start, settle)


def round_amount(x: float, places: int = 0) -> float:
    """Round half-up (FIMMDA: interest rounded to the nearest rupee)."""
    return float(Decimal(repr(x)).quantize(Decimal(1).scaleb(-places), rounding=ROUND_HALF_UP))
