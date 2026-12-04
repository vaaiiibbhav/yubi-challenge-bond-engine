"""Price sensitivity to yield: duration, convexity, DV01 and elasticity (analytic)."""
from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import date

from .bond import Bond
from .calendars import BusinessCalendar
from .pricing import accrued_per_100, discount_factor, flow_times, periods_per_year, pv_and_derivatives


@dataclass(frozen=True)
class Analytics:
    dirty: float
    clean: float
    accrued: float
    ytm: float
    macaulay: float    # years, PV-weighted time to cash flows
    modified: float    # -(dP/dy) / P
    convexity: float   # (d2P/dy2) / P
    dv01: float        # price change per 100 face for a 1bp fall in yield
    elasticity: float  # (dP/P) / (dy/y) = -modified * y


def analytics(bond: Bond, settle: date, y: float, cal: BusinessCalendar) -> Analytics:
    taus, amounts = flow_times(bond, settle, cal)
    m = periods_per_year(bond)
    dirty, d1, d2 = pv_and_derivatives(y, taus, amounts, bond.compounding, m)
    if not (math.isfinite(dirty) and dirty > 0.0):
        raise ValueError(f"yield {y} gives no finite positive price")
    pvs = [cf * discount_factor(y, t, bond.compounding, m) for t, cf in zip(taus, amounts)]
    accrued = accrued_per_100(bond, settle, cal)
    return Analytics(
        dirty=dirty,
        clean=dirty - accrued,
        accrued=accrued,
        ytm=y,
        macaulay=math.fsum(t * pv for t, pv in zip(taus, pvs)) / dirty,
        modified=-d1 / dirty,
        convexity=d2 / dirty,
        dv01=-d1 * 1e-4,
        elasticity=d1 * y / dirty,
    )
