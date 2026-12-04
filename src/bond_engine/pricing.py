"""Scalar reference pricer: price <-> yield, curve pricing and Z-spread.

Prices are per 100 of face. Every bond reduces to (tau_i, amount_i) pairs and
one discount function, so price, yield and risk all share one code path:

    PERIODIC  df = (1 + y/f)^(-f * tau),  tau summed period by period in the
              bond's own day count (ICMA street convention, same as QuantLib)
    ANNUAL    df = (1 + y)^(-tau),        tau = (pay date - settle) / 365
    SIMPLE    df = 1 / (1 + y * tau),     tau = (pay date - settle) / 365

Sums use math.fsum, so this engine is the precision reference the batch
engine is tested against.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import date

from .bond import Bond, Compounding, accrued, period_year_fraction, remaining
from .calendars import BusinessCalendar

YEAR_DAYS = 365.0
HI_CAP = 1e6  # 100,000,000% - beyond this no market price is meaningful


class ConvergenceError(ArithmeticError):
    """The solver could not reach the requested tolerance. Never returns a guess."""


def flow_times(bond: Bond, settle: date, cal: BusinessCalendar) -> tuple[list[float], list[float]]:
    """(tau in years, amount per 100 face) for every cash flow the buyer receives."""
    flows = remaining(bond, settle, cal)
    scale = 100.0 / bond.face
    amounts = [f.amount * scale for f in flows]
    if bond.compounding is Compounding.PERIODIC:
        first = flows[0].period
        t = period_year_fraction(bond, first, settle, first.accrual_end)
        taus = [t]
        for f in flows[1:]:
            t += f.accrual_yf
            taus.append(t)
    else:
        taus = [(f.period.pay_date - settle).days / YEAR_DAYS for f in flows]
    return taus, amounts


def periods_per_year(bond: Bond) -> int:
    return bond.freq if bond.compounding is Compounding.PERIODIC else 1


def lower_yield_bound(compounding: Compounding, m: int, taus: list[float]) -> float:
    """Yield below which discount factors are undefined (base of the power <= 0)."""
    return -1.0 / max(taus) if compounding is Compounding.SIMPLE else -float(m)


def discount_factor(y: float, tau: float, compounding: Compounding, m: int) -> float:
    if compounding is Compounding.SIMPLE:
        return 1.0 / (1.0 + y * tau)
    return (1.0 + y / m) ** (-m * tau)


def pv_and_derivatives(y: float, taus, amounts, compounding: Compounding, m: int) -> tuple[float, float, float]:
    """Present value and its first and second derivatives in y. Overflow -> inf."""
    pv, d1, d2 = [], [], []
    try:
        for tau, cf in zip(taus, amounts):
            if compounding is Compounding.SIMPLE:
                base = 1.0 + y * tau
                pv.append(cf / base)
                d1.append(-cf * tau / base**2)
                d2.append(2.0 * cf * tau * tau / base**3)
            else:
                base = 1.0 + y / m
                df = base ** (-m * tau)
                pv.append(cf * df)
                d1.append(-cf * tau * df / base)
                d2.append(cf * tau * (tau + 1.0 / m) * df / base**2)
    except (OverflowError, ZeroDivisionError):
        return math.inf, -math.inf, math.inf
    return math.fsum(pv), math.fsum(d1), math.fsum(d2)


def solve_decreasing(f, fprime, lo: float, hi: float, x0: float, tol: float = 1e-14, max_iter: int = 200) -> float:
    """Root of a strictly decreasing f on (lo, hi), where f(lo+) > 0 > f(hi).

    Newton steps, falling back to bisection whenever a step leaves the
    current bracket or fails to halve the step before last (rtsafe), so the
    bracket shrinks at least as fast as bisection for monotone f.
    """
    x = x0 if lo < x0 < hi else 0.5 * (lo + hi)
    dx = dx_old = hi - lo
    for _ in range(max_iter):
        fx = f(x)
        if fx == 0.0:
            return x
        if fx > 0.0:
            lo = x
        else:
            hi = x
        d = fprime(x)
        step = fx / d if d and math.isfinite(d) and math.isfinite(fx) else math.nan
        x_new = x - step
        if not (lo < x_new < hi and abs(step) <= 0.5 * abs(dx_old)):
            x_new = 0.5 * (lo + hi)
        dx_old, dx = dx, x_new - x
        if abs(dx) <= tol * max(1.0, abs(x)):
            return x_new
        x = x_new
    raise ConvergenceError(f"no convergence in {max_iter} iterations (bracket {lo}..{hi})")


def _solve_for_target(price_and_slope, target: float, lo: float, x0: float) -> float:
    """Find x with price(x) == target, given price is decreasing and -> inf at lo."""
    hi = 1.0
    while price_and_slope(hi)[0] >= target:
        hi *= 4.0
        if hi > HI_CAP:
            raise ConvergenceError(f"price {target} is below any reachable price")
    return solve_decreasing(
        lambda x: price_and_slope(x)[0] - target, lambda x: price_and_slope(x)[1], lo, hi, x0)


def _check_price(price: float) -> None:
    if not (math.isfinite(price) and price > 0.0):
        raise ValueError(f"price must be a positive finite number, got {price}")


def accrued_per_100(bond: Bond, settle: date, cal: BusinessCalendar) -> float:
    return accrued(bond, settle, cal) * 100.0 / bond.face


def dirty_price(bond: Bond, settle: date, y: float, cal: BusinessCalendar) -> float:
    taus, amounts = flow_times(bond, settle, cal)
    return pv_and_derivatives(y, taus, amounts, bond.compounding, periods_per_year(bond))[0]


def clean_price(bond: Bond, settle: date, y: float, cal: BusinessCalendar) -> float:
    return dirty_price(bond, settle, y, cal) - accrued_per_100(bond, settle, cal)


def yield_from_clean(bond: Bond, settle: date, clean: float, cal: BusinessCalendar) -> float:
    _check_price(clean)
    target = clean + accrued_per_100(bond, settle, cal)
    taus, amounts = flow_times(bond, settle, cal)
    m = periods_per_year(bond)

    def price_and_slope(y):
        pv, d1, _ = pv_and_derivatives(y, taus, amounts, bond.compounding, m)
        return pv, d1

    return _solve_for_target(price_and_slope, target, lower_yield_bound(bond.compounding, m, taus), bond.coupon or 0.05)


@dataclass(frozen=True)
class ZeroCurve:
    """Continuously compounded zero curve; linear in r*t (log-linear discount factors)."""
    tenors: tuple[float, ...]  # years from settlement, strictly increasing, > 0
    rates: tuple[float, ...]   # decimals

    def __post_init__(self):
        if not self.tenors or len(self.tenors) != len(self.rates):
            raise ValueError("curve needs equal, non-zero numbers of tenors and rates")
        if not all(math.isfinite(v) for v in (*self.tenors, *self.rates)):
            raise ValueError("curve values must be finite")
        if self.tenors[0] <= 0 or any(b <= a for a, b in zip(self.tenors, self.tenors[1:])):
            raise ValueError("curve tenors must be positive and strictly increasing")

    def zero(self, t: float) -> float:
        ts, rs = self.tenors, self.rates
        if t <= ts[0]:
            return rs[0]
        if t >= ts[-1]:
            return rs[-1]
        for i in range(1, len(ts)):
            if t <= ts[i]:
                w = (t - ts[i - 1]) / (ts[i] - ts[i - 1])
                return (rs[i - 1] * ts[i - 1] + w * (rs[i] * ts[i] - rs[i - 1] * ts[i - 1])) / t
        raise AssertionError("unreachable")


def _curve_flows(bond: Bond, settle: date, curve: ZeroCurve, cal: BusinessCalendar):
    scale = 100.0 / bond.face
    for f in remaining(bond, settle, cal):
        t = (f.period.pay_date - settle).days / YEAR_DAYS
        yield t, f.amount * scale, curve.zero(t)


def curve_dirty_price(bond: Bond, settle: date, curve: ZeroCurve, cal: BusinessCalendar, spread: float = 0.0) -> float:
    """Discount each cash flow at its pay date on the zero curve plus a flat spread."""
    return math.fsum(cf * math.exp(-(r + spread) * t) for t, cf, r in _curve_flows(bond, settle, curve, cal))


def z_spread(bond: Bond, settle: date, clean: float, curve: ZeroCurve, cal: BusinessCalendar) -> float:
    """Flat spread over the zero curve that reprices the bond to `clean`."""
    _check_price(clean)
    target = clean + accrued_per_100(bond, settle, cal)
    flows = list(_curve_flows(bond, settle, curve, cal))

    def price_and_slope(s):
        try:
            terms = [(cf * math.exp(-(r + s) * t), t) for t, cf, r in flows]
            return math.fsum(pv for pv, _ in terms), -math.fsum(t * pv for pv, t in terms)
        except OverflowError:
            return math.inf, -math.inf

    return _solve_for_target(price_and_slope, target, -HI_CAP, 0.0)
