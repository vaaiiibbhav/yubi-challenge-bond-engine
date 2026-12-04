"""Vectorised pricing for a whole book.

Cash-flow schedules only change with the settlement date, market data
changes constantly. So the book is compiled once per settlement date into
padded (n_bonds, max_flows) matrices, and every repricing after that is
pure NumPy. Padding uses tau = 0 and amount = 0, which contributes nothing.

Same formulas as `pricing.py`; the test suite holds the two engines to a
1e-12 relative difference.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date

import numpy as np

from .bond import Bond, Compounding
from .calendars import BusinessCalendar
from .pricing import HI_CAP, accrued_per_100, flow_times, periods_per_year


@dataclass(frozen=True)
class CompiledBook:
    ids: tuple[str, ...]
    tau: np.ndarray      # (n, k) years to each cash flow, 0 in padding
    amt: np.ndarray      # (n, k) cash flow per 100 face, 0 in padding
    m: np.ndarray        # (n,) compounding periods per year
    simple: np.ndarray   # (n,) money-market (simple) discounting
    accrued: np.ndarray  # (n,) per 100 face
    guess: np.ndarray    # (n,) solver starting point (the coupon rate)


def compile_book(bonds: list[Bond], settle: date, cal: BusinessCalendar) -> tuple[CompiledBook, list[tuple[int, str, str]]]:
    """Compile bonds for one settlement date. Bonds that cannot be priced are
    returned as (index, id, reason) and left out of the book."""
    rows, errors = [], []
    for i, bond in enumerate(bonds):
        try:
            taus, amounts = flow_times(bond, settle, cal)
            rows.append((bond, taus, amounts, accrued_per_100(bond, settle, cal)))
        except ValueError as exc:
            errors.append((i, bond.id, str(exc)))
    n, k = len(rows), max((len(r[1]) for r in rows), default=0)
    tau, amt = np.zeros((n, k)), np.zeros((n, k))
    for j, (_, taus, amounts, _) in enumerate(rows):
        tau[j, : len(taus)] = taus
        amt[j, : len(amounts)] = amounts
    book = CompiledBook(
        ids=tuple(r[0].id for r in rows),
        tau=tau,
        amt=amt,
        m=np.array([periods_per_year(r[0]) for r in rows], dtype=float),
        simple=np.array([r[0].compounding is Compounding.SIMPLE for r in rows], dtype=bool),
        accrued=np.array([r[3] for r in rows], dtype=float),
        guess=np.array([r[0].coupon or 0.05 for r in rows], dtype=float),
    )
    return book, errors


def _pv_derivs(tau, amt, m, simple, y):
    """PV, dPV/dy, d2PV/dy2 for the given rows. Overflow becomes inf, never an exception."""
    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        yv, mv = y[:, None], m[:, None]
        base = 1.0 + yv / mv
        df = base ** (-mv * tau)
        d1 = -tau * df / base
        d2 = tau * (tau + 1.0 / mv) * df / base**2
        if simple.any():
            s = np.flatnonzero(simple)
            sb = 1.0 + yv[s] * tau[s]
            df[s], d1[s], d2[s] = 1.0 / sb, -tau[s] / sb**2, 2.0 * tau[s] ** 2 / sb**3
        return (amt * df).sum(axis=1), (amt * d1).sum(axis=1), (amt * d2).sum(axis=1), df


def price(book: CompiledBook, y: np.ndarray) -> np.ndarray:
    """Dirty price per 100 face for every bond at yields `y`."""
    return _pv_derivs(book.tau, book.amt, book.m, book.simple, np.asarray(y, dtype=float))[0]


def solve_yield(book: CompiledBook, clean: np.ndarray, tol: float = 1e-14, max_iter: int = 200) -> tuple[np.ndarray, np.ndarray]:
    """Yields reproducing `clean` prices. Returns (yields, ok); failed rows are NaN and ok=False.

    All bonds iterate together: Newton steps, replaced by bisection whenever a
    step leaves the bond's bracket. Converged bonds drop out of later passes.
    """
    clean = np.asarray(clean, dtype=float)
    n = len(book.ids)
    target = clean + book.accrued
    with np.errstate(invalid="ignore"):
        valid = np.isfinite(clean) & (clean > 0)
    max_tau = book.tau.max(axis=1, initial=0.0)
    lo = np.where(book.simple, -1.0 / np.where(max_tau > 0, max_tau, 1.0), -book.m)
    hi = np.ones(n)
    for _ in range(12):  # widen the upper bracket until price(hi) < target (4^12 > HI_CAP)
        need = valid & (price(book, hi) >= target)
        if not need.any():
            break
        hi = np.where(need, hi * 4.0, hi)
    valid &= hi <= HI_CAP
    y = np.where((book.guess > lo) & (book.guess < hi), book.guess, 0.5 * (lo + hi))
    done = np.zeros(n, dtype=bool)
    active = np.flatnonzero(valid)
    for _ in range(max_iter):
        if active.size == 0:
            break
        ya = y[active]
        pv, d1, _, _ = _pv_derivs(book.tau[active], book.amt[active], book.m[active], book.simple[active], ya)
        f = pv - target[active]
        lo[active] = np.where(f > 0, ya, lo[active])
        hi[active] = np.where(f < 0, ya, hi[active])
        with np.errstate(divide="ignore", invalid="ignore"):
            y_new = ya - f / d1
        outside = ~((y_new > lo[active]) & (y_new < hi[active]))
        y_new = np.where(outside, 0.5 * (lo[active] + hi[active]), y_new)
        converged = (f == 0) | (np.abs(y_new - ya) <= tol * np.maximum(1.0, np.abs(ya)))
        y[active] = np.where(f == 0, ya, y_new)
        done[active[converged]] = True
        active = active[~converged]
    y = np.where(done, y, np.nan)
    return y, done


def analytics(book: CompiledBook, y: np.ndarray) -> dict[str, np.ndarray]:
    y = np.asarray(y, dtype=float)
    dirty, d1, d2, df = _pv_derivs(book.tau, book.amt, book.m, book.simple, y)
    with np.errstate(divide="ignore", invalid="ignore"):
        return {
            "dirty": dirty,
            "clean": dirty - book.accrued,
            "accrued": book.accrued,
            "ytm": y,
            "macaulay": (book.tau * book.amt * df).sum(axis=1) / dirty,
            "modified": -d1 / dirty,
            "convexity": d2 / dirty,
            "dv01": -d1 * 1e-4,
            "elasticity": d1 * y / dirty,
        }
