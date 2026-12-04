"""Vectorised pricing for a whole book.

Cash-flow schedules only change with the settlement date; market data
changes constantly. So the book is compiled once per settlement date into a
flat cash-flow tape (CSR layout: every real cash flow once, sorted by bond,
with its bond index), and every repricing after that is pure NumPy over the
tape. No padding: cost is proportional to the number of real cash flows.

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
    row: np.ndarray      # (F,) bond index of each cash flow, sorted
    tau: np.ndarray      # (F,) years to the cash flow
    amt: np.ndarray      # (F,) amount per 100 face
    mt: np.ndarray       # (F,) m * tau, the compounding exponent
    start: np.ndarray    # (n + 1,) offsets: bond i owns flows start[i]:start[i+1]
    m: np.ndarray        # (n,) compounding periods per year
    simple: np.ndarray   # (n,) money-market (simple) discounting
    accrued: np.ndarray  # (n,) per 100 face
    guess: np.ndarray    # (n,) solver starting point (the coupon rate)
    max_tau: np.ndarray  # (n,) longest cash-flow time

    def __len__(self) -> int:
        return len(self.ids)


def compile_book(bonds: list[Bond], settle: date, cal: BusinessCalendar) -> tuple[CompiledBook, list[tuple[int, str, str]]]:
    """Compile bonds for one settlement date. Bonds that cannot be priced are
    returned as (index, id, reason) and left out of the book."""
    kept, taus, amounts, counts, errors = [], [], [], [], []
    for i, bond in enumerate(bonds):
        try:
            t, a = flow_times(bond, settle, cal)
            accrued = accrued_per_100(bond, settle, cal)
        except ValueError as exc:
            errors.append((i, bond.id, str(exc)))
            continue
        kept.append((bond, accrued))
        taus.extend(t)
        amounts.extend(a)
        counts.append(len(t))
    counts = np.array(counts, dtype=np.int64)
    m = np.array([periods_per_year(b) for b, _ in kept], dtype=float)
    row = np.repeat(np.arange(len(kept)), counts)
    tau = np.array(taus, dtype=float)
    book = CompiledBook(
        ids=tuple(b.id for b, _ in kept),
        row=row,
        tau=tau,
        amt=np.array(amounts, dtype=float),
        mt=m[row] * tau,
        start=np.concatenate(([0], np.cumsum(counts))),
        m=m,
        simple=np.array([b.compounding is Compounding.SIMPLE for b, _ in kept], dtype=bool),
        accrued=np.array([a for _, a in kept], dtype=float),
        guess=np.array([b.coupon or 0.05 for b, _ in kept], dtype=float),
        max_tau=np.maximum.reduceat(tau, np.cumsum(counts) - counts) if len(kept) else np.zeros(0),
    )
    return book, errors


def _flows_of(book: CompiledBook, rows: np.ndarray):
    """Flow indices of `rows` and each flow's position within `rows`."""
    counts = book.start[rows + 1] - book.start[rows]
    local = np.repeat(np.arange(len(rows)), counts)
    offsets = np.cumsum(counts) - counts
    return np.arange(counts.sum()) - offsets[local] + book.start[rows][local], local


def _evaluate(book: CompiledBook, y: np.ndarray, rows: np.ndarray | None = None, second: bool = False):
    """Per-bond PV, dPV/dy and (optionally) d2PV/dy2 and per-flow discount factors.

    Compound: df = exp(-m*tau*log1p(y/m)); simple: df = 1/(1 + y*tau).
    Outside the domain values become inf/nan, never exceptions.
    """
    if rows is None:
        idx, local, n, m, simple = slice(None), book.row, len(book), book.m, book.simple
    else:
        idx, local = _flows_of(book, rows)
        n, m, simple = len(rows), book.m[rows], book.simple[rows]
    tau, amt, mt = book.tau[idx], book.amt[idx], book.mt[idx]
    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        base = (1.0 + y / m)[local]
        df = np.exp(-mt * np.log1p(y / m)[local])
        g = -tau * df / base
        h = tau * (tau + 1.0 / m[local]) * df / base**2 if second else None
        s = np.flatnonzero(simple[local])
        if s.size:
            sb = 1.0 + y[local[s]] * tau[s]
            df[s], g[s] = 1.0 / sb, -tau[s] / sb**2
            if second:
                h[s] = 2.0 * tau[s] ** 2 / sb**3
        pv = np.bincount(local, amt * df, minlength=n)
        d1 = np.bincount(local, amt * g, minlength=n)
        d2 = np.bincount(local, amt * h, minlength=n) if second else None
    return pv, d1, d2, df


def price(book: CompiledBook, y: np.ndarray) -> np.ndarray:
    """Dirty price per 100 face for every bond at yields `y`."""
    return _evaluate(book, np.asarray(y, dtype=float))[0]


def solve_yield(book: CompiledBook, clean: np.ndarray, tol: float = 1e-14, max_iter: int = 200) -> tuple[np.ndarray, np.ndarray]:
    """Yields reproducing `clean` prices. Returns (yields, ok); failed rows are NaN and ok=False.

    All bonds iterate together: Newton steps, replaced by bisection whenever a
    step leaves the bond's bracket or fails to halve the step before last.
    Converged bonds drop out of later passes.
    """
    clean = np.asarray(clean, dtype=float)
    n = len(book)
    target = clean + book.accrued
    with np.errstate(invalid="ignore"):
        valid = np.isfinite(clean) & (clean > 0)
    lo = np.where(book.simple, -1.0 / np.where(book.max_tau > 0, book.max_tau, 1.0), -book.m)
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
    dx_old = hi - lo
    dx = dx_old.copy()
    for _ in range(max_iter):
        if active.size == 0:
            break
        ya = y[active]
        pv, d1, _, _ = _evaluate(book, ya, active)
        # price overflows (inf, or NaN from 0 x inf) only when the yield is too low
        f = np.where(np.isnan(pv), np.inf, pv - target[active])
        lo[active] = np.where(f > 0, ya, lo[active])
        hi[active] = np.where(f < 0, ya, hi[active])
        with np.errstate(divide="ignore", invalid="ignore"):
            step = f / d1
        y_new = ya - step
        # bisect if Newton leaves the bracket or fails to halve the step before last (rtsafe)
        newton_ok = (y_new > lo[active]) & (y_new < hi[active]) & (np.abs(step) <= 0.5 * np.abs(dx_old[active]))
        y_new = np.where(newton_ok, y_new, 0.5 * (lo[active] + hi[active]))
        dx_old[active], dx[active] = dx[active], y_new - ya
        converged = (f == 0) | (np.isfinite(f) & (np.abs(y_new - ya) <= tol * np.maximum(1.0, np.abs(ya))))
        y[active] = np.where(f == 0, ya, y_new)
        done[active[converged]] = True
        active = active[~converged]
    return np.where(done, y, np.nan), done


def analytics(book: CompiledBook, y: np.ndarray) -> dict[str, np.ndarray]:
    y = np.asarray(y, dtype=float)
    dirty, d1, d2, df = _evaluate(book, y, second=True)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):  # non-finite rows are flagged by callers
        return {
            "dirty": dirty,
            "clean": dirty - book.accrued,
            "accrued": book.accrued,
            "ytm": y,
            "macaulay": np.bincount(book.row, book.tau * book.amt * df, minlength=len(book)) / dirty,
            "modified": -d1 / dirty,
            "convexity": d2 / dirty,
            "dv01": -d1 * 1e-4,
            "elasticity": d1 * y / dirty,
        }
