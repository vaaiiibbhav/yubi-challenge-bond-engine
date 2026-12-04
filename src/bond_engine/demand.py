"""Price elasticity of investor demand for a bond.

Constant-elasticity model Q = A * P^e, fitted by least squares on
log Q = log A + e * log P. Used for book-building: given bids (price,
amount), estimate e with a 95% confidence interval and find the price
(hence yield) at which demand equals the issue size.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

_Z975 = 1.959963984540054


def _t975(dof: int) -> float:
    """97.5% Student-t quantile, Cornish-Fisher expansion (error < 1e-4 for dof >= 5)."""
    z, v = _Z975, float(dof)
    return (z + (z**3 + z) / (4 * v) + (5 * z**5 + 16 * z**3 + 3 * z) / (96 * v**2)
            + (3 * z**7 + 19 * z**5 + 17 * z**3 - 15 * z) / (384 * v**3))


@dataclass(frozen=True)
class DemandFit:
    elasticity: float  # % change in quantity per % change in price
    intercept: float   # log A
    se: float          # standard error of the elasticity
    ci_low: float      # 95% confidence interval
    ci_high: float
    n: int
    r2: float

    def quantity(self, price: float) -> float:
        return math.exp(self.intercept + self.elasticity * math.log(price))


def fit_constant_elasticity(prices, quantities) -> DemandFit:
    p, q = np.asarray(prices, dtype=float), np.asarray(quantities, dtype=float)
    if p.shape != q.shape or p.ndim != 1 or p.size < 3:
        raise ValueError("need at least 3 (price, quantity) pairs of equal length")
    if not (np.all(np.isfinite(p)) and np.all(np.isfinite(q)) and np.all(p > 0) and np.all(q > 0)):
        raise ValueError("prices and quantities must be positive and finite")
    x, z = np.log(p), np.log(q)
    dx, dz = x - x.mean(), z - z.mean()
    sxx = float(dx @ dx)
    if sxx == 0.0:
        raise ValueError("prices do not vary, elasticity is not identified")
    slope = float(dx @ dz) / sxx
    intercept = float(z.mean() - slope * x.mean())
    resid = z - (intercept + slope * x)
    ssr, sst = float(resid @ resid), float(dz @ dz)
    se = math.sqrt(ssr / (p.size - 2) / sxx)
    half = _t975(p.size - 2) * se
    return DemandFit(slope, intercept, se, slope - half, slope + half, int(p.size),
                     1.0 - ssr / sst if sst else 1.0)


def clearing_price(fit: DemandFit, target_quantity: float) -> float:
    """Price at which fitted demand equals `target_quantity`."""
    if not (target_quantity > 0 and fit.elasticity != 0):
        raise ValueError("need a positive target and a non-zero elasticity")
    return math.exp((math.log(target_quantity) - fit.intercept) / fit.elasticity)


def synthetic_bids(n: int, elasticity: float, seed: int, size_at_par: float = 500.0,
                   noise: float = 0.05, price_range: tuple[float, float] = (97.0, 103.0)):
    """Seeded bids from a known demand curve with log-normal noise (for tests and the demo)."""
    rng = np.random.default_rng(seed)
    prices = rng.uniform(*price_range, size=n)
    qty = size_at_par * (prices / 100.0) ** elasticity * np.exp(noise * rng.standard_normal(n))
    return prices, qty
