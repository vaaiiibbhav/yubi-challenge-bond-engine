"""Throughput and latency benchmark on a seeded synthetic universe."""
from __future__ import annotations

import os
import platform
import random
import statistics
import time
from datetime import date

import numpy as np

from . import batch
from .bond import cash_flows, schedule
from .calendars import BusinessCalendar
from .gen import random_universe
from .pricing import dirty_price, yield_from_clean


def _median_time(fn, reps: int) -> float:
    """Median wall time of `reps` runs (seconds)."""
    times = []
    for _ in range(reps):
        t = time.perf_counter()
        fn()
        times.append(time.perf_counter() - t)
    return statistics.median(times)


def _percentiles_us(samples_ns: list[int]) -> tuple[float, float, float]:
    q = np.percentile(np.array(samples_ns) / 1e3, [50, 95, 99])
    return float(q[0]), float(q[1]), float(q[2])


def run(n: int = 20_000, seed: int = 7, settle: date = date(2026, 12, 7), reps: int = 5) -> dict:
    cal = BusinessCalendar()
    rng = np.random.default_rng(seed)
    bonds = random_universe(n, seed, settle, cal)
    schedule.cache_clear()
    cash_flows.cache_clear()

    t = time.perf_counter()
    book, errors = batch.compile_book(bonds, settle, cal)
    compile_s = time.perf_counter() - t
    assert not errors, errors[:3]

    y = rng.uniform(0.05, 0.10, size=n)
    price_s = _median_time(lambda: batch.price(book, y), reps)
    tick = y + rng.normal(0.0, 1e-4, size=n)  # a 1bp-sized market move on every bond
    tick_s = _median_time(lambda: batch.analytics(book, tick), reps)
    clean = batch.price(book, y) - book.accrued
    solve_s = _median_time(lambda: batch.solve_yield(book, clean), max(1, reps // 2))
    solved, ok = batch.solve_yield(book, clean)
    deterministic = np.array_equal(batch.price(book, y), batch.price(book, y))

    sample = random.Random(seed).sample(range(n), min(2000, n))
    price_ns, yield_ns = [], []
    for i in sample:
        b = bonds[i]
        t0 = time.perf_counter_ns()
        dirty_price(b, settle, y[i], cal)
        t1 = time.perf_counter_ns()
        yield_from_clean(b, settle, clean[i], cal)
        t2 = time.perf_counter_ns()
        price_ns.append(t1 - t0)
        yield_ns.append(t2 - t1)

    p50, p95, p99 = _percentiles_us(price_ns)
    y50, y95, y99 = _percentiles_us(yield_ns)
    return {
        "bonds": n,
        "cash_flows": int(book.tau.size),
        "compile_s": compile_s,
        "compile_us_per_bond": compile_s / n * 1e6,
        "batch_price_ms": price_s * 1e3,
        "batch_price_bonds_per_s": n / price_s,
        "batch_tick_reprice_with_risk_ms": tick_s * 1e3,
        "batch_yield_solve_ms": solve_s * 1e3,
        "batch_yield_solve_bonds_per_s": n / solve_s,
        "yield_solve_all_converged": bool(ok.all()),
        "yield_solve_max_abs_error": float(np.nanmax(np.abs(solved - y))),
        "scalar_price_us_p50_p95_p99": (p50, p95, p99),
        "scalar_yield_us_p50_p95_p99": (y50, y95, y99),
        "batch_vs_scalar_price_speedup": statistics.mean(price_ns) / 1e9 / (price_s / n),
        "bitwise_deterministic": bool(deterministic),
        "env": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "machine": platform.machine(),
            "system": platform.system(),
            "cpus": os.cpu_count(),
            "processor": platform.processor() or "unknown",
        },
    }


def report(r: dict) -> str:
    p, yl = r["scalar_price_us_p50_p95_p99"], r["scalar_yield_us_p50_p95_p99"]
    env = r["env"]
    lines = [
        f"Benchmark: {r['bonds']:,} bonds, {r['cash_flows']:,} cash flows "
        f"(Python {env['python']}, NumPy {env['numpy']}, {env['system']} {env['machine']}, {env['cpus']} CPUs, single thread)",
        "",
        "| Operation | Result |",
        "|---|---|",
        f"| Compile book (schedules + cash flows, once per settlement date) | {r['compile_s']:.2f} s ({r['compile_us_per_bond']:.0f} us/bond) |",
        f"| Batch price, whole book | {r['batch_price_ms']:.1f} ms ({r['batch_price_bonds_per_s']:,.0f} bonds/s) |",
        f"| Market tick: reprice + full risk, whole book | {r['batch_tick_reprice_with_risk_ms']:.1f} ms |",
        f"| Batch yield from price, whole book | {r['batch_yield_solve_ms']:.1f} ms ({r['batch_yield_solve_bonds_per_s']:,.0f} bonds/s) |",
        f"| Yield solve: all converged / max abs error | {r['yield_solve_all_converged']} / {r['yield_solve_max_abs_error']:.1e} |",
        f"| Scalar price latency p50 / p95 / p99 | {p[0]:.1f} / {p[1]:.1f} / {p[2]:.1f} us |",
        f"| Scalar yield latency p50 / p95 / p99 | {yl[0]:.1f} / {yl[1]:.1f} / {yl[2]:.1f} us |",
        f"| Batch vs scalar pricing speedup | {r['batch_vs_scalar_price_speedup']:.0f}x |",
        f"| Bit-for-bit repeatable | {r['bitwise_deterministic']} |",
    ]
    return "\n".join(lines)
