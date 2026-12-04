"""Seeded generator of random, valid bond universes for benchmarks and out-of-sample tests."""
from __future__ import annotations

import random
from datetime import date, timedelta

from .bond import Bond, Compounding, cash_flows
from .calendars import BusinessCalendar, Roll
from .daycount import DayCount, add_months

GENERIC_DAY_COUNTS = (DayCount.ACT_ACT_ISDA, DayCount.ACT_365F, DayCount.ACT_360,
                      DayCount.THIRTY_360, DayCount.THIRTY_E_360)


def _draw(rng: random.Random, settle: date, i: int) -> Bond:
    kind = rng.choices(("GSEC", "SEBI_CORP", "TBILL", "ICMA", "GENERIC"), weights=(30, 35, 10, 10, 15))[0]
    if kind == "TBILL":
        tenor = rng.choice((91, 182, 364))
        issue = settle - timedelta(days=rng.randint(0, tenor - 1))
        return Bond.from_preset("TBILL", id=f"TB{i:07d}", issue=issue, maturity=issue + timedelta(days=tenor))
    issue = settle - timedelta(days=rng.randint(0, 365 * 15))
    if kind == "GSEC":
        maturity = add_months(issue, 12 * rng.randint(2, 40))
        return Bond.from_preset("GSEC", id=f"GS{i:07d}", issue=issue, maturity=maturity,
                                coupon=round(rng.uniform(5.5, 8.5), 2) / 100)
    if kind == "SEBI_CORP":
        maturity = add_months(issue, rng.randint(12, 180))
        return Bond.from_preset("SEBI_CORP", id=f"NCD{i:07d}", issue=issue, maturity=maturity,
                                coupon=round(rng.uniform(6.5, 12.5), 2) / 100,
                                freq=rng.choices((1, 2, 4, 12), weights=(50, 20, 15, 15))[0],
                                face=rng.choice((1_000.0, 100_000.0, 1_000_000.0)))
    maturity = issue + timedelta(days=rng.randint(200, 365 * 30))
    if kind == "ICMA":
        return Bond(f"IC{i:07d}", issue, maturity, round(rng.uniform(0.0, 9.0), 3) / 100,
                    rng.choice((1, 2)), DayCount.ACT_ACT_ICMA)
    return Bond(
        f"GN{i:07d}", issue, maturity, round(rng.uniform(0.0, 15.0), 3) / 100,
        rng.choice((1, 2, 4, 12)), rng.choice(GENERIC_DAY_COUNTS),
        pay_roll=rng.choice(tuple(Roll)), maturity_roll=rng.choice(tuple(Roll)),
        rule=rng.choice(("backward", "forward")),
        compounding=rng.choice((Compounding.PERIODIC, Compounding.ANNUAL)),
    )


def random_universe(n: int, seed: int, settle: date, cal: BusinessCalendar) -> list[Bond]:
    """`n` valid bonds, all alive at `settle`. Same seed -> same universe on every platform."""
    rng = random.Random(seed)
    bonds = []
    while len(bonds) < n:
        try:
            bond = _draw(rng, settle, len(bonds))
            if cash_flows(bond, cal)[-1].period.accrual_end > settle:
                bonds.append(bond)
        except ValueError:
            continue  # e.g. a final stub that collapses over a weekend; draw again
    return bonds
