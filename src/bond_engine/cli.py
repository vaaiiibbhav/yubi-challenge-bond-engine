"""Command line: python -m bond_engine <command> ...

  price     price a book from CSV files (quotes and/or a zero curve)
  schedule  print one bond's cash-flow schedule
  demo      run the sample data end to end
  gen       write a seeded synthetic universe (bonds.csv + quotes.csv)
  bench     throughput / latency benchmark
  all       tests, demo and benchmark (the container's default)

Exit codes: 0 = at least one bond priced, 1 = nothing priced or tests failed,
2 = unusable input file.
"""
from __future__ import annotations

import argparse
import hashlib
import math
import sys
from datetime import date
from pathlib import Path

import numpy as np

from . import batch
from .bond import Bond, cash_flows, round_amount
from .calendars import BusinessCalendar
from .csvio import (InputError, RowError, read_bonds, read_curve, read_holidays, read_quotes, write_bonds,
                    write_rows)
from .demand import clearing_price, fit_constant_elasticity, synthetic_bids
from .gen import random_universe
from .pricing import clean_price, curve_dirty_price, yield_from_clean, z_spread

ROOT = Path(__file__).resolve().parents[2]
SAMPLE_DIR = ROOT / "data" / "sample"
SAMPLE_SETTLE = date(2026, 12, 7)
PRICE_COLUMNS = ("id", "settle", "source", "clean", "dirty", "accrued", "ytm_pct", "macaulay",
                 "modified", "convexity", "dv01", "elasticity", "z_spread_bp")
ERROR_COLUMNS = RowError._fields


def _fmt(x: float, places: int) -> str:
    return f"{x:.{places}f}" if math.isfinite(x) else ""


def price_book(bonds_path, settle: date, quotes_path=None, curve_path=None, holidays_path=None):
    """Price every bond in a CSV. Returns (output rows, errors), rows in input order."""
    parsed, errors = read_bonds(bonds_path)
    bonds_file = Path(bonds_path).name
    cal = read_holidays(holidays_path) if holidays_path else BusinessCalendar()
    quotes, quote_errors = read_quotes(quotes_path) if quotes_path else ({}, [])
    errors += quote_errors
    bad_quote_ids = {e.id for e in quote_errors}
    curve = read_curve(curve_path) if curve_path else None

    lines = [line for line, _ in parsed]
    bonds = [b for _, b in parsed]
    known = {b.id for b in bonds}
    errors += [RowError(Path(quotes_path).name, line, qid, "id", "quote for an unknown bond id")
               for qid, (_, _, line) in quotes.items() if qid not in known]
    book, compile_errors = batch.compile_book(bonds, settle, cal)
    failed = set()
    for i, bond_id, reason in compile_errors:
        failed.add(i)
        errors.append(RowError(bonds_file, lines[i], bond_id, "settle" if "settle" in reason else "schedule", reason))
    kept = [i for i in range(len(bonds)) if i not in failed]

    n = len(book)
    clean, ytm, source = np.full(n, np.nan), np.full(n, np.nan), [""] * n
    for j, i in enumerate(kept):
        bond = bonds[i]
        if bond.id in quotes:
            kind, value, _ = quotes[bond.id]
            (clean if kind == "clean" else ytm)[j] = value
            source[j] = f"quote_{kind}"
        elif curve is not None and bond.id not in bad_quote_ids:
            try:
                clean[j] = curve_dirty_price(bond, settle, curve, cal) - book.accrued[j]
                source[j] = "curve"
            except OverflowError:
                errors.append(RowError(bonds_file, lines[i], bond.id, "curve", "discount factor overflows on this curve"))
        elif bond.id not in bad_quote_ids:  # a bad quote is already reported in its own file
            errors.append(RowError(bonds_file, lines[i], bond.id, "quote", "no quote for this bond and no curve given"))

    solve = ~np.isnan(clean)
    solved, ok = batch.solve_yield(book, np.where(solve, clean, np.nan))
    ytm = np.where(solve, solved, ytm)
    for j in np.flatnonzero(solve & ~ok):
        i = kept[j]
        errors.append(RowError(bonds_file, lines[i], bonds[i].id, "quote",
                               f"no yield reproduces clean price {clean[j]} (outside the reachable range)"))

    risk = batch.analytics(book, ytm)
    rows = []
    for j, i in enumerate(kept):
        if not math.isfinite(ytm[j]):
            continue
        bond = bonds[i]
        if not math.isfinite(risk["dirty"][j]):  # only a quoted yield can get here
            errors.append(RowError(Path(quotes_path).name, quotes[bond.id][2], bond.id, "yield_pct",
                                   f"price overflows at yield {ytm[j] * 100}%"))
            continue
        try:
            z = z_spread(bond, settle, float(risk["clean"][j]), curve, cal) * 1e4 if curve else math.nan
        except (ArithmeticError, ValueError):  # no spread reprices it: leave the column blank
            z = math.nan
        rows.append({
            "id": bond.id, "settle": settle.isoformat(), "source": source[j],
            "clean": _fmt(risk["clean"][j], 6), "dirty": _fmt(risk["dirty"][j], 6),
            "accrued": _fmt(risk["accrued"][j], 6), "ytm_pct": _fmt(ytm[j] * 100, 6),
            "macaulay": _fmt(risk["macaulay"][j], 6), "modified": _fmt(risk["modified"][j], 6),
            "convexity": _fmt(risk["convexity"][j], 4), "dv01": _fmt(risk["dv01"][j], 8),
            "elasticity": _fmt(risk["elasticity"][j], 6), "z_spread_bp": _fmt(z, 4),
        })
    errors.sort(key=lambda e: (e.file, e.row))
    return rows, errors


def cmd_price(args) -> int:
    rows, errors = price_book(args.bonds, args.settle, args.quotes, args.curve, args.holidays)
    write_rows(args.out, PRICE_COLUMNS, rows)
    if args.errors:
        write_rows(args.errors, ERROR_COLUMNS, [e._asdict() for e in errors])
    print(f"priced {len(rows)} bond(s), rejected {len(errors)} row(s) -> {args.out}")
    return 0 if rows else 1


def print_schedule(bond: Bond, cal: BusinessCalendar, decimals: int = 2) -> None:
    print(f"{'#':>3}  {'scheduled':10}  {'paid':10}  {'days':>4}  {'coupon':>14}  {'principal':>14}  {'total':>14}")
    total = 0.0
    for k, f in enumerate(cash_flows(bond, cal), start=1):
        p = f.period
        coupon, principal = round_amount(f.coupon, decimals), round_amount(f.principal, decimals)
        total += coupon + principal
        print(f"{k:>3}  {p.sched_end}  {p.pay_date}  {(p.accrual_end - p.accrual_start).days:>4}  "
              f"{coupon:>14.2f}  {principal:>14.2f}  {coupon + principal:>14.2f}")
    print(f"{'total':>53}  {total:>14.2f}")


def cmd_schedule(args) -> int:
    cal = read_holidays(args.holidays) if args.holidays else BusinessCalendar()
    parsed, errors = read_bonds(args.bonds)
    match = [b for _, b in parsed if b.id == args.id]
    if not match:
        reason = next((e.reason for e in errors if e.id == args.id), "not found")
        print(f"bond {args.id!r}: {reason}", file=sys.stderr)
        return 1
    print_schedule(match[0], cal, args.decimals)
    return 0


def _demand_demo(cal: BusinessCalendar) -> None:
    ncd = Bond.from_preset("SEBI_CORP", id="NEW-NCD", issue=SAMPLE_SETTLE,
                           maturity=date(2031, 12, 8), coupon=0.0875, freq=1)
    true_e = -24.0
    fit = fit_constant_elasticity(*synthetic_bids(40, elasticity=true_e, seed=7))
    covered = sum(f.ci_low <= true_e <= f.ci_high for f in
                  (fit_constant_elasticity(*synthetic_bids(40, true_e, seed)) for seed in range(1000)))
    target = 500.0
    p_star = clearing_price(fit, target)
    y_star = yield_from_clean(ncd, SAMPLE_SETTLE, p_star, cal)
    print("Price elasticity of demand: book-build for a 5y 8.75% NCD, issue size Rs 500 cr")
    print(f"  {fit.n} simulated bids (true elasticity {true_e:.1f}): estimate {fit.elasticity:.2f} "
          f"(95% CI {fit.ci_low:.2f} .. {fit.ci_high:.2f}), R^2 {fit.r2:.3f}")
    print(f"  calibration: the 95% CI covered the true elasticity in {covered / 10:.1f}% of 1,000 simulated book-builds")
    print(f"  demand clears Rs {target:.0f} cr at clean price {p_star:.4f} = yield {y_star * 100:.4f}%")
    print(f"  check: price at that yield {clean_price(ncd, SAMPLE_SETTLE, y_star, cal):.4f}")


def cmd_demo(args) -> int:
    data, out = Path(args.data_dir), Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rows, errors = price_book(data / "bonds.csv", SAMPLE_SETTLE, data / "quotes.csv",
                              data / "zero_curve.csv", data / "holidays.csv")
    write_rows(out / "prices.csv", PRICE_COLUMNS, rows)
    write_rows(out / "errors.csv", ERROR_COLUMNS, [e._asdict() for e in errors])
    digest = hashlib.sha256((out / "prices.csv").read_bytes()).hexdigest()

    print(f"Sample book, settlement {SAMPLE_SETTLE} ({data})\n")
    print(f"{'id':22} {'source':12} {'clean':>10} {'ytm %':>9} {'mod dur':>8} {'convex':>9} {'dv01':>8} {'z bp':>8}")
    for r in rows:
        print(f"{r['id']:22} {r['source']:12} {float(r['clean']):>10.4f} {float(r['ytm_pct']):>9.4f} "
              f"{float(r['modified']):>8.3f} {float(r['convexity']):>9.2f} {float(r['dv01']):>8.5f} "
              f"{r['z_spread_bp'] and float(r['z_spread_bp']):>8.1f}")
    print(f"\n{len(rows)} priced, {len(errors)} rejected (with reasons in {out / 'errors.csv'}):")
    for e in errors:
        print(f"  {e.file} line {e.row} {e.id or '-'} [{e.field}] {e.reason}")
    print(f"\nOutput {out / 'prices.csv'}  SHA-256 {digest}\n")

    cal = read_holidays(data / "holidays.csv")
    annexure = Bond.from_preset("SEBI_CORP", id="XYZ-2018", issue=date(2013, 11, 13), maturity=date(2018, 11, 13),
                                coupon=0.0895, freq=1, face=1_000_000.0, accrue_to_paid=True)
    print("SEBI CIR/IMD/DF/18/2013 Annexure A, reproduced (face Rs 10,00,000, 8.95%, rounded to the rupee):")
    print_schedule(annexure, BusinessCalendar(), decimals=0)
    print()
    _demand_demo(cal)
    return 0 if rows else 1


def cmd_gen(args) -> int:
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    cal = BusinessCalendar()
    write_bonds(out / "bonds.csv", random_universe(args.n, args.seed, args.settle, cal))
    parsed, errors = read_bonds(out / "bonds.csv")  # price exactly what was written
    assert not errors, errors[:3]
    bonds = [b for _, b in parsed]
    book, _ = batch.compile_book(bonds, args.settle, cal)
    truth = np.random.default_rng(args.seed).uniform(0.03, 0.12, size=len(book))
    clean = batch.price(book, truth) - book.accrued
    write_rows(out / "quotes.csv", ("id", "clean_price", "truth_yield_pct"),
               [{"id": i, "clean_price": repr(float(c)), "truth_yield_pct": repr(float(t) * 100)}
                for i, c, t in zip(book.ids, clean, truth)])
    print(f"wrote {len(bonds)} bonds and quotes to {out}")
    return 0


def cmd_bench(args) -> int:
    from .bench import report, run
    print(report(run(n=args.n, seed=args.seed)))
    return 0


def cmd_all(args) -> int:
    import pytest  # dev dependency, present in the container
    print("== Test suite ==", flush=True)
    if pytest.main(["-p", "no:cacheprovider", str(ROOT / "tests")]) != 0:
        return 1
    print("\n== Demo ==", flush=True)
    if cmd_demo(argparse.Namespace(data_dir=SAMPLE_DIR, out_dir=args.out_dir)) != 0:
        return 1
    print("\n== Benchmark ==", flush=True)
    return cmd_bench(args)


def _date(text: str) -> date:
    try:
        return date.fromisoformat(text)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"expected YYYY-MM-DD, got {text!r}") from exc


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m bond_engine", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("price", help="price a book from CSV files")
    p.add_argument("--bonds", required=True)
    p.add_argument("--settle", required=True, type=_date)
    p.add_argument("--quotes")
    p.add_argument("--curve")
    p.add_argument("--holidays")
    p.add_argument("--out", required=True)
    p.add_argument("--errors")
    p.set_defaults(func=cmd_price)

    s = sub.add_parser("schedule", help="print one bond's cash flows")
    s.add_argument("--bonds", required=True)
    s.add_argument("--id", required=True)
    s.add_argument("--holidays")
    s.add_argument("--decimals", type=int, default=2, help="round amounts (0 = nearest rupee, FIMMDA)")
    s.set_defaults(func=cmd_schedule)

    d = sub.add_parser("demo", help="run the sample data end to end")
    d.add_argument("--data-dir", default=str(SAMPLE_DIR))
    d.add_argument("--out-dir", default="out")
    d.set_defaults(func=cmd_demo)

    g = sub.add_parser("gen", help="write a seeded synthetic universe")
    g.add_argument("--n", type=int, default=10_000)
    g.add_argument("--seed", type=int, default=7)
    g.add_argument("--settle", type=_date, default=SAMPLE_SETTLE)
    g.add_argument("--out-dir", required=True)
    g.set_defaults(func=cmd_gen)

    for name, func, n_default in (("bench", cmd_bench, 100_000), ("all", cmd_all, 20_000)):
        b = sub.add_parser(name, help="benchmark" if name == "bench" else "tests + demo + benchmark")
        b.add_argument("--n", type=int, default=n_default)
        b.add_argument("--seed", type=int, default=7)
        b.add_argument("--out-dir", default="out")
        b.set_defaults(func=func)

    args = parser.parse_args(argv)
    try:
        return args.func(args)
    except InputError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
