"""CSV input/output. This is the trust boundary: every cell is validated, and a
bad row becomes a RowError naming its field instead of stopping the batch.

bonds.csv   id, market, issue, maturity, coupon_pct, freq, day_count, face,
            pay_roll, maturity_roll, rule, first_coupon, eom, compounding,
            accrue_to_paid
            `market` (GSEC | SEBI_CORP | TBILL) fills conventions; any other
            filled cell overrides it. Without a market, coupon_pct, freq and
            day_count are required. Dates are ISO (YYYY-MM-DD).
quotes.csv  id, clean_price, yield_pct  (exactly one of the two per row)
curve.csv   tenor_years, zero_rate_pct  (continuously compounded)
"""
from __future__ import annotations

import csv
import math
from datetime import date
from enum import Enum
from pathlib import Path
from typing import NamedTuple

from .bond import PRESETS, Bond, Compounding
from .calendars import BusinessCalendar, Roll
from .daycount import DayCount
from .pricing import ZeroCurve

BOND_COLUMNS = ("id", "market", "issue", "maturity", "coupon_pct", "freq", "day_count", "face",
                "pay_roll", "maturity_roll", "rule", "first_coupon", "eom", "compounding", "accrue_to_paid")
# (csv column, Bond field) that must come from the row or its market preset
REQUIRED = (("issue", "issue"), ("maturity", "maturity"), ("coupon_pct", "coupon"),
            ("freq", "freq"), ("day_count", "day_count"))


class InputError(Exception):
    """A whole file is unusable (missing, or missing a required column)."""


class RowError(NamedTuple):
    file: str
    row: int  # line number in the file, header is line 1
    id: str
    field: str
    reason: str


class _FieldError(ValueError):
    def __init__(self, field: str, reason: str):
        super().__init__(reason)
        self.field = field


def _finite(text: str) -> float:
    value = float(text)
    if not math.isfinite(value):
        raise ValueError(f"{text!r} is not a finite number")
    return value


def _boolean(text: str) -> bool:
    lowered = text.lower()
    if lowered in ("true", "1", "yes", "y"):
        return True
    if lowered in ("false", "0", "no", "n"):
        return False
    raise ValueError(f"{text!r} is not true/false")


def _enum(enum: type[Enum]):
    def parse(text: str):
        for member in enum:
            if text.upper() in (member.value.upper(), member.name):
                return member
        raise ValueError(f"{text!r} is not one of {[m.value for m in enum]}")
    return parse


PARSERS = {
    "issue": date.fromisoformat,
    "maturity": date.fromisoformat,
    "first_coupon": date.fromisoformat,
    "coupon_pct": _finite,
    "freq": int,
    "face": _finite,
    "day_count": _enum(DayCount),
    "pay_roll": _enum(Roll),
    "maturity_roll": _enum(Roll),
    "compounding": _enum(Compounding),
    "rule": str.lower,
    "eom": _boolean,
    "accrue_to_paid": _boolean,
}


def _reader(path: str | Path, required: tuple[str, ...]):
    try:
        fh = open(path, newline="", encoding="utf-8-sig")  # tolerate an Excel BOM
    except OSError as exc:
        raise InputError(f"cannot open {path}: {exc.strerror}") from exc
    reader = csv.DictReader(fh)
    missing = [c for c in required if c not in (reader.fieldnames or [])]
    if missing:
        fh.close()
        raise InputError(f"{path}: missing required column(s): {', '.join(missing)}")
    return fh, reader


def _parse_bond(row: dict) -> Bond:
    bond_id = (row.get("id") or "").strip()
    if not bond_id:
        raise _FieldError("id", "missing id")
    fields = {}
    for column, parse in PARSERS.items():
        text = (row.get(column) or "").strip()
        if text:
            try:
                fields[column] = parse(text)
            except ValueError as exc:
                raise _FieldError(column, str(exc)) from exc
    if "coupon_pct" in fields:
        fields["coupon"] = fields.pop("coupon_pct") / 100.0
    market = (row.get("market") or "").strip().upper()
    if market and market not in PRESETS:
        raise _FieldError("market", f"{market!r} is not one of {sorted(PRESETS)}")
    merged = {**PRESETS.get(market, {}), **fields}
    for column, key in REQUIRED:
        if key not in merged:
            raise _FieldError(column, "required (no market preset supplies it)")
    try:
        return Bond(id=bond_id, **merged)
    except ValueError as exc:
        raise _FieldError("term_sheet", str(exc)) from exc


def read_bonds(path: str | Path) -> tuple[list[tuple[int, Bond]], list[RowError]]:
    """Parsed bonds as (line number, Bond), plus one RowError per rejected row."""
    name = Path(path).name
    fh, reader = _reader(path, ("id", "issue", "maturity"))
    parsed, errors, seen = [], [], set()
    with fh:
        for line, row in enumerate(reader, start=2):
            bond_id = (row.get("id") or "").strip()
            try:
                if bond_id in seen:
                    raise _FieldError("id", "duplicate id")
                parsed.append((line, _parse_bond(row)))
                seen.add(bond_id)
            except _FieldError as exc:
                errors.append(RowError(name, line, bond_id, exc.field, str(exc)))
    return parsed, errors


def write_bonds(path: str | Path, bonds: list[Bond]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh, lineterminator="\n")
        writer.writerow(BOND_COLUMNS)
        for b in bonds:
            writer.writerow([
                b.id, "", b.issue.isoformat(), b.maturity.isoformat(), repr(b.coupon * 100), b.freq,
                b.day_count.value, repr(b.face), b.pay_roll.value, b.maturity_roll.value, b.rule,
                b.first_coupon.isoformat() if b.first_coupon else "", str(b.eom).lower(),
                b.compounding.value, str(b.accrue_to_paid).lower(),
            ])


def read_quotes(path: str | Path) -> tuple[dict[str, tuple[str, float, int]], list[RowError]]:
    """id -> ("clean" | "yield", value as decimal for yields, line number)."""
    name = Path(path).name
    fh, reader = _reader(path, ("id",))
    quotes, errors = {}, []
    with fh:
        for line, row in enumerate(reader, start=2):
            bond_id = (row.get("id") or "").strip()
            clean = (row.get("clean_price") or "").strip()
            yld = (row.get("yield_pct") or "").strip()
            try:
                if not bond_id:
                    raise _FieldError("id", "missing id")
                if bond_id in quotes:
                    raise _FieldError("id", "duplicate quote")
                if bool(clean) == bool(yld):
                    raise _FieldError("quote", "give exactly one of clean_price or yield_pct")
                try:
                    value = _finite(clean or yld)
                except ValueError as exc:
                    raise _FieldError("clean_price" if clean else "yield_pct", str(exc)) from exc
                if clean and value <= 0:
                    raise _FieldError("clean_price", "price must be positive")
                quotes[bond_id] = ("clean", value, line) if clean else ("yield", value / 100.0, line)
            except _FieldError as exc:
                errors.append(RowError(name, line, bond_id, exc.field, str(exc)))
    return quotes, errors


def read_curve(path: str | Path) -> ZeroCurve:
    fh, reader = _reader(path, ("tenor_years", "zero_rate_pct"))
    with fh:
        try:
            points = sorted((_finite(r["tenor_years"]), _finite(r["zero_rate_pct"]) / 100.0) for r in reader)
            return ZeroCurve(tuple(t for t, _ in points), tuple(r for _, r in points))
        except (ValueError, TypeError) as exc:
            raise InputError(f"{path}: invalid curve ({exc})") from exc


def read_holidays(path: str | Path) -> BusinessCalendar:
    """Calendar from a CSV with an ISO `date` column (weekends are always holidays)."""
    fh, reader = _reader(path, ("date",))
    with fh:
        holidays = set()
        for line, row in enumerate(reader, start=2):
            try:
                holidays.add(date.fromisoformat((row["date"] or "").strip()))
            except ValueError as exc:
                raise InputError(f"{path}: line {line}: bad holiday date ({exc})") from exc
    return BusinessCalendar(frozenset(holidays))


def write_rows(path: str | Path, columns: tuple[str, ...], rows: list[dict]) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=columns, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
