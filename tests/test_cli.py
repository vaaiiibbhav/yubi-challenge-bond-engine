import csv
import math
import random
from dataclasses import replace
from datetime import date

import pytest

from bond_engine.bond import Bond
from bond_engine.calendars import BusinessCalendar
from bond_engine.cli import main
from bond_engine.csvio import InputError, read_bonds, read_holidays, write_bonds
from bond_engine.gen import random_universe
from bond_engine.pricing import clean_price, yield_from_clean

HEADER = "id,market,issue,maturity,coupon_pct,freq,day_count,face\n"


def read_csv(path):
    with open(path, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def test_bad_rows_isolated(tmp_path):
    bonds = tmp_path / "bonds.csv"
    bonds.write_text(
        HEADER
        + "GOOD,GSEC,2023-01-15,2033-01-15,7.10,,,\n"
        + "BADDATE,GSEC,2023-13-15,2033-01-15,7.10,,,\n"
        + "BADDC,,2023-01-15,2033-01-15,7.10,2,ACT/999,100\n"
        + "NANCPN,GSEC,2023-01-15,2033-01-15,nan,,,\n"
        + "GOOD,GSEC,2023-01-15,2033-01-15,7.10,,,\n"
        + "NOISSUE,GSEC,,2033-01-15,7.10,,,\n"
        + "NOCPN,GSEC,2023-01-15,2033-01-15,,,,\n"
    )
    quotes = tmp_path / "quotes.csv"
    quotes.write_text("id,clean_price,yield_pct\nGOOD,101.25,\n")
    out, errs = tmp_path / "out.csv", tmp_path / "errors.csv"
    code = main(["price", "--bonds", str(bonds), "--quotes", str(quotes), "--settle", "2026-12-07",
                 "--out", str(out), "--errors", str(errs)])
    assert code == 0
    priced = read_csv(out)
    assert [r["id"] for r in priced] == ["GOOD"]
    errors = {(e["row"], e["field"]) for e in read_csv(errs)}
    assert errors == {("3", "issue"), ("4", "day_count"), ("5", "coupon_pct"), ("6", "id"),
                      ("7", "issue"), ("8", "coupon_pct")}


def test_price_matches_scalar_engine(tmp_path):
    bonds = tmp_path / "bonds.csv"
    bonds.write_text(HEADER + "GS,GSEC,2023-01-15,2033-01-15,7.10,,,\nNCD,SEBI_CORP,2024-03-28,2029-03-28,9.25,1,,1000000\n")
    quotes = tmp_path / "quotes.csv"
    quotes.write_text("id,clean_price,yield_pct\nGS,101.25,\nNCD,,8.75\n")
    out = tmp_path / "out.csv"
    assert main(["price", "--bonds", str(bonds), "--quotes", str(quotes), "--settle", "2026-12-07", "--out", str(out)]) == 0
    rows = {r["id"]: r for r in read_csv(out)}
    cal, settle = BusinessCalendar(), date(2026, 12, 7)
    gs = Bond.from_preset("GSEC", id="GS", issue=date(2023, 1, 15), maturity=date(2033, 1, 15), coupon=0.071)
    assert float(rows["GS"]["ytm_pct"]) == pytest.approx(yield_from_clean(gs, settle, 101.25, cal) * 100, abs=1e-6)
    parsed, _ = read_bonds(bonds)
    ncd = parsed[1][1]  # (csv row, Bond)
    assert float(rows["NCD"]["clean"]) == pytest.approx(clean_price(ncd, settle, 0.0875, cal), abs=1e-6)
    assert rows["NCD"]["source"] == "quote_yield" and rows["GS"]["source"] == "quote_clean"


def test_unquoted_bond_priced_off_curve_or_reported(tmp_path):
    bonds = tmp_path / "bonds.csv"
    bonds.write_text(HEADER + "GS,GSEC,2023-01-15,2033-01-15,7.10,,,\n")
    curve = tmp_path / "curve.csv"
    curve.write_text("tenor_years,zero_rate_pct\n1,6.0\n10,6.8\n")
    out, errs = tmp_path / "out.csv", tmp_path / "errors.csv"
    assert main(["price", "--bonds", str(bonds), "--settle", "2026-12-07", "--out", str(out), "--errors", str(errs)]) == 1
    assert read_csv(errs)[0]["field"] == "quote"
    assert main(["price", "--bonds", str(bonds), "--curve", str(curve), "--settle", "2026-12-07", "--out", str(out)]) == 0
    row = read_csv(out)[0]
    assert row["source"] == "curve" and float(row["z_spread_bp"]) == pytest.approx(0.0, abs=1e-6)


def test_missing_required_column_is_a_usage_error(tmp_path, capsys):
    bonds = tmp_path / "bonds.csv"
    bonds.write_text("id,issue\nX,2026-01-01\n")
    assert main(["price", "--bonds", str(bonds), "--settle", "2026-12-07", "--out", str(tmp_path / "o.csv")]) == 2
    assert "maturity" in capsys.readouterr().err


def test_write_then_read_round_trips(tmp_path):
    cal = BusinessCalendar()
    bonds = random_universe(300, seed=3, settle=date(2026, 12, 7), cal=cal)
    path = tmp_path / "bonds.csv"
    write_bonds(path, bonds)
    parsed, errors = read_bonds(path)
    assert errors == []
    for (_, got), want in zip(parsed, bonds):
        # coupon goes through percent text, so allow the last bit to differ
        assert math.isclose(got.coupon, want.coupon, rel_tol=1e-15, abs_tol=1e-18)
        assert replace(got, coupon=want.coupon) == want


def test_demo_is_deterministic(tmp_path, capsys):
    a, b = tmp_path / "a", tmp_path / "b"
    assert main(["demo", "--out-dir", str(a)]) == 0
    assert main(["demo", "--out-dir", str(b)]) == 0
    assert (a / "prices.csv").read_bytes() == (b / "prices.csv").read_bytes()
    assert (a / "errors.csv").read_bytes() == (b / "errors.csv").read_bytes()
    assert "SHA-256" in capsys.readouterr().out


def test_generated_out_of_sample_universe_prices_cleanly(tmp_path):
    assert main(["gen", "--n", "400", "--seed", "99", "--settle", "2026-12-07", "--out-dir", str(tmp_path)]) == 0
    out, errs = tmp_path / "out.csv", tmp_path / "errors.csv"
    code = main(["price", "--bonds", str(tmp_path / "bonds.csv"), "--quotes", str(tmp_path / "quotes.csv"),
                 "--settle", "2026-12-07", "--out", str(out), "--errors", str(errs)])
    assert code == 0 and read_csv(errs) == []
    rows = read_csv(out)
    assert len(rows) == 400 and all(math.isfinite(float(r["ytm_pct"])) for r in rows)


def test_schedule_command_prints_sebi_annexure(tmp_path, capsys):
    bonds = tmp_path / "bonds.csv"
    bonds.write_text("id,market,issue,maturity,coupon_pct,freq,face,accrue_to_paid\n"
                     "XYZ,SEBI_CORP,2013-11-13,2018-11-13,8.95,1,1000000,true\n")
    assert main(["schedule", "--bonds", str(bonds), "--id", "XYZ", "--decimals", "0"]) == 0
    out = capsys.readouterr().out
    assert "89745.00" in out and "2016-11-14" in out and "1447500.00" in out


def test_one_unpriceable_bond_does_not_sink_the_book(tmp_path):
    # Negative curve rates on an 8,000-year bond overflow the discount factor;
    # that bond must be reported while the rest of the book still prices.
    bonds = tmp_path / "bonds.csv"
    bonds.write_text(HEADER + "GS,GSEC,2023-01-15,2033-01-15,7.10,,,\n"
                     + "LONG,,2020-01-31,9999-12-31,7.5,1,ACT/360,100\n")
    curve = tmp_path / "curve.csv"
    curve.write_text("tenor_years,zero_rate_pct\n1,-10.0\n10,-10.0\n")
    out, errs = tmp_path / "out.csv", tmp_path / "errors.csv"
    assert main(["price", "--bonds", str(bonds), "--curve", str(curve), "--settle", "2026-12-07",
                 "--out", str(out), "--errors", str(errs)]) == 0
    assert [r["id"] for r in read_csv(out)] == ["GS"]
    assert [(e["id"], e["field"]) for e in read_csv(errs)] == [("LONG", "curve")]


def test_read_holidays_reads_iso_dates(tmp_path):
    path = tmp_path / "holidays.csv"
    path.write_text("date,name\n2026-01-26,Republic Day\n2026-08-15,Independence Day\n")
    assert read_holidays(path).holidays == frozenset({date(2026, 1, 26), date(2026, 8, 15)})


@pytest.mark.parametrize("text, message", [("date\n26/01/2026\n", "line 2"), ("holiday\n2026-01-26\n", "date")])
def test_read_holidays_rejects_bad_files(tmp_path, text, message):
    path = tmp_path / "holidays.csv"
    path.write_text(text)
    with pytest.raises(InputError, match=message):
        read_holidays(path)


def test_bad_holiday_file_is_a_usage_error(tmp_path, capsys):
    bonds, hol = tmp_path / "bonds.csv", tmp_path / "holidays.csv"
    bonds.write_text(HEADER + "GS,GSEC,2023-01-15,2033-01-15,7.10,,,\n")
    hol.write_text("date\n2026-13-01\n")
    assert main(["price", "--bonds", str(bonds), "--holidays", str(hol), "--settle", "2026-12-07",
                 "--out", str(tmp_path / "o.csv")]) == 2
    assert "line 2" in capsys.readouterr().err


def test_output_folders_are_created(tmp_path):
    bonds = tmp_path / "bonds.csv"
    bonds.write_text(HEADER + "GS,GSEC,2023-01-15,2033-01-15,7.10,,,\n")
    quotes = tmp_path / "quotes.csv"
    quotes.write_text("id,clean_price,yield_pct\nGS,101,\n")
    out, errs = tmp_path / "new" / "o.csv", tmp_path / "new2" / "e.csv"
    assert main(["price", "--bonds", str(bonds), "--quotes", str(quotes), "--settle", "2026-12-07",
                 "--out", str(out), "--errors", str(errs)]) == 0
    assert out.exists() and errs.exists()


FUZZ_CELLS = {
    "id": ["A", "B", "", " ", "dup", "ü€", "1,2"],
    "market": ["", "GSEC", "SEBI_CORP", "TBILL", "gsec", "XX"],
    "issue": ["", "2020-01-31", "2026-12-07", "2026-12-08", "1900-01-01", "2024-02-29", "2023-02-29", "bad"],
    "maturity": ["", "2026-12-08", "2027-02-28", "2030-08-31", "2126-01-01", "2020-01-01", "9999-12-31", "9999-12-31", "x"],
    "coupon_pct": ["", "0", "7.5", "-1", "1e308", "nan", "inf", "abc", "250"],
    "freq": ["", "0", "1", "2", "4", "12", "5", "-2", "2.5"],
    "day_count": ["", "ACT/ACT-ICMA", "ACT/ACT-ISDA", "ACT/ACT-SEBI", "ACT/365F", "ACT/360", "30/360", "30E/360", "ZZ"],
    "face": ["", "100", "0", "-100", "1e308", "nan", "1000000"],
    "pay_roll": ["", "FOLLOWING", "PRECEDING", "MODIFIED_FOLLOWING", "UNADJUSTED", "nope"],
    "maturity_roll": ["", "FOLLOWING", "PRECEDING", "MODIFIED_FOLLOWING", "UNADJUSTED", "nope"],
    "rule": ["", "backward", "forward", "sideways"],
    "first_coupon": ["", "", "", "2027-01-15", "2019-01-01", "bad"],
    "eom": ["", "true", "false", "yes"],
    "compounding": ["", "periodic", "annual", "simple", "weird"],
    "accrue_to_paid": ["", "true", "false", "maybe"],
}
FUZZ_QUOTES = [("100", ""), ("", "7"), ("", "0.5"), ("", ""), ("5", "6"), ("1e-9", ""), ("1e9", ""), ("", "-99"),
               ("", "1e6"), ("nan", ""), ("x", "")]


@pytest.mark.parametrize("seed", range(20))
def test_random_malformed_books_never_crash(tmp_path, seed):
    # Adversarial input: every cell drawn from valid, extreme and garbage values.
    # Each bad row must be reported; nothing may raise or emit a non-finite price.
    from bond_engine.cli import price_book
    from bond_engine.csvio import BOND_COLUMNS
    rng = random.Random(seed)
    rows = [{c: rng.choice(FUZZ_CELLS[c]) + (str(k) if c == "id" else "") for c in BOND_COLUMNS} for k in range(30)]
    with open(tmp_path / "bonds.csv", "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, BOND_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    quotes = "".join(f"{r['id']},{c},{y}\n" for r in rows for c, y in [rng.choice(FUZZ_QUOTES)] if "," not in r["id"])
    (tmp_path / "quotes.csv").write_text("id,clean_price,yield_pct\n" + quotes, encoding="utf-8")
    (tmp_path / "curve.csv").write_text("tenor_years,zero_rate_pct\n0.5,-12\n10,7\n")
    priced, errors = price_book(tmp_path / "bonds.csv", date(2026, 12, 7), tmp_path / "quotes.csv",
                                tmp_path / "curve.csv" if seed % 2 else None)
    assert len(priced) + len({(e.file, e.row) for e in errors if e.file == "bonds.csv"}) <= len(rows)
    for row in priced:
        assert all(math.isfinite(float(row[k])) for k in ("clean", "dirty", "accrued", "ytm_pct"))


def test_quoted_yield_whose_price_overflows_is_reported(tmp_path):
    bonds, quotes = tmp_path / "bonds.csv", tmp_path / "quotes.csv"
    bonds.write_text(HEADER + "GS,GSEC,2023-01-15,2033-01-15,7.10,,,\n"
                     + "LONG,,2020-01-31,9999-12-31,7.5,2,ACT/360,100\n")
    quotes.write_text("id,clean_price,yield_pct\nGS,101,\nLONG,,-99\n")
    out, errs = tmp_path / "out.csv", tmp_path / "errors.csv"
    assert main(["price", "--bonds", str(bonds), "--quotes", str(quotes), "--settle", "2026-12-07",
                 "--out", str(out), "--errors", str(errs)]) == 0
    assert [r["id"] for r in read_csv(out)] == ["GS"]
    assert [(e["id"], e["field"]) for e in read_csv(errs)] == [("LONG", "yield_pct")]
