# Bond pricing engine

[![ci](https://github.com/vaaiiibbhav/yubi-challenge-bond-engine/actions/workflows/ci.yml/badge.svg)](https://github.com/vaaiiibbhav/yubi-challenge-bond-engine/actions/workflows/ci.yml)

A deterministic fixed-income pricing engine for Indian and international bonds. It covers G-secs, SEBI-listed NCDs, T-bills and ICMA/ISDA bonds. Inputs are term sheets and market quotes as CSV. Outputs are clean/dirty prices, yields, duration, convexity, DV01 and Z-spreads. It also includes a price-elasticity-of-demand model for book-building.

## Run it (one command)

```bash
docker build -t bond-engine . && docker run --rm bond-engine
```

`make run` does the same, and CI runs it on every push. The cold build downloads about 40 MB of pinned wheels and takes about 1 minute on a typical connection; the run takes about 20 seconds. The run does three things:

1. **Test suite.** 153 tests, including 300 random bonds checked against QuantLib, property-based invariants and a seeded CSV fuzz test.
2. **Demo on `data/sample/`.**
   - Prices a 22-bond book and rejects 5 bad rows, each with a reason.
   - Reproduces the SEBI 2013 circular's worked example to the rupee.
   - Runs a demand-elasticity book-build.
   - Prints the SHA-256 of `prices.csv`. The hash is identical on Windows and in the Linux container.
3. **Benchmark** on a seeded 20,000-bond universe.

## Your own data

Mount a folder and point the CLI at it:

```bash
docker run --rm -v "$PWD/mydata:/work" bond-engine price \
  --bonds /work/bonds.csv --quotes /work/quotes.csv --curve /work/curve.csv \
  --holidays /work/holidays.csv --settle 2026-12-07 \
  --out /work/prices.csv --errors /work/errors.csv
```

The container runs as uid 10001. On Linux, add `--user "$(id -u):$(id -g)"` if that user can't write to the folder. For a stress workload, generate a fresh universe with known true yields, then price it:

```bash
docker run --rm -v "$PWD/oos:/work" bond-engine gen --n 50000 --seed 123 --out-dir /work
docker run --rm -v "$PWD/oos:/work" bond-engine price --bonds /work/bonds.csv --quotes /work/quotes.csv --settle 2026-12-07 --out /work/prices.csv
```

`quotes.csv` from `gen` carries a `truth_yield_pct` column, so you can check the recovered `ytm_pct` against it.

| Command | What it does |
|---|---|
| `all [--n N]` | tests, then the sample demo, then the benchmark (the image default) |
| `price --bonds --settle [--quotes] [--curve] [--holidays] --out [--errors]` | price a book. Exit 0 if anything priced, 1 if nothing did, 2 on an unusable file |
| `schedule --bonds --id [--holidays] [--decimals 0]` | print one bond's cash flows (`--decimals 0` rounds to the rupee, as FIMMDA does) |
| `demo [--data-dir] [--out-dir]` | the sample run above |
| `gen --n --seed [--settle] --out-dir` | seeded synthetic universe plus quotes |
| `bench [--n 100000]` | throughput and latency |

Without Docker (Python 3.12 and [uv](https://docs.astral.sh/uv/)):

```bash
uv sync --frozen
uv run pytest
PYTHONPATH=src uv run python -m bond_engine all      # PowerShell: $env:PYTHONPATH="src"
```

## Input files

**`bonds.csv`**: one row per bond.

| column | meaning |
|---|---|
| `id` | unique identifier |
| `market` | optional preset that fills in the conventions (table below); any other filled cell overrides it |
| `issue`, `maturity`, `first_coupon` | ISO dates; `first_coupon` is optional and sets an odd first period |
| `coupon_pct`, `freq` | annual coupon in percent; payments per year: 0 (zero coupon), 1, 2, 3, 4, 6 or 12 |
| `day_count` | `ACT/ACT-ICMA`, `ACT/ACT-ISDA`, `ACT/ACT-SEBI`, `ACT/365F`, `ACT/360`, `30/360`, `30E/360` |
| `face` | face value, default 100 |
| `pay_roll`, `maturity_roll` | `UNADJUSTED`, `FOLLOWING`, `MODIFIED_FOLLOWING`, `PRECEDING` |
| `rule` | `backward` (default, stub at the front) or `forward` |
| `eom` | `true` keeps month-end coupons on the last day of the month |
| `compounding` | `periodic` (street yield), `annual` (XIRR-style, actual/365), `simple` (money market) |
| `accrue_to_paid` | `true` for the legacy SEBI 2013 rule: interest runs to the actual payment date |

| `market` | conventions |
|---|---|
| `GSEC` | semi-annual, 30/360, following, periodic yield (RBI) |
| `SEBI_CORP` | ACT/ACT with SEBI's 366-day leap-year rule; coupons paid next working day, but interest only to the scheduled date; maturity paid previous working day; annual yield |
| `TBILL` | zero coupon, actual/365 simple yield (RBI) |

**`quotes.csv`**: `id, clean_price, yield_pct`. Each row has exactly one of the two. Prices are per 100 face.

**`curve.csv`**: `tenor_years, zero_rate_pct`, continuously compounded. Rates are linear in r·t between tenors and flat beyond the ends. If a curve is given, bonds without a quote are priced off it, and quoted bonds get a Z-spread.

**`holidays.csv`**: a `date` column. Weekends are always non-business days.

**Outputs.**
- `prices.csv`:
  - `clean`, `dirty`, `accrued` per 100.
  - `ytm_pct`.
  - `macaulay` and `modified` duration in years.
  - `convexity`.
  - `dv01` per 100 per basis point.
  - `elasticity`: the yield elasticity of price, (dP/dy)·y/P.
  - `z_spread_bp`.
- `errors.csv`: `file, row, id, field, reason`. A bad row is reported there and never stops the rest of the book.

The sample data is illustrative: real-looking term sheets, with prices and rates chosen by hand. It is not market data.

## How it works

```
CSV rows ──csvio──> Bond (frozen, validated) ──schedule──> periods ──bond──> cash flows
                                                                             │
       scalar path: pricing.py (one bond, exact, the reference)  <───────────┤
       batch path:  batch.compile_book(bonds, settle) ──> flat cash-flow tape
                    price / solve_yield / analytics = vectorised passes over the tape
```

| module | responsibility |
|---|---|
| `daycount.py` | year fractions for the seven conventions, including SEBI's 366 rule |
| `calendars.py` | business-day calendar and roll conventions |
| `schedule.py` | coupon dates built from one anchor (no month-end drift), stubs, ICMA reference periods, pay vs accrual dates |
| `bond.py` | term sheet, market presets, cash flows, accrued interest |
| `pricing.py` | dirty/clean price, safeguarded Newton yield solver, zero curve, Z-spread |
| `risk.py` | duration, convexity, DV01, elasticity |
| `batch.py` | compiles a book once per settlement date into a CSR tape; each market tick is then one NumPy pass |
| `demand.py` | constant-elasticity demand fit with a confidence interval, and the clearing price for an issue size |
| `csvio.py`, `cli.py` | the trust boundary (every cell validated) and the commands |
| `gen.py`, `bench.py` | seeded synthetic universes and the benchmark |

The scalar path is the readable reference. The batch path must match it to 1e-12 relative, and a test enforces that. QuantLib appears only in the tests, as an independent oracle.

Design notes and the reasoning behind each trade-off are in [SUBMISSION.md](SUBMISSION.md).
