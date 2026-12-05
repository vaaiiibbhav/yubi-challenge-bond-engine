**Submission Header:** Problem 1 – High-Precision Bond Pricing Engine

**Candidate Name:** Vaibhav Verma

**Institution & Roll Identifier:** VIT Bhopal University | 23BCE11700

**GitHub Repository Link:** https://github.com/vaaiiibbhav/yubi-challenge-bond-engine

**Target Commit Hash:** 63b0b534a05ed3def4b996436370475ac736210c

## 1. Problem Definition
Price a large bond book deterministically and fast.
- Conventions decide prices to the paisa: day counts, stubs, holiday rolls, and SEBI's leap-year and payment rules.
- Every tick reprices thousands of bonds.

Elasticity of demand, in both senses:
- price sensitivity to yield (duration);
- investor demand versus price in a book-build.

## 2. Solution Approach with usecase
1. **Term sheets** go in `bonds.csv`. A `market` preset (`GSEC`, `SEBI_CORP`, `TBILL`) supplies conventions; columns override it.
2. **Market data:** quotes (clean or yield), optional zero curve and holidays.
3. **`price`** outputs prices, yields, risk and Z-spreads. Bad rows go to `errors.csv` (line, field, reason); the rest still prices.
4. **`schedule --id X`** audits cash flows; **`gen`**/**`bench`** stress-test.

Trade-offs:
- Python + NumPy: readable conventions, vectorised hot path.
- Settlement is an explicit input.
- Solvers converge or flag, never guess.

## 3. User Interface Design
CLI, CSV in and out. Exit codes: 0 priced, 1 nothing priced, 2 unusable file.

## 4. System Architecture & Technical Approach
- **Price:** P(y) = Σ CFᵢ·DF(y,τᵢ).
  - Periodic yields accumulate τ per period in the bond's own day count (ICMA).
  - SEBI yields are annual actual/365; T-bill yields are simple.
- **Z-spread** over a continuously compounded zero curve.
- **Demand:** fit Q = A·Pᵉ by log-log OLS with a t-interval, then solve the clearing price (and yield) for the issue size.
- **Schedules** derive from one anchor (no month-end drift).
  - Accrual and pay dates are separate (SEBI pays next working day, accrues to the scheduled date).
- **Static/dynamic split:** `compile_book` flattens the book into a CSR tape of (time, amount), once per settlement date.
  - Each tick is one NumPy pass (`bincount` reductions for P, P′, P″); this beat padded matrices 20×.
- **Yields:** vectorised Newton with a per-bond bisection bracket.

## 5. Invariants, Concurrency & Edge Conditions
153 tests (Hypothesis derandomized):
- **QuantLib 1.44 oracle:** clean and accrued match on 300 random bonds (six day counts, both stub rules).
- **SEBI:** 2013 Annexure A reproduced to the rupee (89,745 at 367/366; 89,255 at 364/365); both 2016 examples match.
- **Price:** dirty = clean + accrued; strictly decreasing and convex in yield; solved yields reprice to 1e-12.
- **Cash flows:** 0 ≤ accrued ≤ coupon; principal sums to face.
- **Batch:** equals scalar to 1e-12; demo output hash identical on Windows and Linux.

Edge cases: seeded CSV fuzzing (garbage/extreme cells never crash a book), settlement on (holiday-rolled) coupon dates, month-end/29 Feb anchors, odd stubs, holiday maturities, negative yields, prices of 5 and 300, settlement outside the bond's life. The engine is pure, so sharding is safe.

## 6. Empirical Benchmarks & Performance Metrics
- **Environment:** i5-13450HX, 16 GB, Windows 11, Python 3.12.16, NumPy 2.5.5, single thread.
- **Book:** seeded mixed universe, 100,000 bonds, 2.70M cash flows, maturities 3 months to 40 years.

| Operation | Result |
|---|---|
| Compile (once per settlement) | 16.1 s |
| Batch price | 75 ms (1.34M bonds/s) |
| Tick: reprice + full risk | 140 ms |
| Batch yield solve | 780 ms, all converged, max error 7.5e-14 |
| Scalar price p50/p95/p99 | 32/197/619 µs |

Batch is 94× faster than scalar. Docker/Linux (20k bonds): 2.1M bonds/s. The demand 95% interval covered the true elasticity in 94.5% of 1,000 simulated book-builds.

## 7. Trade-Off Analysis & Scalability Limits
- **Space for speed:** the tape costs 34 bytes per cash flow.
- **Two paths:** scalar is the auditable reference; batch is tested against it.

At 10× (1M bonds):
- **Compile is the bottleneck** (~160 s, single-threaded Python). Remediation: shard across processes (~12 s on 16 cores); persist memory-mapped tapes keyed by term-sheet hash and settlement; recompile only changed bonds.
- **Ticks become bandwidth-bound** (0.9 GB tape, ~1.5 s per reprice). Remediation: partition the tape across shared-memory workers; reprice only moved quotes.

## 8. AI Assistance Audit Log (Mandatory)
**Tool:** Claude Code (Anthropic Claude Opus 5.5) for research, planning and code drafts. Correctness rests on independent checks (SEBI/RBI sources, QuantLib, property tests).

Mistakes I caught:
1. **T-bill day count.** It claimed ACT/364, confusing tenor with basis; the RBI primer says actual/365. Fixed before coding.
2. **Yield solver.** Its Newton only bisected on leaving the bracket, so on steep curves (8,000-year bonds) it crawled, ran out of iterations and sank the whole book. Fuzzing found it; fixed with rtsafe halving and per-bond isolation.
3. **ICMA reference period.** For a single short-period bond it anchored the reference period at the start (/366); QuantLib uses maturity (/365). QuantLib parity tests caught it on a 20-day bond (100.000546 vs 100.000548); fixed, regression-tested.
