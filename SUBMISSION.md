# Problem 1: High-Precision Bond Pricing Engine

- **Candidate Name**: Niyati Seth
- **Institution & Roll Identifier**: VIT-AP 23BCB7071
- **GitHub Repository**: https://github.com/niyati0505/yubi-challenge-PS1
- **Target Commit Hash**: [Target Commit Hash]

## 1. Problem Definition
Indian fixed-income platforms require a deterministic, audit-grade bond pricing engine capable of handling complex term sheets, eight ISDA/ICMA day-count conventions, business-day calendars, yield-curve analytics, primary/secondary price elasticity of demand, and high-throughput portfolio batching without floating-point drift.

## 2. Solution Approach with Use Case
A debt-capital-markets analyst or automated RFQ engine submits an immutable `BondTermSheet` (defaulting to Indian conventions: `ACT/365F`, `T+1` settlement, `INDIA_RBI_NSE` calendar) and market data (yield, price, benchmark curve, or book-building bids):
1. `BondTermSheet` validates invariants (maturity > issue, positive face/redemption, valid step-up/amortization/option dates) and computes a SHA-256 cache key.
2. `generate_schedule` rolls backward from maturity with EOM and stub handling, adjusting payment dates per business-day convention.
3. Single-bond requests route to the exact `Decimal` pricer (`28` digits, `ROUND_HALF_EVEN`); batch requests compile schedules into a contiguous `(N, M)` `float64` tensor for vectorized NumPy evaluation.
4. Primary-issuance desks pass bid `(price/yield, quantity)` pairs to `estimate_elasticity` to obtain own-price elasticity, regime, and the proceeds-maximizing price (`|ε| = 1`).

**Trade-off**: Maintaining dual `Decimal` and `float64` paths avoids per-bond Python loops in batch pricing while preserving `< 1e-9` clean-price parity against regulatory-grade arithmetic.

## 3. User Interface Design
A lightweight FastAPI server exposes `/price`, `/schedule`, `/yield`, `/elasticity`, and `/batch`, serving a self-contained offline HTML UI (`static/index.html`) with three panels: Pricing & Risk cards, a full Cash-Flow Schedule table, and an interactive Demand & Elasticity SVG plot.

## 4. System Architecture & Technical Approach
- **Domain & Schedules**: `BondTermSheet` (frozen Pydantic v2) + `lru_cache` keyed by canonical SHA-256 (independent of `PYTHONHASHSEED`).
- **Day-Count & Curves**: Exact `Decimal` year fractions for `30/360_US`, `30E/360`, `30E/360_ISDA`, `ACT/360`, `ACT/365F`, `ACT/365L`, `ACT/ACT_ISDA`, and `ACT/ACT_ICMA`. `YieldCurve` supports linear-zero, log-linear discount factors, and deterministic grid+OLS Nelson-Siegel fitting, plus Newton/bisection Z-spread and G-spread.
- **Pricing & Yield Solver**: Dirty price `P = Σ CF_k (1 + y/f)^(-f·t_k)`, accrued interest with negative ex-coupon adjustment, analytical Macaulay/modified duration, convexity, and DV01. `yield_from_price` pairs analytical Newton-Raphson with a bracketed bisection fallback guaranteed to converge for negative and extreme yields.
- **Batch Engine**: `prepare_batch` packs `N` bonds into `(N, M_max)` masked `float64` arrays so `price_prepared_batch` executes zero-loop SIMD vector ops.
- **Elasticity**: Log-log OLS (`ln Q = α + ε ln P`), symmetric local arc elasticity, 500-sample seeded bootstrap CIs, semi-log revenue-max price `P* = 1/b`, and strict guardrails returning `unreliable` for `n < 4`, non-positive values, zero dispersion, or upward-sloping demand.

## 5. Invariants, Concurrency & Edge Conditions
37 automated tests (`pytest` + `hypothesis` + `mypy --strict` + `ruff`) prove:
- Round-trip `yield(price(y)) ≈ y` across randomized bonds, negative yields (`-200 bps` to `+2500 bps`), and stubs.
- Par pricing (`100.0`) when `y == coupon_rate` on coupon dates; exact zero-coupon closed form; `dirty = clean + accrued`; negative ex-coupon accrued; monotonicity; pull-to-par; finite-difference duration/convexity parity.
- `< 1e-9` clean-price parity between `Decimal` and NumPy across 10,000 randomized bonds; bit-identical `output_hash()` across repeated and shuffled runs.
- Rejection of settlement >= maturity, NaN/Inf inputs, empty batches, duplicate/unsorted curve tenors, and degenerate demand data.

## 6. Empirical Benchmarks & Performance Metrics
Measured on `Windows-11-10.0.26300-SP0`, Python `3.12.4`, NumPy `2.4.2`, 16-core CPU, `15.19 GB` RAM, seed `42`:
- **Single-bond latency**: `Decimal` price `p50=66.0µs / p95=110.44µs / p99=142.75µs`; `Decimal` yield `p50=188.1µs / p95=257.17µs / p99=327.19µs`; NumPy 1-bond `p50=26.3µs / p95=44.52µs / p99=78.68µs`.
- **Vectorized hot-path throughput**: `1k` = `751,202 bonds/s` (`0.65 MB`); `10k` = `2,377,895 bonds/s` (`6.49 MB`); `100k` = `2,095,377 bonds/s` (`64.85 MB`); `1M` = `1,775,523 bonds/s` (`648.5 MB`).
- **Speedup (1k bonds)**: `526.5x` vs `Decimal` reference (`0.3135s` vs `0.000596s`).
- **Core scaling (50k e2e)**: `1` worker `1.509s`, `2` workers `1.415s`, `4` workers `1.197s`.

## 7. Trade-Off Analysis & Scalability Limits
Padding `(N, M_max)` assumes bounded cash-flow counts (`M_max ≈ 60–120`). At `10x` scale (`10M` bonds), dense padding consumes `~6.5 GB` RAM and `prepare_batch` Python object construction becomes the bottleneck (`~30s`). Remediation: CSR sparse cash-flow arrays (`indptr`, `times`, `flows`) and Cython/Rust/Numba schedule generation with shared-memory Arrow IPC across workers.

## 8. AI Assistance Audit Log
- **Tools used**: Antigravity (Gemini 4 Hydrogen).
- **Real bug caught & fixed**: In `src/bond_engine/elasticity.py`, `_arc_elasticity` initially computed arc elasticity using the two immediately adjacent sorted points around `ref_price`. On 30 synthetic bids spanning `[94, 106]`, adjacent `ΔP/P` was `~0.4%`, so `1%` log-normal demand noise overwhelmed the signal and produced `arc_elasticity = -5.456` instead of `-2.25` (caught by `test_recover_known_elasticity_within_ci`). Widening the local estimator to a symmetric window `half_win = max(1, n // 5)` restored accuracy within tolerance.
