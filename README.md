# Yubi High-Precision Bond Pricing Engine

Deterministic, high-throughput fixed-income pricing, curve analytics, and price-elasticity engine built for the **Yubi Engineering Campus Challenge (Problem 1)**.

## Architecture & Execution Flow

```
BondTermSheet (Pydantic v2, frozen, SHA-256 cache key)
   │
   ├──► Schedule Generator (backward/forward roll, EOM, stubs, India RBI/NSE calendar)
   │       │
   │       ├──► Exact Decimal Reference Pricer (28-digit ROUND_HALF_EVEN)
   │       │       • Clean / Dirty / Accrued (cum & ex-coupon)
   │       │       • Newton-Raphson + Bisection YTM / YTC / YTP / YTW
   │       │       • Macaulay / Modified Duration, Convexity, DV01
   │       │       • YieldCurve (Linear Zero, Log-Linear DF, Nelson-Siegel) + G/Z-spread
   │       │
   │       └──► NumPy Vectorized Batch Engine (float64 (N, M) padded tensor)
   │               • Zero-loop hot path (< 1e-9 parity vs Decimal on 10k+ bonds)
   │               • Deterministic SHA-256 output hash & order-preserving multiprocessing
   │
   └──► Price Elasticity Module
           • Log-log OLS + symmetric local arc elasticity + seeded bootstrap CI
           • Yield-space ↔ price-space conversion via pricer/duration
           • Revenue-maximizing price (|ε| = 1) & strict data-quality guardrails
```

## Quick Start (One-Command Run)

```bash
make run      # Runs end-to-end demo on Indian G-Sec/Corporate sample data -> ./out/
make test     # Runs all 37 unit, invariant, Hypothesis, and 10k-bond parity tests
make bench    # Runs latency, throughput (1k..1M), memory, and core-scaling benchmarks
make lint     # Runs mypy (strict) and ruff
make docker   # Builds pinned python:3.12-slim image and runs `make run`
```

### Interactive UI & REST API

```bash
PYTHONPATH=src python3 -m bond_engine.cli serve --host 0.0.0.0 --port 8000
```
Open `http://localhost:8000` for the single-page UI, or call `POST /price`, `POST /schedule`, `POST /yield`, `POST /elasticity`, and `POST /batch`.

## Repository Layout

- `src/bond_engine/`: `types.py`, `term_sheet.py`, `day_count.py`, `calendars.py`, `schedule.py`, `curves.py`, `pricer.py`, `batch.py`, `elasticity.py`, `cli.py`, `api.py`, `static/index.html`
- `tests/`: `test_day_count.py`, `test_calendars_schedule.py`, `test_pricer_invariants.py`, `test_curves_spreads.py`, `test_batch_parity.py`, `test_elasticity.py`, `test_api_cli.py`
- `benchmarks/run_bench.py`: Reproducible performance benchmark suite
- `docs/ai_audit_notes.md`: Running log of real bugs caught and fixed during development
