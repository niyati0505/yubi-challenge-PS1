"""Reproducible benchmark suite for single-bond latency, batch throughput, memory, and core scaling."""

from __future__ import annotations

import argparse
from datetime import date
from decimal import Decimal
import json
import os
from pathlib import Path
import platform
import time
import tracemalloc

import numpy as np
import psutil
import pydantic

from bond_engine.batch import prepare_batch, price_batch, price_prepared_batch
from bond_engine.pricer import price_from_yield, yield_from_price
from bond_engine.term_sheet import BondTermSheet
from bond_engine.types import DayCountConvention, PaymentFrequency


def _make_template_bonds(n: int) -> tuple[list[BondTermSheet], np.ndarray]:
    base = [
        BondTermSheet(
            isin=f"INE_BENCH_{k}",
            face_value=Decimal("1000"),
            issue_date=date(2023, 1, 15),
            maturity_date=date(2023 + 3 + (k % 8), 1, 15),
            coupon_rate=Decimal("0.0750"),
            frequency=PaymentFrequency.SEMI_ANNUAL,
            day_count=DayCountConvention.ACT_365F,
            holiday_calendar="INDIA_RBI_NSE",
        )
        for k in range(10)
    ]
    bonds = [base[i % 10] for i in range(n)]
    rng = np.random.default_rng(42)
    yields = rng.uniform(0.05, 0.11, size=n)
    return bonds, yields


def _percentiles_us(samples_sec: list[float]) -> dict[str, float]:
    arr = np.asarray(samples_sec, dtype=np.float64) * 1e6
    return {
        "p50_us": round(float(np.percentile(arr, 50)), 2),
        "p95_us": round(float(np.percentile(arr, 95)), 2),
        "p99_us": round(float(np.percentile(arr, 99)), 2),
    }


def run_benchmarks(out_dir: Path) -> dict[str, object]:
    out_dir.mkdir(parents=True, exist_ok=True)
    s_date = date(2025, 4, 16)
    ts = _make_template_bonds(1)[0][0]

    # 1. Single-bond latency
    dec_price_times: list[float] = []
    dec_yield_times: list[float] = []
    for _ in range(300):
        t0 = time.perf_counter()
        res = price_from_yield(ts, Decimal("0.0725"), settlement_date=s_date)
        dec_price_times.append(time.perf_counter() - t0)

        t0 = time.perf_counter()
        _ = yield_from_price(ts, res.clean_price, is_clean=True, settlement_date=s_date)
        dec_yield_times.append(time.perf_counter() - t0)

    prep_1 = prepare_batch([ts], settlement_date=s_date)
    y_1 = np.array([0.0725], dtype=np.float64)
    fast_1_times: list[float] = []
    for _ in range(1000):
        t0 = time.perf_counter()
        _ = price_prepared_batch(prep_1, y_1)
        fast_1_times.append(time.perf_counter() - t0)

    # 2. Batch throughput (1k, 10k, 100k, 1M) on vectorized hot path
    batch_metrics: list[dict[str, object]] = []
    for n in (1_000, 10_000, 100_000, 1_000_000):
        # Build prepared tensor by tiling a 1k template for 100k/1M to isolate hot-path throughput
        # while also measuring full prepare+price at 1k and 10k.
        if n <= 10_000:
            bonds, yields = _make_template_bonds(n)
            t_prep0 = time.perf_counter()
            prep = prepare_batch(bonds, settlement_date=s_date)
            t_prep = time.perf_counter() - t_prep0
        else:
            bonds_1k, _ = _make_template_bonds(1_000)
            prep_1k = prepare_batch(bonds_1k, settlement_date=s_date)
            reps = n // 1_000
            from bond_engine.batch import PreparedBatch

            prep = PreparedBatch(
                isins=prep_1k.isins * reps,
                times=np.tile(prep_1k.times, (reps, 1)),
                flows=np.tile(prep_1k.flows, (reps, 1)),
                mask=np.tile(prep_1k.mask, (reps, 1)),
                accrued=np.tile(prep_1k.accrued, reps),
                freq=np.tile(prep_1k.freq, reps),
            )
            yields = np.random.default_rng(42).uniform(0.05, 0.11, size=n)
            t_prep = 0.0

        tracemalloc.start()
        t0 = time.perf_counter()
        _ = price_prepared_batch(prep, yields)
        t_hot = time.perf_counter() - t0
        _, peak_bytes = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        batch_metrics.append({
            "n_bonds": n,
            "prepare_sec": round(t_prep, 4),
            "hot_path_sec": round(t_hot, 5),
            "hot_throughput_bonds_per_sec": round(n / t_hot, 1),
            "peak_traced_mb": round(peak_bytes / (1024 * 1024), 2),
        })

    # 3. Decimal reference vs fast-path speedup at 1,000 bonds
    bonds_1k, yields_1k = _make_template_bonds(1_000)
    t0 = time.perf_counter()
    for i in range(1_000):
        _ = price_from_yield(bonds_1k[i], str(yields_1k[i]), settlement_date=s_date)
    t_dec_1k = time.perf_counter() - t0
    prep_1k = prepare_batch(bonds_1k, settlement_date=s_date)
    t0 = time.perf_counter()
    _ = price_prepared_batch(prep_1k, yields_1k)
    t_fast_1k = time.perf_counter() - t0
    speedup = round(t_dec_1k / t_fast_1k, 1)

    # 4. Core scaling on 50k bonds end-to-end (prepare + price)
    bonds_50k, yields_50k = _make_template_bonds(50_000)
    max_cores = os.cpu_count() or 1
    core_counts = [c for c in (1, 2, 4) if c <= max_cores]
    scaling: list[dict[str, object]] = []
    for w in core_counts:
        t0 = time.perf_counter()
        _ = price_batch(bonds_50k, yields_50k, settlement_date=s_date, workers=w)
        dt = time.perf_counter() - t0
        scaling.append({
            "workers": w,
            "n_bonds": 50_000,
            "elapsed_sec": round(dt, 4),
            "throughput_bonds_per_sec": round(50_000 / dt, 1),
        })

    report: dict[str, object] = {
        "environment": {
            "platform": platform.platform(),
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pydantic": pydantic.__version__,
            "cpu_count": max_cores,
            "ram_gb": round(psutil.virtual_memory().total / (1024**3), 2),
            "seed": 42,
        },
        "single_bond_latency": {
            "decimal_price_from_yield": _percentiles_us(dec_price_times),
            "decimal_yield_from_price": _percentiles_us(dec_yield_times),
            "numpy_fast_path_1bond": _percentiles_us(fast_1_times),
        },
        "batch_throughput": batch_metrics,
        "speedup_1k_bonds": {
            "decimal_sec": round(t_dec_1k, 4),
            "numpy_hot_sec": round(t_fast_1k, 6),
            "speedup_factor": speedup,
        },
        "core_scaling_50k_e2e": scaling,
    }

    (out_dir / "benchmarks.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=Path, default=Path("out"))
    args = parser.parse_args()
    run_benchmarks(args.out_dir)
