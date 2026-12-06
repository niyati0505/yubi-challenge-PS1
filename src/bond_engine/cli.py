"""CLI entrypoint for end-to-end demo (`make run`) and API server."""

from __future__ import annotations

import argparse
import csv
from datetime import date
from decimal import Decimal
import json
import logging
from pathlib import Path
import time

import numpy as np

from bond_engine.batch import price_batch
from bond_engine.curves import CurveMethod, YieldCurve, g_spread, z_spread
from bond_engine.elasticity import estimate_elasticity, generate_synthetic_demand
from bond_engine.pricer import callable_yields, price_from_yield, yield_from_price
from bond_engine.schedule import generate_schedule
from bond_engine.term_sheet import BondTermSheet, CallPutEvent, StepUpEvent
from bond_engine.types import (
    BusinessDayConvention,
    CouponType,
    DayCountConvention,
    OptionType,
    PaymentFrequency,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s %(message)s",
)
logger = logging.getLogger("bond_engine.cli")


def _sample_portfolio() -> list[BondTermSheet]:
    return [
        BondTermSheet(
            isin="IN0020230085",
            face_value=Decimal("100"),
            issue_date=date(2023, 8, 14),
            maturity_date=date(2028, 8, 14),
            coupon_type=CouponType.FIXED,
            coupon_rate=Decimal("0.0718"),
            frequency=PaymentFrequency.SEMI_ANNUAL,
            day_count=DayCountConvention.US_30_360,
            business_day_convention=BusinessDayConvention.MODIFIED_FOLLOWING,
            holiday_calendar="INDIA_RBI_NSE",
            settlement_lag=1,
        ),
        BondTermSheet(
            isin="INE001A07SW4",
            face_value=Decimal("100000"),
            issue_date=date(2024, 1, 15),
            maturity_date=date(2027, 1, 15),
            coupon_type=CouponType.FIXED,
            coupon_rate=Decimal("0.0785"),
            frequency=PaymentFrequency.ANNUAL,
            day_count=DayCountConvention.ACT_365F,
            business_day_convention=BusinessDayConvention.MODIFIED_FOLLOWING,
            holiday_calendar="INDIA_RBI_NSE",
            settlement_lag=1,
        ),
        BondTermSheet(
            isin="INE134E08LL1",
            face_value=Decimal("1000"),
            issue_date=date(2024, 3, 1),
            maturity_date=date(2031, 3, 1),
            coupon_type=CouponType.STEP_UP,
            coupon_rate=Decimal("0.0740"),
            step_up_schedule=(
                StepUpEvent(effective_date=date(2027, 3, 1), coupon_rate=Decimal("0.0810")),
            ),
            frequency=PaymentFrequency.SEMI_ANNUAL,
            day_count=DayCountConvention.ACT_365F,
            call_schedule=(
                CallPutEvent(
                    option_type=OptionType.CALL,
                    exercise_date=date(2029, 3, 1),
                    price=Decimal("100.50"),
                ),
            ),
        ),
        BondTermSheet(
            isin="INE020B08CZ9",
            face_value=Decimal("1000"),
            issue_date=date(2024, 2, 1),
            maturity_date=date(2026, 2, 1),
            coupon_type=CouponType.ZERO,
            coupon_rate=Decimal("0"),
            frequency=PaymentFrequency.AT_MATURITY,
            day_count=DayCountConvention.ACT_365F,
        ),
    ]


def run_demo(out_dir: Path) -> None:
    """Run deterministic end-to-end demo and write outputs to `out_dir`."""
    out_dir.mkdir(parents=True, exist_ok=True)
    val_date = date(2025, 4, 15)
    portfolio = _sample_portfolio()

    curve = YieldCurve(
        [
            (0.5, 0.0645),
            (1.0, 0.0662),
            (2.0, 0.0680),
            (3.0, 0.0692),
            (5.0, 0.0708),
            (7.0, 0.0718),
            (10.0, 0.0725),
        ],
        method=CurveMethod.LOG_LINEAR_DF,
    )

    sample_yields = [Decimal("0.0705"), Decimal("0.0765"), Decimal("0.0775"), Decimal("0.0695")]
    pricing_rows = []

    for ts, y in zip(portfolio, sample_yields):
        res = price_from_yield(ts, y, valuation_date=val_date)
        ytm_back = yield_from_price(ts, res.clean_price, is_clean=True, valuation_date=val_date)
        z_spr = z_spread(ts, res.clean_price, curve, valuation_date=val_date)
        g_spr = g_spread(ts, res.clean_price, curve, valuation_date=val_date)
        cy = callable_yields(ts, res.clean_price, valuation_date=val_date)
        pricing_rows.append(
            {
                "isin": res.isin,
                "settlement_date": res.settlement_date.isoformat(),
                "ytm": float(res.yield_to_maturity),
                "round_trip_ytm_err": float(abs(ytm_back - y)),
                "clean_price": float(res.clean_price),
                "dirty_price": float(res.dirty_price),
                "accrued_interest": float(res.accrued_interest),
                "modified_duration": float(res.modified_duration),
                "convexity": float(res.convexity),
                "dv01": float(res.dv01),
                "g_spread_bps": float(g_spr * Decimal(10000)),
                "z_spread_bps": float(z_spr * Decimal(10000)),
                "ytw": float(cy.ytw),
            }
        )

    (out_dir / "pricing_summary.json").write_text(
        json.dumps(pricing_rows, indent=2), encoding="utf-8"
    )

    # Export full schedule for primary G-Sec
    sched = generate_schedule(portfolio[0])
    with (out_dir / "sample_schedule.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow([
            "period",
            "accrual_start",
            "accrual_end",
            "payment_date",
            "year_fraction",
            "coupon_rate",
            "coupon_amount",
            "principal_amount",
            "total_cash_flow",
            "outstanding_notional",
        ])
        for r in sched:
            writer.writerow([
                r.period_index,
                r.accrual_start.isoformat(),
                r.accrual_end.isoformat(),
                r.payment_date.isoformat(),
                str(r.year_fraction),
                str(r.coupon_rate),
                str(r.coupon_amount),
                str(r.principal_amount),
                str(r.total_cash_flow),
                str(r.outstanding_notional),
            ])

    # Elasticity demo on primary-market synthetic book-building data
    demand_obs = generate_synthetic_demand(
        known_elasticity=-1.85, base_price=100.0, n_points=25, seed=42
    )
    elast_rep = estimate_elasticity(demand_obs, current_price=100.0)
    (out_dir / "elasticity_report.json").write_text(
        json.dumps(elast_rep.__dict__, indent=2), encoding="utf-8"
    )

    # Batch 10,000-bond throughput demo
    n_batch = 10_000
    batch_bonds = [portfolio[i % 2] for i in range(n_batch)]
    batch_yields = np.full((n_batch,), 0.0725, dtype=np.float64)
    t0 = time.perf_counter()
    b_res = price_batch(batch_bonds, batch_yields, valuation_date=val_date)
    dt = time.perf_counter() - t0
    elapsed_sec = round(dt, 6)
    throughput = round(n_batch / dt, 1)
    out_hash = b_res.output_hash()
    batch_summary = {
        "n_bonds": n_batch,
        "elapsed_sec": elapsed_sec,
        "throughput_bonds_per_sec": throughput,
        "output_hash": out_hash,
    }
    (out_dir / "batch_summary.json").write_text(
        json.dumps(batch_summary, indent=2), encoding="utf-8"
    )

    print("=== Yubi High-Precision Bond Pricing Engine (Demo Summary) ===")
    for row in pricing_rows:
        print(
            f"  {row['isin']}: clean={row['clean_price']:.6f}, dirty={row['dirty_price']:.6f}, "
            f"modDur={row['modified_duration']:.4f}, Z-spr={row['z_spread_bps']:.2f}bps, "
            f"rtErr={row['round_trip_ytm_err']:.2e}"
        )
    print(
        f"Elasticity: status={elast_rep.status}, eps={elast_rep.elasticity:.4f} "
        f"[{elast_rep.ci_low:.4f}, {elast_rep.ci_high:.4f}], regime={elast_rep.regime}, "
        f"P_rev_max={elast_rep.revenue_maximizing_price:.2f}"
    )
    print(
        f"Batch ({n_batch:,} bonds): {elapsed_sec}s "
        f"({throughput:,.0f} bonds/sec), hash={out_hash[:16]}..."
    )
    print(f"Outputs written to: {out_dir.resolve()}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Bond Pricing Engine CLI")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_demo = sub.add_parser("demo", help="Run end-to-end sample demo")
    p_demo.add_argument("--out-dir", type=Path, default=Path("out"))

    p_serve = sub.add_parser("serve", help="Start FastAPI server")
    p_serve.add_argument("--host", default="0.0.0.0")
    p_serve.add_argument("--port", type=int, default=8000)

    args = parser.parse_args()
    if args.cmd == "demo":
        run_demo(args.out_dir)
    elif args.cmd == "serve":
        import uvicorn

        uvicorn.run("bond_engine.api:app", host=args.host, port=args.port)


if __name__ == "__main__":
    main()
