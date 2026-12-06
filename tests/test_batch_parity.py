"""Parity (10,000+ bonds < 1e-9), determinism, and edge-case tests for batch engine."""

from datetime import date
from decimal import Decimal
import random

import numpy as np
import pytest

from bond_engine.batch import prepare_batch, price_batch, price_prepared_batch
from bond_engine.curves import CurveMethod, YieldCurve, price_from_curve
from bond_engine.pricer import price_from_yield
from bond_engine.term_sheet import BondTermSheet
from bond_engine.types import (
    CouponType,
    DayCountConvention,
    InvalidMarketDataError,
    PaymentFrequency,
    PricingError,
)


def _generate_random_bonds(n: int, seed: int = 42) -> tuple[list[BondTermSheet], np.ndarray]:
    rng = random.Random(seed)
    freqs = [
        PaymentFrequency.ANNUAL,
        PaymentFrequency.SEMI_ANNUAL,
        PaymentFrequency.QUARTERLY,
    ]
    dcs = [
        DayCountConvention.ACT_365F,
        DayCountConvention.US_30_360,
        DayCountConvention.ACT_ACT_ICMA,
    ]
    bonds: list[BondTermSheet] = []
    yields = np.empty((n,), dtype=np.float64)

    for i in range(n):
        years = rng.randint(2, 15)
        issue = date(2023, rng.randint(1, 12), rng.randint(1, 28))
        maturity = date(issue.year + years, issue.month, issue.day)
        is_zero = rng.random() < 0.1
        rate = Decimal(0) if is_zero else Decimal(rng.randint(200, 1200)) / Decimal(10000)
        freq = PaymentFrequency.AT_MATURITY if is_zero else rng.choice(freqs)
        dc = rng.choice(dcs)
        bonds.append(
            BondTermSheet(
                isin=f"INE{i:09d}",
                face_value=Decimal(rng.choice(["100", "1000", "10000"])),
                issue_date=issue,
                maturity_date=maturity,
                coupon_type=CouponType.ZERO if is_zero else CouponType.FIXED,
                coupon_rate=rate,
                frequency=freq,
                day_count=dc,
                holiday_calendar="INDIA_RBI_NSE",
            )
        )
        yields[i] = rng.uniform(-0.01, 0.18)
    return bonds, yields


def test_10k_bond_decimal_vs_numpy_parity() -> None:
    n = 10_000
    bonds, yields = _generate_random_bonds(n, seed=202501)
    s_date = date(2024, 6, 15)

    batch_res = price_batch(bonds, yields, settlement_date=s_date)
    assert len(batch_res.clean_prices) == n

    max_err = 0.0
    for i in range(n):
        dec_res = price_from_yield(bonds[i], str(yields[i]), settlement_date=s_date)
        err = abs(batch_res.clean_prices[i] - float(dec_res.clean_price))
        if err > max_err:
            max_err = err
        assert err < 1e-9, f"Parity failed at {i} ({bonds[i].isin}): err={err}"
    assert max_err < 1e-9


def test_determinism_and_shuffle_invariance() -> None:
    bonds, yields = _generate_random_bonds(500, seed=99)
    s_date = date(2024, 6, 15)

    res1 = price_batch(bonds, yields, settlement_date=s_date)
    res2 = price_batch(bonds, yields, settlement_date=s_date)
    assert res1.output_hash() == res2.output_hash()

    # Shuffled input order, then sort outputs back by ISIN
    idx = list(range(len(bonds)))
    random.Random(7).shuffle(idx)
    shuffled_bonds = [bonds[i] for i in idx]
    shuffled_yields = yields[idx]
    res_shuf = price_batch(shuffled_bonds, shuffled_yields, settlement_date=s_date)

    order = sorted(range(len(res_shuf.isins)), key=lambda k: res_shuf.isins[k])
    assert tuple(res_shuf.isins[k] for k in order) == res1.isins
    np.testing.assert_allclose(res_shuf.clean_prices[order], res1.clean_prices, atol=0, rtol=0)


def test_curve_batch_parity() -> None:
    bonds, _ = _generate_random_bonds(100, seed=123)
    s_date = date(2024, 6, 15)
    curve = YieldCurve(
        [(0.5, 0.065), (2.0, 0.068), (5.0, 0.071), (10.0, 0.073)],
        method=CurveMethod.LOG_LINEAR_DF,
    )
    batch_res = price_batch(bonds, curve, settlement_date=s_date)
    for i, ts in enumerate(bonds):
        ref = price_from_curve(ts, curve, settlement_date=s_date)
        assert abs(batch_res.clean_prices[i] - float(ref.clean_price)) < 1e-9


def test_empty_and_invalid_batch_inputs() -> None:
    empty_res = price_batch([], [], settlement_date=date(2024, 6, 15))
    assert len(empty_res.clean_prices) == 0

    bonds, _ = _generate_random_bonds(5, seed=1)
    prep = prepare_batch(bonds, settlement_date=date(2024, 6, 15))
    with pytest.raises(InvalidMarketDataError):
        price_prepared_batch(prep, [0.05, 0.06])
    with pytest.raises(PricingError):
        price_prepared_batch(prep, [0.05, float("nan"), 0.05, 0.05, 0.05])
