"""Tests for yield curve interpolation, Nelson-Siegel fit, malformed inputs, and G/Z-spreads."""

from datetime import date
from decimal import Decimal

import pytest

from bond_engine.curves import (
    CurveMethod,
    YieldCurve,
    g_spread,
    price_from_curve,
    z_spread,
)
from bond_engine.pricer import price_from_yield
from bond_engine.term_sheet import BondTermSheet
from bond_engine.types import DayCountConvention, InvalidMarketDataError, PaymentFrequency


def test_unsorted_missing_and_extrapolation() -> None:
    pts = [(5.0, 0.071), (0.5, 0.065), (10.0, 0.073), (2.0, 0.068)]
    c_lin = YieldCurve(pts, method=CurveMethod.LINEAR_ZERO)
    assert c_lin.tenors == (0.5, 2.0, 5.0, 10.0)
    # Flat boundary extrapolation
    assert c_lin.zero_rate(0.1) == pytest.approx(0.065)
    assert c_lin.zero_rate(20.0) == pytest.approx(0.073)
    # Midpoint linear interpolation between 2.0 and 5.0
    assert c_lin.zero_rate(3.5) == pytest.approx(0.0695)

    c_df = YieldCurve(pts, method=CurveMethod.LOG_LINEAR_DF)
    assert c_df.discount_factor(2.0) == pytest.approx(2.718281828459045 ** (-0.068 * 2.0))
    assert c_df.discount_factor(0.0) == 1.0


def test_duplicate_and_malformed_curve_inputs() -> None:
    with pytest.raises(InvalidMarketDataError):
        YieldCurve([])
    with pytest.raises(InvalidMarketDataError):
        YieldCurve([(1.0, 0.06), (1.0, 0.07)], duplicate_policy="reject")
    with pytest.raises(InvalidMarketDataError):
        YieldCurve([(-1.0, 0.06)])
    with pytest.raises(InvalidMarketDataError):
        YieldCurve([(1.0, float("nan"))])

    c_mean = YieldCurve([(1.0, 0.06), (1.0, 0.08), (2.0, 0.07)], duplicate_policy="mean")
    assert c_mean.zero_rate(1.0) == pytest.approx(0.07)


def test_nelson_siegel_fit() -> None:
    # Generate exact points from a known smooth curve
    pts = [(0.5, 0.064), (1.0, 0.066), (2.0, 0.069), (5.0, 0.072), (10.0, 0.074), (20.0, 0.075)]
    c_ns = YieldCurve(pts, method=CurveMethod.NELSON_SIEGEL)
    for t, r in pts:
        assert abs(c_ns.zero_rate(t) - r) < 1e-3


def test_curve_pricing_z_spread_and_g_spread() -> None:
    pts = [(0.5, 0.065), (1.0, 0.067), (2.0, 0.069), (5.0, 0.071), (10.0, 0.073)]
    curve = YieldCurve(pts, method=CurveMethod.LOG_LINEAR_DF)
    ts = BondTermSheet(
        isin="INE001A01036",
        face_value=Decimal("100"),
        issue_date=date(2024, 1, 15),
        maturity_date=date(2029, 1, 15),
        coupon_rate=Decimal("0.075"),
        frequency=PaymentFrequency.SEMI_ANNUAL,
        day_count=DayCountConvention.ACT_365F,
    )
    s_date = date(2024, 7, 15)
    c_res = price_from_curve(ts, curve, settlement_date=s_date)
    # Z-spread of curve-priced bond must be 0
    z0 = z_spread(ts, c_res.clean_price, curve, settlement_date=s_date)
    assert abs(z0) < Decimal("1e-9")

    # Price at a higher yield -> positive Z-spread and G-spread
    p_disc = price_from_yield(ts, Decimal("0.085"), settlement_date=s_date).clean_price
    z_pos = z_spread(ts, p_disc, curve, settlement_date=s_date)
    g_pos = g_spread(ts, p_disc, curve, settlement_date=s_date)
    assert z_pos > Decimal("0.005")
    assert g_pos > Decimal("0.005")
