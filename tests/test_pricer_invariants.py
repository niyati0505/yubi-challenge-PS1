"""Invariant and property-based tests for the Decimal reference pricer."""

from datetime import date, timedelta
from decimal import Decimal

from hypothesis import given, settings, strategies as st
import pytest

from bond_engine.pricer import (
    callable_yields,
    price_from_yield,
    yield_from_price,
)
from bond_engine.schedule import generate_schedule
from bond_engine.term_sheet import BondTermSheet, CallPutEvent
from bond_engine.types import (
    BusinessDayConvention,
    CouponType,
    DayCountConvention,
    OptionType,
    PaymentFrequency,
    PricingError,
)


def _sample_bullet(
    *,
    issue: date = date(2024, 1, 15),
    maturity: date = date(2029, 1, 15),
    coupon_rate: Decimal = Decimal("0.075"),
    freq: PaymentFrequency = PaymentFrequency.SEMI_ANNUAL,
    day_count: DayCountConvention = DayCountConvention.US_30_360,
    ex_coupon_days: int = 0,
) -> BondTermSheet:
    return BondTermSheet(
        isin="IN0020240019",
        face_value=Decimal("1000"),
        issue_date=issue,
        maturity_date=maturity,
        coupon_type=CouponType.FIXED if coupon_rate > 0 else CouponType.ZERO,
        coupon_rate=coupon_rate,
        frequency=freq,
        day_count=day_count,
        business_day_convention=BusinessDayConvention.MODIFIED_FOLLOWING,
        holiday_calendar="INDIA_RBI_NSE",
        ex_coupon_days=ex_coupon_days,
    )


@settings(max_examples=40, deadline=None)
@given(
    years=st.integers(min_value=1, max_value=20),
    coupon_bps=st.integers(min_value=0, max_value=1500),
    ytm_bps=st.integers(min_value=-200, max_value=2500),
    freq=st.sampled_from([PaymentFrequency.ANNUAL, PaymentFrequency.SEMI_ANNUAL, PaymentFrequency.QUARTERLY]),
    day_count=st.sampled_from([DayCountConvention.US_30_360, DayCountConvention.ACT_365F, DayCountConvention.ACT_ACT_ICMA]),
    offset_days=st.integers(min_value=0, max_value=180),
)
def test_hypothesis_round_trip_price_yield(
    years: int,
    coupon_bps: int,
    ytm_bps: int,
    freq: PaymentFrequency,
    day_count: DayCountConvention,
    offset_days: int,
) -> None:
    issue = date(2024, 1, 15)
    maturity = date(2024 + years, 1, 15)
    coupon = Decimal(coupon_bps) / Decimal(10000)
    ytm = Decimal(ytm_bps) / Decimal(10000)
    ts = _sample_bullet(
        issue=issue,
        maturity=maturity,
        coupon_rate=coupon,
        freq=freq,
        day_count=day_count,
    )
    s_date = min(issue + timedelta(days=offset_days), maturity - timedelta(days=1))
    res = price_from_yield(ts, ytm, settlement_date=s_date)
    solved_y = yield_from_price(ts, res.clean_price, is_clean=True, settlement_date=s_date)
    assert abs(solved_y - ytm) < Decimal("1e-9")

    res_back = price_from_yield(ts, solved_y, settlement_date=s_date)
    assert abs(res_back.clean_price - res.clean_price) < Decimal("1e-8")


def test_par_pricing_on_coupon_date() -> None:
    for conv in (DayCountConvention.US_30_360, DayCountConvention.ACT_ACT_ICMA):
        ts = _sample_bullet(
            coupon_rate=Decimal("0.08"),
            freq=PaymentFrequency.SEMI_ANNUAL,
            day_count=conv,
        )
        sched = generate_schedule(ts)
        coupon_date = sched[2].accrual_start
        res = price_from_yield(ts, Decimal("0.08"), settlement_date=coupon_date)
        assert res.accrued_interest == Decimal(0)
        assert abs(res.clean_price - Decimal("100")) < Decimal("1e-12")
        assert abs(res.dirty_price - Decimal("100")) < Decimal("1e-12")


def test_zero_coupon_closed_form_exact() -> None:
    ts = _sample_bullet(
        issue=date(2024, 1, 1),
        maturity=date(2029, 1, 1),
        coupon_rate=Decimal("0"),
        freq=PaymentFrequency.AT_MATURITY,
        day_count=DayCountConvention.ACT_365F,
    )
    y = Decimal("0.0725")
    s_date = date(2025, 1, 1)
    res = price_from_yield(ts, y, settlement_date=s_date, compounding_freq=2)
    t = Decimal((date(2029, 1, 1) - s_date).days) / Decimal(365)
    expected = Decimal("100") / ((Decimal(1) + y / Decimal(2)) ** (Decimal(2) * t))
    assert abs(res.dirty_price - expected) < Decimal("1e-12")
    assert res.accrued_interest == Decimal(0)
    assert res.clean_price == res.dirty_price


def test_dirty_equals_clean_plus_accrued_and_ex_coupon() -> None:
    ts = _sample_bullet(ex_coupon_days=7)
    sched = generate_schedule(ts)
    # Normal cum-coupon mid-period
    cum_date = sched[0].accrual_start + timedelta(days=45)
    res_cum = price_from_yield(ts, Decimal("0.075"), settlement_date=cum_date)
    assert not res_cum.is_ex_coupon
    assert res_cum.accrued_interest > Decimal(0)
    assert abs(res_cum.dirty_price - (res_cum.clean_price + res_cum.accrued_interest)) < Decimal("1e-12")

    # Ex-coupon period: 3 days before accrual_end
    ex_date = sched[0].accrual_end - timedelta(days=3)
    res_ex = price_from_yield(ts, Decimal("0.075"), settlement_date=ex_date)
    assert res_ex.is_ex_coupon
    assert res_ex.accrued_interest < Decimal(0)
    assert abs(res_ex.dirty_price - (res_ex.clean_price + res_ex.accrued_interest)) < Decimal("1e-12")


def test_monotonicity_and_convexity() -> None:
    ts = _sample_bullet()
    yields = [Decimal("-0.01"), Decimal("0.0"), Decimal("0.04"), Decimal("0.08"), Decimal("0.15")]
    prices = [price_from_yield(ts, y, settlement_date=date(2024, 6, 1)) for y in yields]
    for i in range(len(prices) - 1):
        assert prices[i].dirty_price > prices[i + 1].dirty_price
        assert prices[i].convexity >= Decimal(0)
    assert prices[-1].convexity >= Decimal(0)


def test_pull_to_par() -> None:
    ts = _sample_bullet(coupon_rate=Decimal("0.08"), day_count=DayCountConvention.ACT_365F)
    # Discount bond (ytm = 10% > 8%) approaching maturity
    p_far = price_from_yield(ts, Decimal("0.10"), settlement_date=date(2024, 2, 1)).clean_price
    p_near = price_from_yield(ts, Decimal("0.10"), settlement_date=date(2028, 12, 15)).clean_price
    p_1d = price_from_yield(ts, Decimal("0.10"), settlement_date=date(2029, 1, 14)).clean_price
    assert p_far < p_near < p_1d < Decimal("100")
    assert abs(p_1d - Decimal("100")) < Decimal("0.05")


def test_duration_convexity_finite_difference() -> None:
    ts = _sample_bullet()
    s_date = date(2025, 3, 10)
    y = Decimal("0.075")
    dy = Decimal("0.0001")  # 1 bp

    p0 = price_from_yield(ts, y, settlement_date=s_date)
    p_up = price_from_yield(ts, y + dy, settlement_date=s_date)
    p_dn = price_from_yield(ts, y - dy, settlement_date=s_date)

    fd_mod_dur = -(p_up.dirty_price - p_dn.dirty_price) / (Decimal(2) * dy * p0.dirty_price)
    fd_conv = (p_up.dirty_price - Decimal(2) * p0.dirty_price + p_dn.dirty_price) / (
        dy * dy * p0.dirty_price
    )
    assert abs(p0.modified_duration - fd_mod_dur) < Decimal("1e-5")
    assert abs(p0.convexity - fd_conv) < Decimal("1e-2")


def test_callable_ytc_ytp_ytw() -> None:
    ts = BondTermSheet(
        isin="IN_CALL_01",
        face_value=Decimal("100"),
        issue_date=date(2024, 1, 15),
        maturity_date=date(2029, 1, 15),
        coupon_rate=Decimal("0.08"),
        frequency=PaymentFrequency.SEMI_ANNUAL,
        day_count=DayCountConvention.US_30_360,
        call_schedule=(
            CallPutEvent(option_type=OptionType.CALL, exercise_date=date(2026, 1, 15), price=Decimal("101")),
        ),
        put_schedule=(
            CallPutEvent(option_type=OptionType.PUT, exercise_date=date(2027, 1, 15), price=Decimal("99")),
        ),
    )
    # Trading at premium (104): issuer likely to call -> YTC < YTM
    res = callable_yields(ts, Decimal("104"), settlement_date=date(2024, 1, 15))
    assert res.ytc is not None and res.ytp is not None
    assert res.ytc < res.ytm
    assert res.ytw == res.ytc


def test_edge_cases_rejections() -> None:
    ts = _sample_bullet()
    # Settlement on or after maturity
    with pytest.raises(PricingError):
        price_from_yield(ts, Decimal("0.07"), settlement_date=ts.maturity_date)
    with pytest.raises(PricingError):
        price_from_yield(ts, Decimal("0.07"), settlement_date=ts.maturity_date + timedelta(days=1))
    # NaN / Inf yield
    with pytest.raises(PricingError):
        price_from_yield(ts, float("nan"), settlement_date=date(2024, 6, 1))
    with pytest.raises(PricingError):
        price_from_yield(ts, float("inf"), settlement_date=date(2024, 6, 1))
    # Negative price
    with pytest.raises(PricingError):
        yield_from_price(ts, Decimal("-10"), settlement_date=date(2024, 6, 1))
