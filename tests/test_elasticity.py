"""Tests for price elasticity of demand, yield-space conversion, revenue max, and guardrails."""

from datetime import date
from decimal import Decimal

import pytest

from bond_engine.elasticity import (
    DemandObservation,
    convert_yield_demand_to_price,
    estimate_elasticity,
    generate_synthetic_demand,
)
from bond_engine.term_sheet import BondTermSheet
from bond_engine.types import DayCountConvention, PaymentFrequency


def test_recover_known_elasticity_within_ci() -> None:
    known_eps = -2.25
    obs = generate_synthetic_demand(
        known_elasticity=known_eps,
        base_price=100.0,
        n_points=30,
        noise_std=0.01,
        seed=42,
    )
    rep = estimate_elasticity(obs, current_price=100.0)
    assert rep.status == "ok"
    assert rep.elasticity is not None
    assert rep.ci_low is not None and rep.ci_high is not None
    assert rep.ci_low <= known_eps <= rep.ci_high
    assert abs(rep.elasticity - known_eps) < 0.15
    assert rep.regime == "elastic"
    assert rep.arc_elasticity is not None and abs(rep.arc_elasticity - known_eps) < 0.25
    assert rep.revenue_maximizing_price is not None
    assert rep.elasticity_at_rev_max == pytest.approx(-1.0, abs=1e-12)


def test_yield_to_price_demand_conversion() -> None:
    ts = BondTermSheet(
        isin="INE001A01036",
        face_value=Decimal("100"),
        issue_date=date(2024, 1, 15),
        maturity_date=date(2029, 1, 15),
        coupon_rate=Decimal("0.075"),
        frequency=PaymentFrequency.SEMI_ANNUAL,
        day_count=DayCountConvention.ACT_365F,
    )
    # Higher yield -> lower price -> higher quantity demanded => downward sloping in price space
    yield_obs = [
        DemandObservation(value=0.065 + i * 0.002, quantity=500_000.0 + i * 120_000.0)
        for i in range(10)
    ]
    price_obs = convert_yield_demand_to_price(yield_obs, ts, settlement_date=date(2024, 7, 15))
    rep = estimate_elasticity(price_obs)
    assert rep.status == "ok"
    assert rep.elasticity is not None and rep.elasticity < 0.0


def test_guardrails_for_degenerate_data() -> None:
    # Insufficient data
    rep_short = estimate_elasticity([DemandObservation(100.0, 100.0), DemandObservation(101.0, 90.0)])
    assert rep_short.status == "unreliable"
    assert rep_short.elasticity is None

    # Zero quantity
    rep_zero = estimate_elasticity([
        DemandObservation(98.0, 1000.0),
        DemandObservation(99.0, 0.0),
        DemandObservation(100.0, 800.0),
        DemandObservation(101.0, 700.0),
    ])
    assert rep_zero.status == "unreliable"

    # Non-monotonic / upward sloping demand
    rep_up = estimate_elasticity([
        DemandObservation(98.0, 500.0),
        DemandObservation(99.0, 600.0),
        DemandObservation(100.0, 750.0),
        DemandObservation(101.0, 900.0),
        DemandObservation(102.0, 1100.0),
    ])
    assert rep_up.status == "unreliable"
    assert any("upward-sloping" in r or "non-negative" in r for r in rep_up.reasons)
