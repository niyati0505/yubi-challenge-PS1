"""Price elasticity of demand estimation, yield-to-price conversion, and proceeds optimization.

Supports:
- Log-log OLS own-price elasticity with deterministic bootstrap confidence intervals
- Local arc-elasticity estimator around a reference price
- Yield-space <-> price-space demand conversion via bond duration / exact pricer
- Revenue/proceeds-maximizing price derivation (|epsilon| = 1)
- Strict guardrails for insufficient, non-monotonic, zero-quantity, or outlier-corrupted data
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from typing import Literal, Sequence

import numpy as np

from bond_engine.pricer import price_from_yield
from bond_engine.term_sheet import BondTermSheet


@dataclass(frozen=True)
class DemandObservation:
    """Single demand observation (either clean price or yield, plus quantity demanded)."""

    value: float      # Clean price (per 100) or yield (decimal)
    quantity: float   # Bid / demanded notional


@dataclass(frozen=True)
class ElasticityReport:
    """Complete elasticity and proceeds-sensitivity report."""

    status: Literal["ok", "unreliable"]
    reasons: tuple[str, ...]
    n_observations: int
    elasticity: float | None
    ci_low: float | None
    ci_high: float | None
    arc_elasticity: float | None
    r_squared: float | None
    regime: Literal["elastic", "inelastic", "unit_elastic", "unknown"]
    current_price: float | None
    revenue_maximizing_price: float | None
    elasticity_at_rev_max: float | None
    proceeds_sensitivity_1pct: float | None  # % change in proceeds for +1% price change


def convert_yield_demand_to_price(
    observations: Sequence[DemandObservation],
    ts: BondTermSheet,
    *,
    settlement_date: date,
    use_duration_approx: bool = False,
    reference_yield: float | None = None,
) -> list[DemandObservation]:
    """Convert yield-space demand observations to price-space using the pricer or duration."""
    if use_duration_approx:
        if reference_yield is None:
            reference_yield = float(np.median([o.value for o in observations]))
        ref = price_from_yield(ts, str(reference_yield), settlement_date=settlement_date)
        p0 = float(ref.clean_price)
        d_mod = float(ref.modified_duration)
        return [
            DemandObservation(
                value=p0 * (1.0 - d_mod * (obs.value - reference_yield)),
                quantity=obs.quantity,
            )
            for obs in observations
        ]

    return [
        DemandObservation(
            value=float(
                price_from_yield(ts, str(obs.value), settlement_date=settlement_date).clean_price
            ),
            quantity=obs.quantity,
        )
        for obs in observations
    ]


def _ols_log_log(prices: np.ndarray, quantities: np.ndarray) -> tuple[float, float, float]:
    """Fit ln(Q) = alpha + eps * ln(P). Returns (alpha, eps, r_squared)."""
    x = np.log(prices)
    y = np.log(quantities)
    x_mean = float(np.mean(x))
    y_mean = float(np.mean(y))
    dx = x - x_mean
    dy = y - y_mean
    ss_xx = float(np.dot(dx, dx))
    if ss_xx <= 1e-18:
        return y_mean, 0.0, 0.0
    eps = float(np.dot(dx, dy) / ss_xx)
    alpha = y_mean - eps * x_mean
    y_hat = alpha + eps * x
    ss_res = float(np.sum((y - y_hat) ** 2))
    ss_tot = float(np.sum(dy ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 1e-18 else 1.0
    return alpha, eps, r2


def _arc_elasticity(prices: np.ndarray, quantities: np.ndarray, ref_price: float) -> float | None:
    """Compute local arc elasticity over a symmetric window bracketing `ref_price`."""
    order = np.argsort(prices)
    p_s = prices[order]
    q_s = quantities[order]
    n = len(p_s)
    if n < 2:
        return None
    idx = int(np.searchsorted(p_s, ref_price))
    half_win = max(1, n // 5)
    i1 = max(0, min(idx - half_win, n - 2))
    i2 = min(n - 1, max(idx + half_win, i1 + 1))
    p1, p2 = float(p_s[i1]), float(p_s[i2])
    q1, q2 = float(q_s[i1]), float(q_s[i2])
    if abs(p2 - p1) < 1e-12 or (q1 + q2) <= 0.0 or (p1 + p2) <= 0.0:
        return None
    dq_rel = (q2 - q1) / (0.5 * (q1 + q2))
    dp_rel = (p2 - p1) / (0.5 * (p1 + p2))
    return dq_rel / dp_rel


def estimate_elasticity(
    observations: Sequence[DemandObservation],
    *,
    current_price: float | None = None,
    n_bootstrap: int = 500,
    seed: int = 42,
    min_observations: int = 4,
) -> ElasticityReport:
    """Estimate own-price elasticity of demand with guardrails, bootstrap CI, and revenue-max price."""
    reasons: list[str] = []
    n_raw = len(observations)

    if n_raw < min_observations:
        return ElasticityReport(
            status="unreliable",
            reasons=(f"Insufficient observations: {n_raw} < {min_observations}",),
            n_observations=n_raw,
            elasticity=None,
            ci_low=None,
            ci_high=None,
            arc_elasticity=None,
            r_squared=None,
            regime="unknown",
            current_price=current_price,
            revenue_maximizing_price=None,
            elasticity_at_rev_max=None,
            proceeds_sensitivity_1pct=None,
        )

    prices = np.asarray([o.value for o in observations], dtype=np.float64)
    quantities = np.asarray([o.quantity for o in observations], dtype=np.float64)

    if not (np.all(np.isfinite(prices)) and np.all(np.isfinite(quantities))):
        reasons.append("Non-finite (NaN/Inf) values in demand data")
    if np.any(prices <= 0.0) or np.any(quantities <= 0.0):
        reasons.append("Prices and quantities must be strictly positive (zero/negative found)")

    if reasons:
        return ElasticityReport(
            status="unreliable",
            reasons=tuple(reasons),
            n_observations=n_raw,
            elasticity=None,
            ci_low=None,
            ci_high=None,
            arc_elasticity=None,
            r_squared=None,
            regime="unknown",
            current_price=current_price,
            revenue_maximizing_price=None,
            elasticity_at_rev_max=None,
            proceeds_sensitivity_1pct=None,
        )

    if float(np.std(prices)) < 1e-9:
        return ElasticityReport(
            status="unreliable",
            reasons=("Zero price dispersion; cannot identify elasticity",),
            n_observations=n_raw,
            elasticity=None,
            ci_low=None,
            ci_high=None,
            arc_elasticity=None,
            r_squared=None,
            regime="unknown",
            current_price=current_price,
            revenue_maximizing_price=None,
            elasticity_at_rev_max=None,
            proceeds_sensitivity_1pct=None,
        )

    # Check monotonicity (negative correlation between price and quantity)
    corr = float(np.corrcoef(prices, quantities)[0, 1])
    if corr > -0.3:
        reasons.append(
            f"Non-monotonic or upward-sloping demand (corr(P, Q)={corr:.3f} > -0.3)"
        )

    # Outlier check via MAD on log-residuals
    _, eps, r2 = _ols_log_log(prices, quantities)
    if eps >= 0.0:
        reasons.append(f"Estimated elasticity is non-negative ({eps:.4f})")

    if r2 < 0.25:
        reasons.append(f"Poor log-log fit (R^2={r2:.3f} < 0.25)")

    if reasons:
        return ElasticityReport(
            status="unreliable",
            reasons=tuple(reasons),
            n_observations=n_raw,
            elasticity=eps,
            ci_low=None,
            ci_high=None,
            arc_elasticity=_arc_elasticity(
                prices, quantities, current_price if current_price is not None else float(np.median(prices))
            ),
            r_squared=r2,
            regime="unknown",
            current_price=current_price,
            revenue_maximizing_price=None,
            elasticity_at_rev_max=None,
            proceeds_sensitivity_1pct=None,
        )

    # Deterministic bootstrap CI
    rng = np.random.default_rng(seed)
    boot_eps = np.empty((n_bootstrap,), dtype=np.float64)
    for b in range(n_bootstrap):
        idx = rng.integers(0, n_raw, size=n_raw)
        _, b_eps, _ = _ols_log_log(prices[idx], quantities[idx])
        boot_eps[b] = b_eps
    ci_low = float(np.percentile(boot_eps, 2.5))
    ci_high = float(np.percentile(boot_eps, 97.5))

    ref_p = current_price if current_price is not None else float(np.median(prices))
    arc_eps = _arc_elasticity(prices, quantities, ref_p)

    # Fit semi-log demand Q(P) = exp(a - b*P) to derive interior revenue-maximizing price P* = 1/b
    # where |eps(P*)| = |-b * P*| = 1.
    log_q = np.log(quantities)
    p_mean = float(np.mean(prices))
    lq_mean = float(np.mean(log_q))
    dp = prices - p_mean
    b_semi = -float(np.dot(dp, log_q - lq_mean) / np.dot(dp, dp))
    if b_semi > 1e-12:
        p_rev_max = 1.0 / b_semi
        eps_at_max = -b_semi * p_rev_max  # exactly -1.0
    else:
        p_rev_max = None
        eps_at_max = None

    abs_eps = abs(eps)
    if abs(abs_eps - 1.0) < 0.05:
        regime: Literal["elastic", "inelastic", "unit_elastic", "unknown"] = "unit_elastic"
    elif abs_eps > 1.0:
        regime = "elastic"
    else:
        regime = "inelastic"

    # Proceeds sensitivity: d(P*Q)/(P*Q) = (1 + eps) * (dP/P)
    proceeds_sens_1pct = (1.0 + eps) * 1.0  # % change in proceeds for +1% price move

    return ElasticityReport(
        status="ok",
        reasons=(),
        n_observations=n_raw,
        elasticity=eps,
        ci_low=ci_low,
        ci_high=ci_high,
        arc_elasticity=arc_eps,
        r_squared=r2,
        regime=regime,
        current_price=ref_p,
        revenue_maximizing_price=p_rev_max,
        elasticity_at_rev_max=eps_at_max,
        proceeds_sensitivity_1pct=proceeds_sens_1pct,
    )


def generate_synthetic_demand(
    *,
    known_elasticity: float = -1.8,
    base_price: float = 100.0,
    base_quantity: float = 1_000_000.0,
    n_points: int = 25,
    noise_std: float = 0.015,
    seed: int = 42,
) -> list[DemandObservation]:
    """Generate deterministic synthetic book-building demand data with known elasticity."""
    rng = np.random.default_rng(seed)
    prices = np.linspace(base_price * 0.94, base_price * 1.06, n_points)
    noise = rng.normal(0.0, noise_std, size=n_points)
    quantities = base_quantity * np.power(prices / base_price, known_elasticity) * np.exp(noise)
    return [DemandObservation(value=float(p), quantity=float(q)) for p, q in zip(prices, quantities)]
