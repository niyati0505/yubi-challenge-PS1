"""Yield curve construction, interpolation, Nelson-Siegel fitting, and G/Z-spread analytics."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from decimal import Decimal
from enum import Enum
import math
from typing import Sequence

import numpy as np

from bond_engine.pricer import (
    compute_accrued_and_remaining_flows,
    resolve_settlement_date,
    yield_from_price,
)
from bond_engine.term_sheet import BondTermSheet
from bond_engine.types import DECIMAL_CONTEXT, InvalidMarketDataError, PricingError


class CurveMethod(str, Enum):
    LINEAR_ZERO = "linear_zero"
    LOG_LINEAR_DF = "log_linear_df"
    NELSON_SIEGEL = "nelson_siegel"


@dataclass(frozen=True)
class CurvePoint:
    """Single benchmark yield-curve pillar (tenor in years, continuously-compounded zero rate)."""

    tenor_years: float
    zero_rate: float


@dataclass(frozen=True)
class NelsonSiegelParams:
    beta0: float
    beta1: float
    beta2: float
    tau: float


class YieldCurve:
    """Deterministic yield curve supporting linear-zero, log-linear DF, and Nelson-Siegel."""

    def __init__(
        self,
        points: Sequence[CurvePoint | tuple[float, float]],
        *,
        method: CurveMethod = CurveMethod.LINEAR_ZERO,
        duplicate_policy: str = "reject",
    ) -> None:
        if not points:
            raise InvalidMarketDataError("YieldCurve requires at least one pillar point")

        raw: list[tuple[float, float]] = []
        for pt in points:
            if isinstance(pt, CurvePoint):
                t, r = pt.tenor_years, pt.zero_rate
            else:
                t, r = float(pt[0]), float(pt[1])
            if math.isnan(t) or math.isinf(t) or math.isnan(r) or math.isinf(r):
                raise InvalidMarketDataError(f"NaN/Inf in curve point ({t}, {r})")
            if t <= 0.0:
                raise InvalidMarketDataError(f"Curve tenor must be > 0, got {t}")
            raw.append((t, r))

        # Sort deterministically by tenor
        raw.sort(key=lambda x: x[0])

        # Handle duplicate tenors explicitly
        deduped: list[tuple[float, float]] = []
        i = 0
        while i < len(raw):
            t_cur = raw[i][0]
            rates = [raw[i][1]]
            j = i + 1
            while j < len(raw) and abs(raw[j][0] - t_cur) <= 1e-12:
                rates.append(raw[j][1])
                j += 1
            if len(rates) > 1:
                if duplicate_policy == "reject":
                    # Reject conflicting duplicates; allow exact duplicates only if policy='mean'
                    raise InvalidMarketDataError(
                        f"Duplicate tenor {t_cur} found in curve inputs"
                    )
                if duplicate_policy == "mean":
                    deduped.append((t_cur, sum(rates) / len(rates)))
                else:
                    raise InvalidMarketDataError(f"Unknown duplicate_policy {duplicate_policy!r}")
            else:
                deduped.append((t_cur, rates[0]))
            i = j

        self.method = method
        self.tenors: tuple[float, ...] = tuple(t for t, _ in deduped)
        self.rates: tuple[float, ...] = tuple(r for _, r in deduped)
        self.log_dfs: tuple[float, ...] = tuple(-r * t for t, r in deduped)
        self.ns_params: NelsonSiegelParams | None = None

        if method == CurveMethod.NELSON_SIEGEL:
            self.ns_params = self._fit_nelson_siegel(self.tenors, self.rates)

    @staticmethod
    def _ns_loadings(t: np.ndarray, tau: float) -> np.ndarray:
        x = np.maximum(t / tau, 1e-12)
        f1 = (1.0 - np.exp(-x)) / x
        f2 = f1 - np.exp(-x)
        return np.column_stack([np.ones_like(t), f1, f2])

    @classmethod
    def _fit_nelson_siegel(
        cls, tenors: tuple[float, ...], rates: tuple[float, ...]
    ) -> NelsonSiegelParams:
        if len(tenors) < 4:
            raise InvalidMarketDataError(
                "Nelson-Siegel fit requires at least 4 distinct tenor pillars"
            )
        t_arr = np.asarray(tenors, dtype=np.float64)
        r_arr = np.asarray(rates, dtype=np.float64)

        # Deterministic grid search over tau + exact OLS for (beta0, beta1, beta2)
        best_sse = float("inf")
        best_params: NelsonSiegelParams | None = None
        for tau in np.geomspace(0.25, 10.0, 80):
            X = cls._ns_loadings(t_arr, float(tau))
            betas, _, _, _ = np.linalg.lstsq(X, r_arr, rcond=None)
            resid = X @ betas - r_arr
            sse = float(np.dot(resid, resid))
            if sse < best_sse:
                best_sse = sse
                best_params = NelsonSiegelParams(
                    beta0=float(betas[0]),
                    beta1=float(betas[1]),
                    beta2=float(betas[2]),
                    tau=float(tau),
                )
        assert best_params is not None
        return best_params

    def zero_rate(self, t: float) -> float:
        """Evaluate continuously-compounded zero rate at tenor `t` (flat boundary extrapolation)."""
        if math.isnan(t) or math.isinf(t) or t < 0.0:
            raise InvalidMarketDataError(f"Invalid tenor t={t}")
        if t == 0.0:
            return self.rates[0]

        if self.method == CurveMethod.NELSON_SIEGEL:
            assert self.ns_params is not None
            p = self.ns_params
            x = max(t / p.tau, 1e-12)
            f1 = (1.0 - math.exp(-x)) / x
            f2 = f1 - math.exp(-x)
            return p.beta0 + p.beta1 * f1 + p.beta2 * f2

        if self.method == CurveMethod.LINEAR_ZERO:
            return float(np.interp(t, self.tenors, self.rates))

        if self.method == CurveMethod.LOG_LINEAR_DF:
            if t <= self.tenors[0]:
                return self.rates[0]
            if t >= self.tenors[-1]:
                return self.rates[-1]
            log_df = float(np.interp(t, self.tenors, self.log_dfs))
            return -log_df / t

        raise InvalidMarketDataError(f"Unsupported curve method: {self.method}")

    def discount_factor(self, t: float) -> float:
        """Evaluate discount factor DF(t) = exp(-r(t) * t)."""
        if math.isnan(t) or math.isinf(t) or t < 0.0:
            raise InvalidMarketDataError(f"Invalid tenor t={t}")
        if t == 0.0:
            return 1.0
        if self.method == CurveMethod.LOG_LINEAR_DF and self.tenors[0] <= t <= self.tenors[-1]:
            log_df = float(np.interp(t, self.tenors, self.log_dfs))
            return math.exp(log_df)
        r = self.zero_rate(t)
        return math.exp(-r * t)

    def discount_factor_decimal(self, t: Decimal) -> Decimal:
        """Evaluate discount factor as Decimal."""
        return Decimal(str(self.discount_factor(float(t))))


@dataclass(frozen=True)
class CurvePricingResult:
    """Result of pricing a bond off a yield curve."""

    isin: str
    settlement_date: date
    clean_price: Decimal
    dirty_price: Decimal
    accrued_interest: Decimal
    implied_ytm: Decimal
    g_spread: Decimal
    z_spread: Decimal


def price_from_curve(
    ts: BondTermSheet,
    curve: YieldCurve,
    *,
    valuation_date: date | None = None,
    settlement_date: date | None = None,
    compounding_freq: int | None = None,
) -> CurvePricingResult:
    """Discount all remaining cash flows off `curve` and compute implied YTM, G-spread, and Z-spread."""
    s_date = resolve_settlement_date(
        ts, valuation_date=valuation_date, settlement_date=settlement_date
    )
    accrued_curr, _, remaining = compute_accrued_and_remaining_flows(ts, s_date)
    scale = DECIMAL_CONTEXT.divide(Decimal(100), ts.face_value)

    dirty_price = Decimal(0)
    max_t = Decimal(0)
    for row, t, include_coupon in remaining:
        cf = row.total_cash_flow if include_coupon else row.principal_amount
        df = curve.discount_factor_decimal(t)
        pv = DECIMAL_CONTEXT.multiply(DECIMAL_CONTEXT.multiply(cf, scale), df)
        dirty_price = DECIMAL_CONTEXT.add(dirty_price, pv)
        if t > max_t:
            max_t = t

    accrued_price = DECIMAL_CONTEXT.multiply(accrued_curr, scale)
    clean_price = DECIMAL_CONTEXT.subtract(dirty_price, accrued_price)
    ytm = yield_from_price(
        ts,
        clean_price,
        is_clean=True,
        settlement_date=s_date,
        compounding_freq=compounding_freq,
    )
    bench_rate = Decimal(str(curve.zero_rate(float(max_t))))
    g_spr = DECIMAL_CONTEXT.subtract(ytm, bench_rate)
    return CurvePricingResult(
        isin=ts.isin,
        settlement_date=s_date,
        clean_price=clean_price,
        dirty_price=dirty_price,
        accrued_interest=accrued_price,
        implied_ytm=ytm,
        g_spread=g_spr,
        z_spread=Decimal(0),
    )


def z_spread(
    ts: BondTermSheet,
    market_clean_price: Decimal | float | str,
    curve: YieldCurve,
    *,
    valuation_date: date | None = None,
    settlement_date: date | None = None,
) -> Decimal:
    """Solve for constant zero-volatility spread (Z-spread) over `curve` matching `market_clean_price`."""
    p_clean = (
        market_clean_price
        if isinstance(market_clean_price, Decimal)
        else Decimal(str(market_clean_price))
    )
    s_date = resolve_settlement_date(
        ts, valuation_date=valuation_date, settlement_date=settlement_date
    )
    accrued_curr, _, remaining = compute_accrued_and_remaining_flows(ts, s_date)
    scale = float(DECIMAL_CONTEXT.divide(Decimal(100), ts.face_value))
    target_dirty = float(p_clean) + float(accrued_curr) * scale

    flows = [
        (
            float(t),
            float(row.total_cash_flow if include_coupon else row.principal_amount) * scale,
            curve.discount_factor(float(t)),
        )
        for row, t, include_coupon in remaining
    ]

    def _pv(z: float) -> float:
        return sum(cf * df * math.exp(-z * t) for t, cf, df in flows)

    def _dpv(z: float) -> float:
        return sum(-t * cf * df * math.exp(-z * t) for t, cf, df in flows)

    z = 0.0
    for _ in range(50):
        diff = _pv(z) - target_dirty
        if abs(diff) < 1e-12:
            return Decimal(str(round(z, 12)))
        deriv = _dpv(z)
        if deriv == 0.0:
            break
        z_next = z - diff / deriv
        if abs(z_next) > 2.0:
            break
        z = z_next

    lo, hi = -0.5, 2.0
    if _pv(lo) < target_dirty or _pv(hi) > target_dirty:
        raise PricingError(f"Market price {market_clean_price} outside solvable Z-spread bracket")
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        if _pv(mid) > target_dirty:
            lo = mid
        else:
            hi = mid
        if hi - lo < 1e-12:
            break
    return Decimal(str(round(0.5 * (lo + hi), 12)))


def g_spread(
    ts: BondTermSheet,
    market_clean_price: Decimal | float | str,
    curve: YieldCurve,
    *,
    valuation_date: date | None = None,
    settlement_date: date | None = None,
    compounding_freq: int | None = None,
) -> Decimal:
    """Compute G-spread = bond YTM minus benchmark curve zero rate at bond maturity tenor."""
    s_date = resolve_settlement_date(
        ts, valuation_date=valuation_date, settlement_date=settlement_date
    )
    ytm = yield_from_price(
        ts,
        market_clean_price,
        is_clean=True,
        settlement_date=s_date,
        compounding_freq=compounding_freq,
    )
    _, _, remaining = compute_accrued_and_remaining_flows(ts, s_date)
    max_t = float(remaining[-1][1])
    bench = Decimal(str(curve.zero_rate(max_t)))
    return DECIMAL_CONTEXT.subtract(ytm, bench)
