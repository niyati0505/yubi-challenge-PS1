"""Exact Decimal reference pricer, accrued interest, yield solver, and risk analytics.

All monetary and price calculations use `DECIMAL_CONTEXT` (28-digit precision,
`ROUND_HALF_EVEN`) to guarantee bit-identical, platform-independent results.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta
from decimal import Decimal
import math

from bond_engine.calendars import add_business_days, get_calendar
from bond_engine.day_count import year_fraction
from bond_engine.schedule import CashFlowRow, generate_schedule
from bond_engine.term_sheet import BondTermSheet
from bond_engine.types import (
    CouponType,
    DECIMAL_CONTEXT,
    PricingError,
)


@dataclass(frozen=True)
class PricedCashFlow:
    """Remaining cash flow with time-to-payment and discount factor."""

    payment_date: date
    time_years: Decimal
    coupon_amount: Decimal
    principal_amount: Decimal
    total_cash_flow: Decimal
    discount_factor: Decimal
    present_value: Decimal


@dataclass(frozen=True)
class PricingResult:
    """Complete pricing and risk output (prices quoted per 100 face value)."""

    isin: str
    settlement_date: date
    yield_to_maturity: Decimal
    clean_price: Decimal
    dirty_price: Decimal
    accrued_interest: Decimal
    clean_value: Decimal
    dirty_value: Decimal
    macaulay_duration: Decimal
    modified_duration: Decimal
    convexity: Decimal
    dv01: Decimal
    compounding_frequency: int
    is_ex_coupon: bool


@dataclass(frozen=True)
class CallableYieldResult:
    """Yield-to-maturity, yield-to-call, yield-to-put, and yield-to-worst."""

    ytm: Decimal
    ytc: Decimal | None
    ytp: Decimal | None
    ytw: Decimal


def resolve_settlement_date(
    ts: BondTermSheet,
    *,
    valuation_date: date | None = None,
    settlement_date: date | None = None,
) -> date:
    """Resolve and validate the settlement date."""
    if settlement_date is None:
        if valuation_date is None:
            raise PricingError("Either valuation_date or settlement_date must be provided")
        cal = get_calendar(ts.holiday_calendar)
        settlement_date = add_business_days(valuation_date, ts.settlement_lag, cal)

    if settlement_date < ts.issue_date:
        raise PricingError(
            f"settlement_date ({settlement_date}) precedes issue_date ({ts.issue_date})"
        )
    if settlement_date >= ts.maturity_date:
        raise PricingError(
            f"settlement_date ({settlement_date}) must be strictly before maturity_date ({ts.maturity_date})"
        )
    return settlement_date


def resolve_compounding_frequency(
    ts: BondTermSheet, compounding_freq: int | None = None
) -> int:
    """Return compounding periods per year (default: schedule frequency, or 2 for zero/at-maturity)."""
    if compounding_freq is not None:
        if compounding_freq <= 0:
            raise PricingError(f"compounding_freq must be > 0, got {compounding_freq}")
        return compounding_freq
    ppy = ts.frequency.periods_per_year
    return ppy if ppy > 0 else 2


def compute_accrued_and_remaining_flows(
    ts: BondTermSheet,
    settlement_date: date,
) -> tuple[Decimal, bool, tuple[tuple[CashFlowRow, Decimal, bool], ...]]:
    """Compute accrued interest (in currency) and remaining (row, time_years, include_coupon) tuples.

    Returns:
        (accrued_currency, is_ex_coupon, remaining_flows)
    """
    schedule = generate_schedule(ts)
    active_idx: int | None = None
    for i, row in enumerate(schedule):
        if row.accrual_start <= settlement_date < row.accrual_end:
            active_idx = i
            break

    if active_idx is None:
        # Edge case: settlement_date falls after last accrual_end due to date quirks
        raise PricingError(
            f"No active accrual period contains settlement_date {settlement_date}"
        )

    active = schedule[active_idx]
    is_ex_coupon = False
    if ts.ex_coupon_days > 0:
        ex_date = active.accrual_end - timedelta(days=ts.ex_coupon_days)
        if settlement_date >= ex_date:
            is_ex_coupon = True

    if settlement_date == active.accrual_start:
        accrued = Decimal(0)
    elif is_ex_coupon:
        rem_yf = year_fraction(
            settlement_date,
            active.accrual_end,
            ts.day_count,
            ref_start=active.ref_start,
            ref_end=active.ref_end,
            frequency=ts.frequency,
            is_termination=(active_idx == len(schedule) - 1),
        )
        if active.year_fraction > Decimal(0):
            ratio = DECIMAL_CONTEXT.divide(rem_yf, active.year_fraction)
            accrued = -DECIMAL_CONTEXT.multiply(active.coupon_amount, ratio)
        else:
            accrued = Decimal(0)
    else:
        accrued_yf = year_fraction(
            active.accrual_start,
            settlement_date,
            ts.day_count,
            ref_start=active.ref_start,
            ref_end=active.ref_end,
            frequency=ts.frequency,
            is_termination=False,
        )
        if active.year_fraction > Decimal(0):
            ratio = DECIMAL_CONTEXT.divide(accrued_yf, active.year_fraction)
            accrued = DECIMAL_CONTEXT.multiply(active.coupon_amount, ratio)
        else:
            accrued = Decimal(0)

    # Compute time in years to each remaining cash flow
    tau_0 = year_fraction(
        settlement_date,
        active.accrual_end,
        ts.day_count,
        ref_start=active.ref_start,
        ref_end=active.ref_end,
        frequency=ts.frequency,
        is_termination=(active_idx == len(schedule) - 1),
    )

    remaining: list[tuple[CashFlowRow, Decimal, bool]] = []
    cum_t = tau_0
    for j in range(active_idx, len(schedule)):
        row = schedule[j]
        if j > active_idx:
            cum_t = DECIMAL_CONTEXT.add(cum_t, row.year_fraction)
        include_coupon = not (j == active_idx and is_ex_coupon)
        remaining.append((row, cum_t, include_coupon))

    return accrued, is_ex_coupon, tuple(remaining)


def _discount_factor_decimal(ytm: Decimal, f: int, t: Decimal) -> Decimal:
    """Compute (1 + y/f)^(-f * t) in exact Decimal arithmetic."""
    f_dec = Decimal(f)
    base = DECIMAL_CONTEXT.add(Decimal(1), DECIMAL_CONTEXT.divide(ytm, f_dec))
    if base <= Decimal(0):
        raise PricingError(f"Yield {ytm} implies non-positive compounding base {base} for f={f}")
    exp = -DECIMAL_CONTEXT.multiply(f_dec, t)
    return DECIMAL_CONTEXT.power(base, exp)


def price_from_yield(
    ts: BondTermSheet,
    ytm: Decimal | float | str,
    *,
    valuation_date: date | None = None,
    settlement_date: date | None = None,
    compounding_freq: int | None = None,
) -> PricingResult:
    """Price a bond from yield-to-maturity using exact Decimal arithmetic."""
    y = ytm if isinstance(ytm, Decimal) else Decimal(str(ytm))
    if math.isnan(float(y)) or math.isinf(float(y)):
        raise PricingError(f"Invalid yield value: {ytm}")

    s_date = resolve_settlement_date(
        ts, valuation_date=valuation_date, settlement_date=settlement_date
    )
    f = resolve_compounding_frequency(ts, compounding_freq)
    f_dec = Decimal(f)
    accrued_curr, is_ex, remaining = compute_accrued_and_remaining_flows(ts, s_date)

    pv_total = Decimal(0)
    mac_num = Decimal(0)
    conv_num = Decimal(0)
    inv_f = DECIMAL_CONTEXT.divide(Decimal(1), f_dec)

    for row, t, include_coupon in remaining:
        cf = row.total_cash_flow if include_coupon else row.principal_amount
        if cf == Decimal(0):
            continue
        df = _discount_factor_decimal(y, f, t)
        pv = DECIMAL_CONTEXT.multiply(cf, df)
        pv_total = DECIMAL_CONTEXT.add(pv_total, pv)
        mac_num = DECIMAL_CONTEXT.add(mac_num, DECIMAL_CONTEXT.multiply(t, pv))
        t_plus = DECIMAL_CONTEXT.add(t, inv_f)
        conv_num = DECIMAL_CONTEXT.add(
            conv_num, DECIMAL_CONTEXT.multiply(DECIMAL_CONTEXT.multiply(t, t_plus), pv)
        )

    scale = DECIMAL_CONTEXT.divide(Decimal(100), ts.face_value)
    dirty_price = DECIMAL_CONTEXT.multiply(pv_total, scale)
    accrued_price = DECIMAL_CONTEXT.multiply(accrued_curr, scale)
    clean_price = DECIMAL_CONTEXT.subtract(dirty_price, accrued_price)
    clean_value = DECIMAL_CONTEXT.multiply(clean_price, DECIMAL_CONTEXT.divide(ts.face_value, Decimal(100)))

    one_plus_yf = DECIMAL_CONTEXT.add(Decimal(1), DECIMAL_CONTEXT.divide(y, f_dec))
    if pv_total > Decimal(0):
        mac_dur = DECIMAL_CONTEXT.divide(mac_num, pv_total)
        mod_dur = DECIMAL_CONTEXT.divide(mac_dur, one_plus_yf)
        conv_raw = DECIMAL_CONTEXT.divide(conv_num, pv_total)
        convexity = DECIMAL_CONTEXT.divide(
            conv_raw, DECIMAL_CONTEXT.multiply(one_plus_yf, one_plus_yf)
        )
    else:
        mac_dur = Decimal(0)
        mod_dur = Decimal(0)
        convexity = Decimal(0)

    dv01 = DECIMAL_CONTEXT.multiply(
        DECIMAL_CONTEXT.multiply(mod_dur, dirty_price), Decimal("0.0001")
    )

    return PricingResult(
        isin=ts.isin,
        settlement_date=s_date,
        yield_to_maturity=y,
        clean_price=clean_price,
        dirty_price=dirty_price,
        accrued_interest=accrued_price,
        clean_value=clean_value,
        dirty_value=pv_total,
        macaulay_duration=mac_dur,
        modified_duration=mod_dur,
        convexity=convexity,
        dv01=dv01,
        compounding_frequency=f,
        is_ex_coupon=is_ex,
    )


def yield_from_price(
    ts: BondTermSheet,
    target_price: Decimal | float | str,
    *,
    is_clean: bool = True,
    valuation_date: date | None = None,
    settlement_date: date | None = None,
    compounding_freq: int | None = None,
    tol: Decimal = Decimal("1e-12"),
    max_iter: int = 100,
) -> Decimal:
    """Solve for yield-to-maturity from clean or dirty price using Newton-Raphson + bisection fallback."""
    p_in = target_price if isinstance(target_price, Decimal) else Decimal(str(target_price))
    if math.isnan(float(p_in)) or math.isinf(float(p_in)) or p_in <= Decimal(0):
        raise PricingError(f"Target price must be finite and > 0, got {target_price}")

    s_date = resolve_settlement_date(
        ts, valuation_date=valuation_date, settlement_date=settlement_date
    )
    f = resolve_compounding_frequency(ts, compounding_freq)
    accrued_curr, _, remaining = compute_accrued_and_remaining_flows(ts, s_date)
    scale = DECIMAL_CONTEXT.divide(Decimal(100), ts.face_value)
    accrued_price = DECIMAL_CONTEXT.multiply(accrued_curr, scale)
    target_dirty = DECIMAL_CONTEXT.add(p_in, accrued_price) if is_clean else p_in
    if target_dirty <= Decimal(0):
        raise PricingError(f"Target dirty price must be > 0, got {target_dirty}")

    # Pre-extract (t, cf_scaled) for fast inner loop
    flows: list[tuple[Decimal, Decimal]] = []
    for row, t, include_coupon in remaining:
        cf = row.total_cash_flow if include_coupon else row.principal_amount
        if cf != Decimal(0):
            flows.append((t, DECIMAL_CONTEXT.multiply(cf, scale)))

    if not flows:
        raise PricingError("No remaining cash flows to solve yield")

    f_dec = Decimal(f)

    def _pv_and_deriv(y: Decimal) -> tuple[Decimal, Decimal]:
        base = DECIMAL_CONTEXT.add(Decimal(1), DECIMAL_CONTEXT.divide(y, f_dec))
        pv = Decimal(0)
        dp_dy = Decimal(0)
        for t, cf in flows:
            exp = -DECIMAL_CONTEXT.multiply(f_dec, t)
            df = DECIMAL_CONTEXT.power(base, exp)
            pv_i = DECIMAL_CONTEXT.multiply(cf, df)
            pv = DECIMAL_CONTEXT.add(pv, pv_i)
            dp_dy = DECIMAL_CONTEXT.subtract(
                dp_dy,
                DECIMAL_CONTEXT.divide(DECIMAL_CONTEXT.multiply(t, pv_i), base),
            )
        return pv, dp_dy

    # Initial guess: coupon_rate (or 0.05)
    y = ts.coupon_rate if ts.coupon_type != CouponType.ZERO else Decimal("0.05")
    lo_bound = -f_dec + Decimal("0.0001")
    hi_bound = Decimal("5.0")

    if y <= lo_bound or y >= hi_bound:
        y = Decimal("0.05")

    # Newton-Raphson with safeguard into bracket
    for _ in range(max_iter):
        pv, dp_dy = _pv_and_deriv(y)
        diff = DECIMAL_CONTEXT.subtract(pv, target_dirty)
        if abs(diff) <= tol:
            return y
        if dp_dy == Decimal(0):
            break
        y_next = DECIMAL_CONTEXT.subtract(y, DECIMAL_CONTEXT.divide(diff, dp_dy))
        if y_next <= lo_bound or y_next >= hi_bound:
            break
        if abs(DECIMAL_CONTEXT.subtract(y_next, y)) <= tol:
            return y_next
        y = y_next

    # Guaranteed bracketed bisection fallback
    lo = lo_bound
    hi = hi_bound
    f_lo = DECIMAL_CONTEXT.subtract(_pv_and_deriv(lo)[0], target_dirty)
    f_hi = DECIMAL_CONTEXT.subtract(_pv_and_deriv(hi)[0], target_dirty)

    # Expand hi if needed for ultra-low price / ultra-high yield
    expand = 0
    while f_hi > Decimal(0) and expand < 20:
        hi = DECIMAL_CONTEXT.multiply(hi, Decimal(2))
        f_hi = DECIMAL_CONTEXT.subtract(_pv_and_deriv(hi)[0], target_dirty)
        expand += 1

    if f_lo < Decimal(0) or f_hi > Decimal(0):
        raise PricingError(
            f"Target dirty price {target_dirty} outside solvable yield bracket [{lo}, {hi}]"
        )

    for _ in range(200):
        mid = DECIMAL_CONTEXT.divide(DECIMAL_CONTEXT.add(lo, hi), Decimal(2))
        f_mid = DECIMAL_CONTEXT.subtract(_pv_and_deriv(mid)[0], target_dirty)
        if abs(f_mid) <= tol or abs(DECIMAL_CONTEXT.subtract(hi, lo)) <= tol:
            return mid
        if f_mid > Decimal(0):
            lo = mid
        else:
            hi = mid

    return DECIMAL_CONTEXT.divide(DECIMAL_CONTEXT.add(lo, hi), Decimal(2))


def callable_yields(
    ts: BondTermSheet,
    clean_price: Decimal | float | str,
    *,
    valuation_date: date | None = None,
    settlement_date: date | None = None,
    compounding_freq: int | None = None,
) -> CallableYieldResult:
    """Compute YTM, YTC (worst call), YTP (best put), and YTW for callable/puttable bonds."""
    s_date = resolve_settlement_date(
        ts, valuation_date=valuation_date, settlement_date=settlement_date
    )
    ytm = yield_from_price(
        ts,
        clean_price,
        is_clean=True,
        settlement_date=s_date,
        compounding_freq=compounding_freq,
    )

    call_yields: list[Decimal] = []
    for ev in ts.call_schedule:
        if ev.exercise_date > s_date:
            eff_ts = ts.model_copy(
                update={
                    "maturity_date": ev.exercise_date,
                    "redemption_price": ev.price,
                    "call_schedule": (),
                    "put_schedule": (),
                }
            )
            call_yields.append(
                yield_from_price(
                    eff_ts,
                    clean_price,
                    is_clean=True,
                    settlement_date=s_date,
                    compounding_freq=compounding_freq,
                )
            )

    put_yields: list[Decimal] = []
    for ev in ts.put_schedule:
        if ev.exercise_date > s_date:
            eff_ts = ts.model_copy(
                update={
                    "maturity_date": ev.exercise_date,
                    "redemption_price": ev.price,
                    "call_schedule": (),
                    "put_schedule": (),
                }
            )
            put_yields.append(
                yield_from_price(
                    eff_ts,
                    clean_price,
                    is_clean=True,
                    settlement_date=s_date,
                    compounding_freq=compounding_freq,
                )
            )

    ytc = min(call_yields) if call_yields else None
    ytp = max(put_yields) if put_yields else None
    ytw = min(ytm, ytc) if ytc is not None else ytm

    return CallableYieldResult(ytm=ytm, ytc=ytc, ytp=ytp, ytw=ytw)
