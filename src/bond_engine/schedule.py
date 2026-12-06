"""Cash-flow schedule generation with backward-from-maturity roll, EOM, stubs, and amortization.

Supports:
- Backward-from-maturity and forward-from-issue date rolling
- End-of-month (EOM) preservation
- Front/back short/long stubs and explicit first_coupon_date
- Fixed, zero-coupon, step-up, and floating-rate coupons
- Bullet, equal, and custom amortization schedules
- Deterministic SHA-256-keyed schedule caching
"""

from __future__ import annotations

import calendar
from dataclasses import dataclass
from datetime import date
from decimal import Decimal
from functools import lru_cache

from bond_engine.calendars import adjust_business_day, get_calendar
from bond_engine.day_count import year_fraction
from bond_engine.term_sheet import BondTermSheet
from bond_engine.types import (
    AmortizationType,
    CouponType,
    DECIMAL_CONTEXT,
    InvalidTermSheetError,
    PaymentFrequency,
    StubType,
)


@dataclass(frozen=True)
class CashFlowRow:
    """Single cash-flow period in a bond's schedule."""

    period_index: int
    accrual_start: date
    accrual_end: date
    payment_date: date
    ref_start: date
    ref_end: date
    year_fraction: Decimal
    coupon_rate: Decimal
    coupon_amount: Decimal
    principal_amount: Decimal
    total_cash_flow: Decimal
    outstanding_notional: Decimal


def _add_months(d: date, months: int, preserve_eom: bool) -> date:
    """Add `months` (positive or negative) to `d`, optionally preserving end-of-month."""
    total_months = (d.year * 12 + (d.month - 1)) + months
    new_year = total_months // 12
    new_month = (total_months % 12) + 1
    last_day = calendar.monthrange(new_year, new_month)[1]
    if preserve_eom and d.day == calendar.monthrange(d.year, d.month)[1]:
        new_day = last_day
    else:
        new_day = min(d.day, last_day)
    return date(new_year, new_month, new_day)


def _generate_unadjusted_dates(ts: BondTermSheet) -> list[tuple[date, date, date, date]]:
    """Generate list of (accrual_start, accrual_end, ref_start, ref_end) tuples."""
    if ts.frequency == PaymentFrequency.AT_MATURITY or ts.coupon_type == CouponType.ZERO:
        return [(ts.issue_date, ts.maturity_date, ts.issue_date, ts.maturity_date)]

    months = ts.frequency.months_per_period
    eom = ts.end_of_month

    # Explicit first_coupon_date: front period (issue -> first_coupon), then roll forward
    if ts.first_coupon_date is not None:
        dates: list[date] = [ts.issue_date, ts.first_coupon_date]
        cur = ts.first_coupon_date
        step = 1
        while cur < ts.maturity_date:
            nxt = _add_months(ts.first_coupon_date, step * months, eom)
            step += 1
            if nxt >= ts.maturity_date:
                dates.append(ts.maturity_date)
                break
            dates.append(nxt)
            cur = nxt
    elif ts.stub_type in (StubType.SHORT_BACK, StubType.LONG_BACK):
        # Forward roll from issue_date
        dates = [ts.issue_date]
        step = 1
        while True:
            nxt = _add_months(ts.issue_date, step * months, eom)
            step += 1
            if nxt >= ts.maturity_date:
                if nxt == ts.maturity_date:
                    dates.append(ts.maturity_date)
                else:
                    if ts.stub_type == StubType.LONG_BACK and len(dates) >= 2:
                        dates[-1] = ts.maturity_date
                    else:
                        dates.append(ts.maturity_date)
                break
            dates.append(nxt)
    else:
        # Standard backward roll from maturity_date
        rev_dates: list[date] = [ts.maturity_date]
        step = 1
        while True:
            prev = _add_months(ts.maturity_date, -step * months, eom)
            step += 1
            if prev <= ts.issue_date:
                if prev == ts.issue_date:
                    rev_dates.append(ts.issue_date)
                else:
                    if ts.stub_type == StubType.LONG_FRONT and len(rev_dates) >= 2:
                        rev_dates[-1] = ts.issue_date
                    else:
                        rev_dates.append(ts.issue_date)
                break
            rev_dates.append(prev)
        dates = list(reversed(rev_dates))

    # Build periods with notional reference dates for ACT/ACT_ICMA
    periods: list[tuple[date, date, date, date]] = []
    n = len(dates) - 1
    for i in range(n):
        a_start = dates[i]
        a_end = dates[i + 1]
        if i == 0 and a_start == ts.issue_date and a_end != _add_months(a_start, months, eom):
            # Front stub: notional reference period rolls backward from a_end
            r_start = _add_months(a_end, -months, eom)
            r_end = a_end
        elif i == n - 1 and a_end == ts.maturity_date and a_end != _add_months(a_start, months, eom):
            # Back stub: notional reference period rolls forward from a_start
            r_start = a_start
            r_end = _add_months(a_start, months, eom)
        else:
            r_start = a_start
            r_end = a_end
        periods.append((a_start, a_end, r_start, r_end))
    return periods


def _coupon_rate_for_period(ts: BondTermSheet, accrual_start: date) -> Decimal:
    if ts.coupon_type == CouponType.ZERO:
        return Decimal(0)
    if ts.coupon_type == CouponType.FIXED:
        return ts.coupon_rate
    if ts.coupon_type == CouponType.FLOATING:
        return DECIMAL_CONTEXT.add(ts.reference_rate, ts.spread)
    if ts.coupon_type == CouponType.STEP_UP:
        rate = ts.coupon_rate
        for ev in ts.step_up_schedule:
            if ev.effective_date <= accrual_start:
                rate = ev.coupon_rate
            else:
                break
        return rate
    raise InvalidTermSheetError(f"Unsupported coupon_type: {ts.coupon_type}")


@lru_cache(maxsize=4096)
def _build_schedule_cached(cache_key: str, ts: BondTermSheet) -> tuple[CashFlowRow, ...]:
    """Internal cached schedule builder keyed by deterministic SHA-256 key."""
    _ = cache_key  # key ensures deterministic cache lookup independent of object identity
    cal = get_calendar(ts.holiday_calendar)
    raw_periods = _generate_unadjusted_dates(ts)
    n_periods = len(raw_periods)

    # Compute principal repayments per period
    principals: list[Decimal] = [Decimal(0)] * n_periods
    redemption_factor = DECIMAL_CONTEXT.divide(ts.redemption_price, Decimal(100))

    if ts.amortization_type == AmortizationType.BULLET:
        principals[-1] = DECIMAL_CONTEXT.multiply(ts.face_value, redemption_factor)
    elif ts.amortization_type == AmortizationType.EQUAL:
        base = DECIMAL_CONTEXT.divide(ts.face_value, Decimal(n_periods))
        # Quantize intermediate principal repayments cleanly; final period absorbs remainder
        quant_base = base.quantize(Decimal("0.00000001"))
        paid = Decimal(0)
        for i in range(n_periods - 1):
            principals[i] = quant_base
            paid = DECIMAL_CONTEXT.add(paid, quant_base)
        rem_par = DECIMAL_CONTEXT.subtract(ts.face_value, paid)
        principals[-1] = DECIMAL_CONTEXT.multiply(rem_par, redemption_factor)
    elif ts.amortization_type == AmortizationType.CUSTOM:
        # Map each custom amortization event to the first period with accrual_end >= payment_date
        for ev in ts.custom_amortization:
            placed = False
            for i, (_, a_end, _, _) in enumerate(raw_periods):
                if a_end >= ev.payment_date:
                    principals[i] = DECIMAL_CONTEXT.add(principals[i], ev.principal_amount)
                    placed = True
                    break
            if not placed:
                principals[-1] = DECIMAL_CONTEXT.add(principals[-1], ev.principal_amount)
        if redemption_factor != Decimal(1):
            principals[-1] = DECIMAL_CONTEXT.multiply(principals[-1], redemption_factor)

    rows: list[CashFlowRow] = []
    outstanding = ts.face_value

    for i, (a_start, a_end, r_start, r_end) in enumerate(raw_periods):
        is_term = i == n_periods - 1
        pay_date = adjust_business_day(a_end, ts.business_day_convention, cal)
        yf = year_fraction(
            a_start,
            a_end,
            ts.day_count,
            ref_start=r_start,
            ref_end=r_end,
            frequency=ts.frequency,
            is_termination=is_term,
        )
        rate = _coupon_rate_for_period(ts, a_start)
        coupon_amt = DECIMAL_CONTEXT.multiply(
            DECIMAL_CONTEXT.multiply(outstanding, rate), yf
        )
        principal_amt = principals[i]
        total_cf = DECIMAL_CONTEXT.add(coupon_amt, principal_amt)

        rows.append(
            CashFlowRow(
                period_index=i + 1,
                accrual_start=a_start,
                accrual_end=a_end,
                payment_date=pay_date,
                ref_start=r_start,
                ref_end=r_end,
                year_fraction=yf,
                coupon_rate=rate,
                coupon_amount=coupon_amt,
                principal_amount=principal_amt,
                total_cash_flow=total_cf,
                outstanding_notional=outstanding,
            )
        )

        # Reduce outstanding notional by par principal repaid (before redemption premium/discount)
        par_repaid = (
            DECIMAL_CONTEXT.divide(principal_amt, redemption_factor)
            if is_term and redemption_factor != Decimal(1)
            else principal_amt
        )
        outstanding = max(Decimal(0), DECIMAL_CONTEXT.subtract(outstanding, par_repaid))

    return tuple(rows)


def generate_schedule(ts: BondTermSheet) -> tuple[CashFlowRow, ...]:
    """Generate the deterministic cash-flow schedule for `ts`."""
    return _build_schedule_cached(ts.deterministic_key(), ts)
