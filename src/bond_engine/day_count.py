"""Day-count convention implementations returning exact Decimal year fractions.

Standards implemented:
- 30/360_US (Bond Basis): ISDA 2006 Definitions Section 4.16(f)
- 30E/360 (Eurobond Basis): ISDA 2006 Definitions Section 4.16(g)
- 30E/360_ISDA: ISDA 2006 Definitions Section 4.16(h)
- ACT/360: ISDA 2006 Definitions Section 4.16(e)
- ACT/365F (Fixed): ISDA 2006 Definitions Section 4.16(d)
- ACT/365L (Leap): ISDA 2006 Definitions Section 4.16(i)
- ACT/ACT_ISDA: ISDA 2006 Definitions Section 4.16(b)
- ACT/ACT_ICMA: ICMA Rule 251 / ISDA 2006 Definitions Section 4.16(c)
"""

from __future__ import annotations

import calendar
from datetime import date
from decimal import Decimal

from bond_engine.types import (
    DECIMAL_CONTEXT,
    DayCountConvention,
    InvalidTermSheetError,
    PaymentFrequency,
)


def is_leap_year(year: int) -> bool:
    """Return True if `year` is a Gregorian leap year."""
    return calendar.isleap(year)


def is_last_day_of_february(d: date) -> bool:
    """Return True if `d` is Feb 28 (non-leap) or Feb 29 (leap)."""
    if d.month != 2:
        return False
    return d.day == (29 if is_leap_year(d.year) else 28)


def _feb29_in_period(start: date, end: date) -> bool:
    """Return True if Feb 29 falls in (start, end] (strictly after start, up to and including end)."""
    for year in range(start.year, end.year + 1):
        if is_leap_year(year):
            feb29 = date(year, 2, 29)
            if start < feb29 <= end:
                return True
    return False


def _div(numerator: int, denominator: int) -> Decimal:
    return DECIMAL_CONTEXT.divide(Decimal(numerator), Decimal(denominator))


def year_fraction(
    start: date,
    end: date,
    convention: DayCountConvention,
    *,
    ref_start: date | None = None,
    ref_end: date | None = None,
    frequency: PaymentFrequency = PaymentFrequency.SEMI_ANNUAL,
    is_termination: bool = False,
) -> Decimal:
    """Compute exact Decimal year fraction between `start` and `end`.

    Args:
        start: Accrual start date.
        end: Accrual end date (must be >= start).
        convention: Day-count convention.
        ref_start: Reference period start (required for ACT/ACT_ICMA, defaults to `start`).
        ref_end: Reference period end (required for ACT/ACT_ICMA, defaults to `end`).
        frequency: Payment frequency (used by ACT/ACT_ICMA and ACT/365L).
        is_termination: Whether `end` is the final maturity/termination date (used by 30E/360_ISDA).

    Returns:
        Exact Decimal year fraction >= 0.
    """
    if end < start:
        raise InvalidTermSheetError(f"Day-count end date {end} precedes start date {start}")
    if start == end:
        return Decimal(0)

    if convention == DayCountConvention.US_30_360:
        d1 = 30 if start.day == 31 else start.day
        d2 = 30 if (end.day == 31 and d1 == 30) else end.day
        days = (
            360 * (end.year - start.year)
            + 30 * (end.month - start.month)
            + (d2 - d1)
        )
        return _div(days, 360)

    if convention == DayCountConvention.E_30_360:
        d1 = 30 if start.day == 31 else start.day
        d2 = 30 if end.day == 31 else end.day
        days = (
            360 * (end.year - start.year)
            + 30 * (end.month - start.month)
            + (d2 - d1)
        )
        return _div(days, 360)

    if convention == DayCountConvention.E_30_360_ISDA:
        d1 = 30 if (start.day == 31 or is_last_day_of_february(start)) else start.day
        d2 = (
            30
            if (end.day == 31 or (is_last_day_of_february(end) and not is_termination))
            else end.day
        )
        days = (
            360 * (end.year - start.year)
            + 30 * (end.month - start.month)
            + (d2 - d1)
        )
        return _div(days, 360)

    actual_days = (end - start).days

    if convention == DayCountConvention.ACT_360:
        return _div(actual_days, 360)

    if convention == DayCountConvention.ACT_365F:
        return _div(actual_days, 365)

    if convention == DayCountConvention.ACT_365L:
        # ISDA 2006 4.16(i):
        # If annual or at-maturity, denom = 366 if Feb 29 falls in (start, end], else 365.
        # Otherwise (semi/quarterly/monthly), denom = 366 if end.year is leap, else 365.
        if frequency in (PaymentFrequency.ANNUAL, PaymentFrequency.AT_MATURITY):
            denom = 366 if _feb29_in_period(start, end) else 365
        else:
            denom = 366 if is_leap_year(end.year) else 365
        return _div(actual_days, denom)

    if convention == DayCountConvention.ACT_ACT_ISDA:
        # Split [start, end) across calendar year boundaries
        if start.year == end.year:
            denom = 366 if is_leap_year(start.year) else 365
            return _div(actual_days, denom)

        total = Decimal(0)
        # First partial year: start -> Jan 1 of start.year + 1
        year_end = date(start.year + 1, 1, 1)
        days_first = (year_end - start).days
        denom_first = 366 if is_leap_year(start.year) else 365
        total = DECIMAL_CONTEXT.add(total, _div(days_first, denom_first))

        # Full intermediate years contribute 1.0 each
        full_years = end.year - start.year - 1
        if full_years > 0:
            total = DECIMAL_CONTEXT.add(total, Decimal(full_years))

        # Last partial year: Jan 1 of end.year -> end
        year_start = date(end.year, 1, 1)
        days_last = (end - year_start).days
        if days_last > 0:
            denom_last = 366 if is_leap_year(end.year) else 365
            total = DECIMAL_CONTEXT.add(total, _div(days_last, denom_last))

        return total

    if convention == DayCountConvention.ACT_ACT_ICMA:
        r_start = ref_start if ref_start is not None else start
        r_end = ref_end if ref_end is not None else end
        if r_end <= r_start:
            raise InvalidTermSheetError(
                f"ACT/ACT_ICMA reference period end {r_end} must be > start {r_start}"
            )
        ref_days = (r_end - r_start).days
        ppy = frequency.periods_per_year if frequency != PaymentFrequency.AT_MATURITY else 1
        return _div(actual_days, ppy * ref_days)

    raise InvalidTermSheetError(f"Unsupported day-count convention: {convention}")
