"""Business-day calendars and date-adjustment conventions.

Supports:
- WeekendsOnlyCalendar (Saturday/Sunday)
- IndiaCalendar (sample RBI/NSE fixed & gazetted holidays + weekends, configurable)
- Business-day conventions: Following, Modified Following, Preceding, Modified Preceding, Unadjusted
- Settlement lag (T+n) calculation
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, timedelta
from typing import Protocol

from bond_engine.types import BusinessDayConvention, InvalidTermSheetError


class HolidayCalendar(Protocol):
    """Protocol for pluggable business-day holiday calendars."""

    @property
    def name(self) -> str: ...

    def is_holiday(self, d: date) -> bool:
        """Return True if `d` is a non-business day (weekend or holiday)."""
        ...


@dataclass(frozen=True)
class WeekendsOnlyCalendar:
    """Calendar treating only Saturdays and Sundays as non-business days."""

    name: str = "WEEKENDS_ONLY"

    def is_holiday(self, d: date) -> bool:
        return d.weekday() >= 5  # 5 = Saturday, 6 = Sunday


@dataclass(frozen=True)
class CustomHolidayCalendar:
    """Pluggable holiday calendar backed by an immutable frozenset of holiday dates."""

    name: str
    holidays: frozenset[date] = field(default_factory=frozenset)

    def is_holiday(self, d: date) -> bool:
        return d.weekday() >= 5 or d in self.holidays


# Sample Indian RBI/NSE debt market holidays (fixed annual dates + representative 2024-2027 dates)
# Used as the default Indian market calendar; callers can supply custom HolidayCalendar instances.
_INDIA_FIXED_MONTH_DAY: tuple[tuple[int, int], ...] = (
    (1, 26),   # Republic Day
    (5, 1),    # Maharashtra Day (Mumbai money/debt market closed)
    (8, 15),   # Independence Day
    (10, 2),   # Mahatma Gandhi Jayanti
    (12, 25),  # Christmas
)

_INDIA_VARIABLE_HOLIDAYS: frozenset[date] = frozenset({
    # 2024
    date(2024, 3, 8), date(2024, 3, 25), date(2024, 3, 29), date(2024, 4, 11),
    date(2024, 4, 17), date(2024, 5, 23), date(2024, 6, 17), date(2024, 7, 17),
    date(2024, 11, 1), date(2024, 11, 15),
    # 2025
    date(2025, 2, 26), date(2025, 3, 14), date(2025, 3, 31), date(2025, 4, 10),
    date(2025, 4, 14), date(2025, 4, 18), date(2025, 5, 12), date(2025, 8, 27),
    date(2025, 10, 21), date(2025, 10, 22), date(2025, 11, 5),
    # 2026
    date(2026, 3, 3), date(2026, 3, 20), date(2026, 3, 31), date(2026, 4, 3),
    date(2026, 4, 14), date(2026, 5, 28), date(2026, 6, 26), date(2026, 9, 14),
    date(2026, 10, 20), date(2026, 11, 9), date(2026, 11, 24),
})


@dataclass(frozen=True)
class IndiaCalendar:
    """Sample RBI / NSE Mumbai debt-market holiday calendar."""

    name: str = "INDIA_RBI_NSE"
    extra_holidays: frozenset[date] = field(default_factory=frozenset)

    def is_holiday(self, d: date) -> bool:
        if d.weekday() >= 5:
            return True
        if (d.month, d.day) in _INDIA_FIXED_MONTH_DAY:
            return True
        return d in _INDIA_VARIABLE_HOLIDAYS or d in self.extra_holidays


CALENDAR_REGISTRY: dict[str, HolidayCalendar] = {
    "WEEKENDS_ONLY": WeekendsOnlyCalendar(),
    "INDIA_RBI_NSE": IndiaCalendar(),
}


def get_calendar(name: str) -> HolidayCalendar:
    """Resolve a calendar by canonical name."""
    key = name.upper()
    if key not in CALENDAR_REGISTRY:
        raise InvalidTermSheetError(
            f"Unknown holiday calendar {name!r}. Available: {sorted(CALENDAR_REGISTRY)}"
        )
    return CALENDAR_REGISTRY[key]


def adjust_business_day(
    d: date,
    convention: BusinessDayConvention,
    calendar: HolidayCalendar,
) -> date:
    """Adjust `d` according to `convention` and `calendar` (ISDA 2006 Section 4.12)."""
    if convention == BusinessDayConvention.UNADJUSTED:
        return d

    if not calendar.is_holiday(d):
        return d

    if convention == BusinessDayConvention.FOLLOWING:
        cur = d + timedelta(days=1)
        while calendar.is_holiday(cur):
            cur += timedelta(days=1)
        return cur

    if convention == BusinessDayConvention.MODIFIED_FOLLOWING:
        cur = d + timedelta(days=1)
        while calendar.is_holiday(cur):
            cur += timedelta(days=1)
        if cur.month != d.month:
            cur = d - timedelta(days=1)
            while calendar.is_holiday(cur):
                cur -= timedelta(days=1)
        return cur

    if convention == BusinessDayConvention.PRECEDING:
        cur = d - timedelta(days=1)
        while calendar.is_holiday(cur):
            cur -= timedelta(days=1)
        return cur

    if convention == BusinessDayConvention.MODIFIED_PRECEDING:
        cur = d - timedelta(days=1)
        while calendar.is_holiday(cur):
            cur -= timedelta(days=1)
        if cur.month != d.month:
            cur = d + timedelta(days=1)
            while calendar.is_holiday(cur):
                cur += timedelta(days=1)
        return cur

    raise InvalidTermSheetError(f"Unsupported business-day convention: {convention}")


def add_business_days(
    d: date,
    n: int,
    calendar: HolidayCalendar,
) -> date:
    """Advance `d` by `n` business days (T+n settlement lag)."""
    if n < 0:
        raise InvalidTermSheetError(f"Settlement lag must be >= 0, got {n}")
    cur = d
    remaining = n
    while remaining > 0:
        cur += timedelta(days=1)
        if not calendar.is_holiday(cur):
            remaining -= 1
    return cur
