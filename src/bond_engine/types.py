"""Core domain types, enums, exceptions, and Decimal precision configuration.

Standards referenced:
- ISDA 2006 Definitions (day-count and business-day conventions)
- ICMA Rule 251 (ACT/ACT ICMA)
- FIMMDA / RBI / SEBI Indian debt market conventions (T+1 settlement, 30/360 & ACT/365F)
"""

from __future__ import annotations

from decimal import Context, Decimal, ROUND_HALF_EVEN
from enum import Enum


# Explicit deterministic Decimal context: 28 significant digits, ROUND_HALF_EVEN
DECIMAL_CONTEXT = Context(prec=28, rounding=ROUND_HALF_EVEN)
MONEY_QUANT = Decimal("0.00000001")  # 8 decimal places for intermediate/output precision
PRICE_QUANT = Decimal("0.00000001")
RATE_QUANT = Decimal("0.0000000001")


def to_decimal(value: Decimal | int | float | str) -> Decimal:
    """Convert numeric input to Decimal deterministically via string for floats."""
    if isinstance(value, Decimal):
        return value
    if isinstance(value, int):
        return Decimal(value)
    if isinstance(value, float):
        return Decimal(str(value))
    if isinstance(value, str):
        return Decimal(value)
    raise TypeError(f"Cannot convert {type(value)!r} to Decimal")


class BondEngineError(Exception):
    """Base exception for all bond pricing engine errors."""


class InvalidTermSheetError(BondEngineError):
    """Raised when a bond term sheet fails structural or financial validation."""


class InvalidMarketDataError(BondEngineError):
    """Raised when yield curve or market data inputs are invalid or degenerate."""


class PricingError(BondEngineError):
    """Raised when pricing or yield solving fails (e.g., settlement after maturity)."""


class InsufficientDemandDataError(BondEngineError):
    """Raised when demand data is insufficient or unreliable for elasticity estimation."""


class CouponType(str, Enum):
    FIXED = "fixed"
    ZERO = "zero"
    STEP_UP = "step_up"
    FLOATING = "floating"


class PaymentFrequency(str, Enum):
    ANNUAL = "annual"
    SEMI_ANNUAL = "semi"
    QUARTERLY = "quarterly"
    MONTHLY = "monthly"
    AT_MATURITY = "at_maturity"

    @property
    def periods_per_year(self) -> int:
        mapping = {
            PaymentFrequency.ANNUAL: 1,
            PaymentFrequency.SEMI_ANNUAL: 2,
            PaymentFrequency.QUARTERLY: 4,
            PaymentFrequency.MONTHLY: 12,
            PaymentFrequency.AT_MATURITY: 0,
        }
        return mapping[self]

    @property
    def months_per_period(self) -> int:
        mapping = {
            PaymentFrequency.ANNUAL: 12,
            PaymentFrequency.SEMI_ANNUAL: 6,
            PaymentFrequency.QUARTERLY: 3,
            PaymentFrequency.MONTHLY: 1,
            PaymentFrequency.AT_MATURITY: 0,
        }
        return mapping[self]


class DayCountConvention(str, Enum):
    US_30_360 = "30/360_US"
    E_30_360 = "30E/360"
    E_30_360_ISDA = "30E/360_ISDA"
    ACT_360 = "ACT/360"
    ACT_365F = "ACT/365F"
    ACT_365L = "ACT/365L"
    ACT_ACT_ISDA = "ACT/ACT_ISDA"
    ACT_ACT_ICMA = "ACT/ACT_ICMA"


class BusinessDayConvention(str, Enum):
    FOLLOWING = "following"
    MODIFIED_FOLLOWING = "modified_following"
    PRECEDING = "preceding"
    MODIFIED_PRECEDING = "modified_preceding"
    UNADJUSTED = "unadjusted"


class StubType(str, Enum):
    NONE = "none"
    SHORT_FRONT = "short_front"
    LONG_FRONT = "long_front"
    SHORT_BACK = "short_back"
    LONG_BACK = "long_back"


class AmortizationType(str, Enum):
    BULLET = "bullet"
    EQUAL = "equal"
    CUSTOM = "custom"


class OptionType(str, Enum):
    CALL = "call"
    PUT = "put"
