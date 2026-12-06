"""Validated, immutable bond term-sheet model using Pydantic v2.

Defaults align with Indian fixed-income market conventions (SEBI / FIMMDA / RBI):
- Settlement lag: T+1
- Day-count convention: ACT/365F
- Holiday calendar: INDIA_RBI_NSE
"""

from __future__ import annotations

import hashlib
import json
from datetime import date
from decimal import Decimal
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, model_validator

from bond_engine.calendars import CALENDAR_REGISTRY
from bond_engine.types import (
    AmortizationType,
    BusinessDayConvention,
    CouponType,
    DayCountConvention,
    InvalidTermSheetError,
    OptionType,
    PaymentFrequency,
    StubType,
)


class StepUpEvent(BaseModel):
    """A coupon rate step-up effective on or after `effective_date`."""

    model_config = ConfigDict(frozen=True)

    effective_date: date
    coupon_rate: Decimal  # Annualized decimal rate, e.g., 0.085 for 8.5%


class AmortizationEvent(BaseModel):
    """Custom principal amortization event on `payment_date`."""

    model_config = ConfigDict(frozen=True)

    payment_date: date
    principal_amount: Decimal  # Absolute principal repaid on this date


class CallPutEvent(BaseModel):
    """Embedded call or put option exercise date and clean price (per 100 face)."""

    model_config = ConfigDict(frozen=True)

    option_type: OptionType
    exercise_date: date
    price: Decimal = Field(gt=Decimal(0))  # Clean price per 100 face (e.g., 100.0)


class BondTermSheet(BaseModel):
    """Immutable, validated bond term-sheet specification."""

    model_config = ConfigDict(frozen=True)

    isin: str = Field(min_length=1, max_length=32)
    face_value: Decimal = Field(default=Decimal("100"), gt=Decimal(0))
    issue_date: date
    first_coupon_date: date | None = None
    maturity_date: date

    coupon_type: CouponType = CouponType.FIXED
    coupon_rate: Decimal = Field(default=Decimal("0"))  # Annualized decimal, e.g. 0.075
    reference_rate: Decimal = Field(default=Decimal("0"))  # For floating-rate notes
    spread: Decimal = Field(default=Decimal("0"))  # Spread over reference_rate
    step_up_schedule: tuple[StepUpEvent, ...] = ()

    frequency: PaymentFrequency = PaymentFrequency.SEMI_ANNUAL
    day_count: DayCountConvention = DayCountConvention.ACT_365F
    business_day_convention: BusinessDayConvention = BusinessDayConvention.MODIFIED_FOLLOWING
    holiday_calendar: str = "INDIA_RBI_NSE"
    end_of_month: bool = False
    stub_type: StubType = StubType.SHORT_FRONT

    amortization_type: AmortizationType = AmortizationType.BULLET
    custom_amortization: tuple[AmortizationEvent, ...] = ()

    call_schedule: tuple[CallPutEvent, ...] = ()
    put_schedule: tuple[CallPutEvent, ...] = ()

    settlement_lag: Annotated[int, Field(ge=0, le=30)] = 1  # T+1 default (India)
    ex_coupon_days: Annotated[int, Field(ge=0, le=90)] = 0
    redemption_price: Decimal = Field(default=Decimal("100"), gt=Decimal(0))  # Per 100 face

    @model_validator(mode="after")
    def _validate_term_sheet(self) -> BondTermSheet:
        if self.maturity_date <= self.issue_date:
            raise InvalidTermSheetError(
                f"maturity_date ({self.maturity_date}) must be strictly after issue_date ({self.issue_date})"
            )

        if self.first_coupon_date is not None:
            if self.first_coupon_date <= self.issue_date:
                raise InvalidTermSheetError(
                    f"first_coupon_date ({self.first_coupon_date}) must be after issue_date ({self.issue_date})"
                )
            if self.first_coupon_date > self.maturity_date:
                raise InvalidTermSheetError(
                    f"first_coupon_date ({self.first_coupon_date}) cannot be after maturity_date ({self.maturity_date})"
                )

        if self.holiday_calendar.upper() not in CALENDAR_REGISTRY:
            raise InvalidTermSheetError(
                f"Unknown holiday_calendar {self.holiday_calendar!r}"
            )

        if self.coupon_type == CouponType.ZERO:
            if self.coupon_rate != Decimal(0):
                raise InvalidTermSheetError(
                    f"Zero-coupon bond must have coupon_rate == 0, got {self.coupon_rate}"
                )
        elif self.coupon_type == CouponType.FIXED:
            if self.coupon_rate < Decimal(0):
                raise InvalidTermSheetError(
                    f"Fixed coupon_rate must be >= 0, got {self.coupon_rate}"
                )
        elif self.coupon_type == CouponType.STEP_UP:
            if not self.step_up_schedule:
                raise InvalidTermSheetError(
                    "Step-up bond requires a non-empty step_up_schedule"
                )
            dates = [e.effective_date for e in self.step_up_schedule]
            if dates != sorted(dates) or len(set(dates)) != len(dates):
                raise InvalidTermSheetError(
                    "step_up_schedule effective_dates must be strictly increasing"
                )
            for ev in self.step_up_schedule:
                if ev.coupon_rate < Decimal(0):
                    raise InvalidTermSheetError(
                        f"Step-up coupon_rate must be >= 0, got {ev.coupon_rate}"
                    )

        if self.amortization_type == AmortizationType.CUSTOM:
            if not self.custom_amortization:
                raise InvalidTermSheetError(
                    "Custom amortization requires a non-empty custom_amortization schedule"
                )
            total_principal = sum((e.principal_amount for e in self.custom_amortization), Decimal(0))
            if total_principal != self.face_value:
                raise InvalidTermSheetError(
                    f"Custom amortization principal ({total_principal}) must sum to face_value ({self.face_value})"
                )
            for amort_ev in self.custom_amortization:
                if amort_ev.principal_amount < Decimal(0):
                    raise InvalidTermSheetError("Amortization principal_amount must be >= 0")
                if not (self.issue_date < amort_ev.payment_date <= self.maturity_date):
                    raise InvalidTermSheetError(
                        f"Amortization date {amort_ev.payment_date} must be in (issue_date, maturity_date]"
                    )

        for opt_ev in (*self.call_schedule, *self.put_schedule):
            if not (self.issue_date < opt_ev.exercise_date <= self.maturity_date):
                raise InvalidTermSheetError(
                    f"Option exercise_date {opt_ev.exercise_date} must be in (issue_date, maturity_date]"
                )

        return self

    def deterministic_key(self) -> str:
        """Return a deterministic SHA-256 cache key independent of PYTHONHASHSEED."""
        payload = self.model_dump(mode="json")
        canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()
