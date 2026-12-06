"""Tests for holiday calendars, business-day adjustments, term-sheet validation, and schedules."""

from datetime import date
from decimal import Decimal

import pytest

from bond_engine.calendars import (
    IndiaCalendar,
    WeekendsOnlyCalendar,
    add_business_days,
    adjust_business_day,
)
from bond_engine.schedule import generate_schedule
from bond_engine.term_sheet import AmortizationEvent, BondTermSheet, StepUpEvent
from bond_engine.types import (
    AmortizationType,
    BusinessDayConvention,
    CouponType,
    DayCountConvention,
    InvalidTermSheetError,
    PaymentFrequency,
    StubType,
)


def test_business_day_conventions() -> None:
    cal = WeekendsOnlyCalendar()
    # 2024-08-31 is Saturday; Modified Following rolls back to Friday 2024-08-30
    sat_eom = date(2024, 8, 31)
    assert adjust_business_day(sat_eom, BusinessDayConvention.FOLLOWING, cal) == date(2024, 9, 2)
    assert adjust_business_day(sat_eom, BusinessDayConvention.MODIFIED_FOLLOWING, cal) == date(2024, 8, 30)
    assert adjust_business_day(sat_eom, BusinessDayConvention.PRECEDING, cal) == date(2024, 8, 30)
    assert adjust_business_day(sat_eom, BusinessDayConvention.UNADJUSTED, cal) == sat_eom

    # 2024-06-01 is Saturday; Modified Preceding rolls forward to Monday 2024-06-03
    sat_bom = date(2024, 6, 1)
    assert adjust_business_day(sat_bom, BusinessDayConvention.MODIFIED_PRECEDING, cal) == date(2024, 6, 3)


def test_india_calendar_and_settlement_lag() -> None:
    cal = IndiaCalendar()
    # Jan 26, 2026 is Monday (Republic Day) -> T+1 from Jan 23 (Fri) skips Sat/Sun/Mon -> Jan 27 (Tue)
    assert cal.is_holiday(date(2026, 1, 26))
    assert add_business_days(date(2026, 1, 23), 1, cal) == date(2026, 1, 27)


def test_term_sheet_rejects_invalid_inputs() -> None:
    # maturity <= issue
    with pytest.raises(InvalidTermSheetError):
        BondTermSheet(
            isin="IN0001",
            issue_date=date(2025, 1, 1),
            maturity_date=date(2025, 1, 1),
        )
    # first_coupon_date <= issue_date
    with pytest.raises(InvalidTermSheetError):
        BondTermSheet(
            isin="IN0001",
            issue_date=date(2025, 1, 1),
            first_coupon_date=date(2025, 1, 1),
            maturity_date=date(2030, 1, 1),
        )
    # zero coupon with non-zero rate
    with pytest.raises(InvalidTermSheetError):
        BondTermSheet(
            isin="IN0001",
            issue_date=date(2025, 1, 1),
            maturity_date=date(2030, 1, 1),
            coupon_type=CouponType.ZERO,
            coupon_rate=Decimal("0.05"),
        )
    # negative face value (pydantic ValidationError)
    with pytest.raises(ValueError):
        BondTermSheet(
            isin="IN0001",
            face_value=Decimal("-100"),
            issue_date=date(2025, 1, 1),
            maturity_date=date(2030, 1, 1),
        )


def test_schedule_invariants_eom_stubs_and_amortization() -> None:
    cal = IndiaCalendar()
    ts = BondTermSheet(
        isin="INE001A01036",
        face_value=Decimal("1000"),
        issue_date=date(2024, 1, 15),
        maturity_date=date(2026, 2, 28),
        coupon_type=CouponType.STEP_UP,
        coupon_rate=Decimal("0.07"),
        step_up_schedule=(
            StepUpEvent(effective_date=date(2025, 1, 1), coupon_rate=Decimal("0.08")),
        ),
        frequency=PaymentFrequency.SEMI_ANNUAL,
        day_count=DayCountConvention.ACT_365F,
        business_day_convention=BusinessDayConvention.MODIFIED_FOLLOWING,
        holiday_calendar="INDIA_RBI_NSE",
        end_of_month=True,
        stub_type=StubType.SHORT_FRONT,
        amortization_type=AmortizationType.EQUAL,
    )
    sched = generate_schedule(ts)
    assert len(sched) >= 4
    # Strictly increasing accrual & payment dates, all payment dates on business days
    for i, row in enumerate(sched):
        assert row.accrual_start < row.accrual_end
        assert row.year_fraction > Decimal(0)
        assert not cal.is_holiday(row.payment_date)
        if i > 0:
            assert sched[i - 1].payment_date < row.payment_date
            assert sched[i - 1].accrual_end == row.accrual_start

    total_principal = sum((r.principal_amount for r in sched), Decimal(0))
    assert total_principal == Decimal("1000")
    assert sched[-1].coupon_rate == Decimal("0.08")


def test_custom_amortization_schedule() -> None:
    ts = BondTermSheet(
        isin="INE002",
        face_value=Decimal("1000"),
        issue_date=date(2024, 1, 1),
        maturity_date=date(2026, 1, 1),
        frequency=PaymentFrequency.ANNUAL,
        coupon_rate=Decimal("0.075"),
        amortization_type=AmortizationType.CUSTOM,
        custom_amortization=(
            AmortizationEvent(payment_date=date(2025, 1, 1), principal_amount=Decimal("400")),
            AmortizationEvent(payment_date=date(2026, 1, 1), principal_amount=Decimal("600")),
        ),
    )
    sched = generate_schedule(ts)
    assert len(sched) == 2
    assert sched[0].outstanding_notional == Decimal("1000")
    assert sched[0].principal_amount == Decimal("400")
    assert sched[1].outstanding_notional == Decimal("600")
    assert sched[1].principal_amount == Decimal("600")
