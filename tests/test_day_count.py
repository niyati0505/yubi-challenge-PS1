"""Golden-vector and edge-case tests for all 8 day-count conventions."""

from datetime import date
from decimal import Decimal

import pytest

from bond_engine.day_count import year_fraction
from bond_engine.types import DayCountConvention, InvalidTermSheetError, PaymentFrequency


def test_30_360_us_golden_vectors() -> None:
    # Jan 31 -> Feb 28 (non-leap): d1=30, d2=28 => 28/360
    assert year_fraction(date(2023, 1, 31), date(2023, 2, 28), DayCountConvention.US_30_360) == Decimal(28) / Decimal(360)
    # Jan 31 -> Mar 31: d1=30, d2=30 => 60/360
    assert year_fraction(date(2023, 1, 31), date(2023, 3, 31), DayCountConvention.US_30_360) == Decimal(60) / Decimal(360)
    # Jan 30 -> Mar 31: d1=30, d2=30 => 60/360
    assert year_fraction(date(2023, 1, 30), date(2023, 3, 31), DayCountConvention.US_30_360) == Decimal(60) / Decimal(360)
    # Jan 15 -> Mar 31: d1=15, d2=31 (d1 != 30) => 30*2 + (31-15) = 76/360
    assert year_fraction(date(2023, 1, 15), date(2023, 3, 31), DayCountConvention.US_30_360) == Decimal(76) / Decimal(360)
    # Full year
    assert year_fraction(date(2024, 1, 15), date(2025, 1, 15), DayCountConvention.US_30_360) == Decimal(1)


def test_30e_360_golden_vectors() -> None:
    # Jan 15 -> Mar 31: d1=15, d2=30 => 30*2 + 15 = 75/360
    assert year_fraction(date(2023, 1, 15), date(2023, 3, 31), DayCountConvention.E_30_360) == Decimal(75) / Decimal(360)
    # Feb 28 -> Mar 31: d1=28, d2=30 => 32/360
    assert year_fraction(date(2023, 2, 28), date(2023, 3, 31), DayCountConvention.E_30_360) == Decimal(32) / Decimal(360)


def test_30e_360_isda_golden_vectors() -> None:
    # Non-termination Feb 28 (non-leap) -> Mar 31: d1=30, d2=30 => 30/360
    assert year_fraction(
        date(2023, 2, 28), date(2023, 3, 31), DayCountConvention.E_30_360_ISDA, is_termination=False
    ) == Decimal(30) / Decimal(360)
    # Leap year Feb 29 -> Aug 31 (not termination): d1=30, d2=30 => 180/360 = 0.5
    assert year_fraction(
        date(2024, 2, 29), date(2024, 8, 31), DayCountConvention.E_30_360_ISDA, is_termination=False
    ) == Decimal("0.5")
    # Termination on Feb 28 (non-leap): d2 stays 28
    assert year_fraction(
        date(2023, 1, 31), date(2023, 2, 28), DayCountConvention.E_30_360_ISDA, is_termination=True
    ) == Decimal(28) / Decimal(360)


def test_act_360_and_act_365f() -> None:
    # 2024 is leap year: Jan 1 -> Jul 1 = 182 days
    d1, d2 = date(2024, 1, 1), date(2024, 7, 1)
    assert year_fraction(d1, d2, DayCountConvention.ACT_360) == Decimal(182) / Decimal(360)
    assert year_fraction(d1, d2, DayCountConvention.ACT_365F) == Decimal(182) / Decimal(365)


def test_act_365l_leap_rules() -> None:
    # Annual period containing Feb 29, 2024 -> 366
    d1, d2 = date(2023, 6, 1), date(2024, 6, 1)
    assert year_fraction(
        d1, d2, DayCountConvention.ACT_365L, frequency=PaymentFrequency.ANNUAL
    ) == Decimal(366) / Decimal(366)
    # Annual period NOT containing Feb 29 -> 365
    d3, d4 = date(2024, 3, 1), date(2025, 3, 1)
    assert year_fraction(
        d3, d4, DayCountConvention.ACT_365L, frequency=PaymentFrequency.ANNUAL
    ) == Decimal(365) / Decimal(365)
    # Semi-annual ending in leap year 2024 -> 366
    assert year_fraction(
        date(2023, 10, 1), date(2024, 4, 1), DayCountConvention.ACT_365L, frequency=PaymentFrequency.SEMI_ANNUAL
    ) == Decimal(183) / Decimal(366)


def test_act_act_isda_straddling_leap_year() -> None:
    # Dec 1, 2023 -> Feb 1, 2024: 31 days in 2023 (365) + 31 days in 2024 (366)
    expected = Decimal(31) / Decimal(365) + Decimal(31) / Decimal(366)
    got = year_fraction(date(2023, 12, 1), date(2024, 2, 1), DayCountConvention.ACT_ACT_ISDA)
    assert abs(got - expected) < Decimal("1e-25")

    # Full multi-year straddle: Jul 1, 2023 -> Jul 1, 2025
    # 2023: 184/365, 2024: 1, 2025: 181/365
    expected_multi = Decimal(184) / Decimal(365) + Decimal(1) + Decimal(181) / Decimal(365)
    got_multi = year_fraction(date(2023, 7, 1), date(2025, 7, 1), DayCountConvention.ACT_ACT_ISDA)
    assert abs(got_multi - expected_multi) < Decimal("1e-25")


def test_act_act_icma_regular_and_stub() -> None:
    # Regular semi-annual period: Jan 15 -> Jul 15, 2024 (182 days) => 182 / (2 * 182) = 0.5
    got = year_fraction(
        date(2024, 1, 15),
        date(2024, 7, 15),
        DayCountConvention.ACT_ACT_ICMA,
        ref_start=date(2024, 1, 15),
        ref_end=date(2024, 7, 15),
        frequency=PaymentFrequency.SEMI_ANNUAL,
    )
    assert got == Decimal("0.5")

    # Short front stub: Mar 1 -> Jul 15 (136 days) within notional Jan 15 -> Jul 15 (182 days)
    got_stub = year_fraction(
        date(2024, 3, 1),
        date(2024, 7, 15),
        DayCountConvention.ACT_ACT_ICMA,
        ref_start=date(2024, 1, 15),
        ref_end=date(2024, 7, 15),
        frequency=PaymentFrequency.SEMI_ANNUAL,
    )
    assert abs(got_stub - Decimal(136) / Decimal(364)) < Decimal("1e-25")


def test_same_date_and_invalid_order() -> None:
    for conv in DayCountConvention:
        assert year_fraction(date(2024, 5, 1), date(2024, 5, 1), conv) == Decimal(0)
        with pytest.raises(InvalidTermSheetError):
            year_fraction(date(2024, 5, 2), date(2024, 5, 1), conv)
