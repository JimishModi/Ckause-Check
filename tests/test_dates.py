from datetime import date

import pytest

from src.dates import add_months, check_waiting_period


def test_add_months_basic_and_year_rollover():
    assert add_months(date(2025, 1, 15), 1) == date(2025, 2, 15)
    assert add_months(date(2025, 11, 10), 3) == date(2026, 2, 10)
    assert add_months(date(2022, 1, 1), 36) == date(2025, 1, 1)


def test_add_months_clamps_month_end_and_leap_year():
    assert add_months(date(2025, 1, 31), 1) == date(2025, 2, 28)
    assert add_months(date(2024, 1, 31), 1) == date(2024, 2, 29)
    assert add_months(date(2024, 2, 29), 12) == date(2025, 2, 28)


def test_check_waiting_period_months_not_cleared():
    chk = check_waiting_period(date(2025, 1, 1), date(2026, 6, 1), waiting_months=36)
    assert chk.clearance_date == date(2028, 1, 1)
    assert chk.cleared is False
    assert chk.elapsed_days == (date(2026, 6, 1) - date(2025, 1, 1)).days
    assert chk.remaining_days == (date(2028, 1, 1) - date(2026, 6, 1)).days


def test_check_waiting_period_exact_boundary_is_cleared():
    chk = check_waiting_period(date(2022, 6, 15), date(2025, 6, 15), waiting_months=36)
    assert chk.clearance_date == date(2025, 6, 15)
    assert chk.cleared is True
    assert chk.remaining_days == 0


def test_check_waiting_period_days():
    assert check_waiting_period(date(2026, 1, 1), date(2026, 1, 15), waiting_days=30).cleared is False
    chk_ok = check_waiting_period(date(2026, 1, 1), date(2026, 1, 31), waiting_days=30)
    assert chk_ok.clearance_date == date(2026, 1, 31)
    assert chk_ok.cleared is True
    assert chk_ok.remaining_days == 0


def test_check_waiting_period_requires_duration():
    with pytest.raises(ValueError, match="waiting_months or waiting_days"):
        check_waiting_period(date(2025, 1, 1), date(2025, 2, 1))
