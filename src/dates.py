"""Deterministic date arithmetic for insurance waiting periods (Block 5).

Never let an LLM do calendar math! Code calculates elapsed days, clearance date,
and whether a waiting period has passed as of `event_date` (or `as_of_date`).
"""

import calendar
from dataclasses import dataclass
from datetime import date, timedelta


@dataclass(frozen=True)
class WaitingPeriodCheck:
    policy_start: date
    event_date: date
    waiting_months: int | None
    waiting_days: int | None
    clearance_date: date
    elapsed_days: int
    cleared: bool
    remaining_days: int


def add_months(d: date, months: int) -> date:
    """Add calendar months accurately, clamping month-end days (e.g. Jan 31 + 1m = Feb 28/29)."""
    total = (d.month - 1) + months
    year = d.year + total // 12
    month = (total % 12) + 1
    last_day = calendar.monthrange(year, month)[1]
    return date(year, month, min(d.day, last_day))


def check_waiting_period(
    policy_start: date,
    event_date: date,
    *,
    waiting_months: int | None = None,
    waiting_days: int | None = None,
) -> WaitingPeriodCheck:
    """Check whether a waiting period has been satisfied by `event_date`."""
    if waiting_months is None and waiting_days is None:
        raise ValueError("Provide waiting_months or waiting_days")

    clearance = policy_start
    if waiting_months is not None:
        clearance = add_months(clearance, waiting_months)
    if waiting_days is not None:
        clearance = clearance + timedelta(days=waiting_days)

    elapsed = (event_date - policy_start).days
    remaining = max(0, (clearance - event_date).days)
    return WaitingPeriodCheck(
        policy_start=policy_start,
        event_date=event_date,
        waiting_months=waiting_months,
        waiting_days=waiting_days,
        clearance_date=clearance,
        elapsed_days=elapsed,
        cleared=event_date >= clearance,
        remaining_days=remaining,
    )
