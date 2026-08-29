"""Calendar helpers shared by the policy gate, the feature builder, and the sim.

These are pure date arithmetic — no world state, no ground truth — so they live
in `runtime/` where `agent/` can import them. `agent/` must never import
`sim.*` (tests/test_no_oracle_leak.py), and quiet-hours enforcement needs local
time, so the split matters.
"""

from __future__ import annotations

import datetime as _dt

DAY = 86_400
HOUR = 3_600
MINUTE = 60
IST_OFFSET_MINUTES = 330


def local_dt(epoch: int, tz_offset_minutes: int = IST_OFFSET_MINUTES) -> _dt.datetime:
    return _dt.datetime.fromtimestamp(epoch + tz_offset_minutes * 60, tz=_dt.UTC)


def local_hour(epoch: int, tz_offset_minutes: int = IST_OFFSET_MINUTES) -> int:
    return local_dt(epoch, tz_offset_minutes).hour


def local_day_of_month(epoch: int, tz_offset_minutes: int = IST_OFFSET_MINUTES) -> int:
    return local_dt(epoch, tz_offset_minutes).day


def local_weekday(epoch: int, tz_offset_minutes: int = IST_OFFSET_MINUTES) -> int:
    return local_dt(epoch, tz_offset_minutes).weekday()


def local_iso(epoch: int, tz_offset_minutes: int = IST_OFFSET_MINUTES) -> str:
    return local_dt(epoch, tz_offset_minutes).strftime("%Y-%m-%d %H:%M:%S")


def days_in_month(epoch: int, tz_offset_minutes: int = IST_OFFSET_MINUTES) -> int:
    d = local_dt(epoch, tz_offset_minutes)
    nxt = (d.replace(day=28) + _dt.timedelta(days=4)).replace(day=1)
    return (nxt - _dt.timedelta(days=1)).day


def days_until_day_of_month(
    epoch: int, target_dom: int, tz_offset_minutes: int = IST_OFFSET_MINUTES
) -> int:
    """Whole days from `epoch` forward to the next occurrence of `target_dom`.

    Clamps the target to the length of the month it lands in, so a target of
    31 still resolves in February.
    """
    d = local_dt(epoch, tz_offset_minutes)
    for ahead in range(0, 62):
        cand = d + _dt.timedelta(days=ahead)
        dim = days_in_month(int(cand.timestamp()) - tz_offset_minutes * 60, tz_offset_minutes)
        if cand.day == min(target_dom, dim):
            return ahead
    return 31


def next_time_at_hour(epoch: int, hour: int, tz_offset_minutes: int = IST_OFFSET_MINUTES) -> int:
    """Next epoch at which local time is exactly `hour`:00 (today or tomorrow)."""
    d = local_dt(epoch, tz_offset_minutes)
    target = d.replace(hour=hour, minute=0, second=0, microsecond=0)
    if target <= d:
        target += _dt.timedelta(days=1)
    return int(target.timestamp()) - tz_offset_minutes * 60
