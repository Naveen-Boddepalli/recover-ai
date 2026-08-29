"""Virtual clock (plan.md §11).

"Retry after 6 hours" cannot be demonstrated in a 5-minute pitch on wall-clock
time. Everything downstream — scheduler leases, quiet hours, retry-budget
windows, the attribution window — reads time from here. The executor is the
only component that swaps when running against a real wall clock.
"""

from __future__ import annotations

import datetime as _dt

DAY = 86_400
HOUR = 3_600
MINUTE = 60
IST_OFFSET_MINUTES = 330


class SimClock:
    """Monotonic virtual time in epoch seconds. Advances only on demand."""

    __slots__ = ("_now", "_start")

    def __init__(self, start_epoch: int) -> None:
        self._start = int(start_epoch)
        self._now = int(start_epoch)

    @classmethod
    def from_date(cls, year: int, month: int, day: int) -> SimClock:
        return cls(int(_dt.datetime(year, month, day, tzinfo=_dt.UTC).timestamp()))

    @property
    def start(self) -> int:
        return self._start

    def now(self) -> int:
        return self._now

    def advance(self, seconds: int) -> int:
        if seconds < 0:
            raise ValueError("virtual time is monotonic; cannot advance backwards")
        self._now += int(seconds)
        return self._now

    def advance_to(self, epoch: int) -> int:
        """No-op if `epoch` is in the past — keeps replay loops simple."""
        self._now = max(self._now, int(epoch))
        return self._now

    def elapsed_days(self) -> float:
        return (self._now - self._start) / DAY

    def __repr__(self) -> str:
        return f"SimClock(now={self._now}, {local_iso(self._now)})"


class WallClock:
    """Same interface, real time. `advance` is a no-op (plan.md §11)."""

    def __init__(self) -> None:
        self._start = int(_dt.datetime.now(_dt.UTC).timestamp())

    @property
    def start(self) -> int:
        return self._start

    def now(self) -> int:
        return int(_dt.datetime.now(_dt.UTC).timestamp())

    def advance(self, seconds: int) -> int:  # noqa: ARG002 - interface parity
        return self.now()

    def advance_to(self, epoch: int) -> int:  # noqa: ARG002 - interface parity
        return self.now()


# Calendar helpers live in runtime/timeutil.py so that agent/ can use them
# without importing anything from sim/. Re-exported here for convenience.
from runtime.timeutil import (  # noqa: E402
    days_in_month,
    days_until_day_of_month,
    local_day_of_month,
    local_dt,
    local_hour,
    local_iso,
    local_weekday,
    next_time_at_hour,
)

__all__ = [
    "DAY",
    "HOUR",
    "MINUTE",
    "IST_OFFSET_MINUTES",
    "SimClock",
    "WallClock",
    "days_in_month",
    "days_until_day_of_month",
    "local_day_of_month",
    "local_dt",
    "local_hour",
    "local_iso",
    "local_weekday",
    "next_time_at_hour",
]
