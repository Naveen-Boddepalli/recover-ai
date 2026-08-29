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


# --- Calendar helpers used by the gate and the feature builder --------------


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
