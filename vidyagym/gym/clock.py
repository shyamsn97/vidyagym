"""The elastic decision clock, ported from rtgym (MIT; see vidyagym/vendor/rtgym).

Each period has a nominal length. A period that starts late is absorbed by starting the next
one where the schedule says, so the following periods are shorter; once a period starts more
than `max_overrun` periods late, the schedule restarts from now and the period is `late`.
"""

from __future__ import annotations

import time

SPIN_S = 0.002
"""Sleep until this close to a deadline, then spin: `time.sleep` alone overshoots by up to a
millisecond or more (notably on Windows)."""


def now() -> float:
    return time.perf_counter()


def sleep_until(deadline: float) -> None:
    remaining = deadline - now()
    if remaining > SPIN_S:
        time.sleep(remaining - SPIN_S)
    while now() < deadline:
        pass


class ElasticClock:
    """`begin()` at the start of every period; `t_capture` and `t_end` are its deadlines."""

    def __init__(self, period: float, capture_at: float = 1.0, max_overrun: float = 1.0):
        self.period = period
        self.capture_offset = capture_at * period
        self.timeout = max_overrun * period
        self.t_start = self.t_capture = self.t_end = 0.0
        self.initialized = False
        self.waiting = False

    def initialize(self) -> None:
        """Fake a previous period that ends now (rtgym `_initialize_time`)."""

        start = now() - self.period
        self._set(start)
        self.initialized = True

    def wait(self) -> None:
        """The next `begin()` restarts the schedule without counting the gap as late."""

        self.waiting = True

    def begin(self) -> bool:
        """Start a period (rtgym `_update_timestamps`); returns whether it broke the schedule."""

        if not self.initialized:
            self.initialize()
        t = now()
        late = False
        if self.waiting:
            self.waiting = False
            start = t
        elif t < self.t_end + self.timeout:
            start = self.t_end
        else:
            late = True
            start = t
        self._set(start)
        return late

    def _set(self, start: float) -> None:
        self.t_start = start
        self.t_capture = start + self.capture_offset
        self.t_end = start + self.period
