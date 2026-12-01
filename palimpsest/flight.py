# SPDX-License-Identifier: AGPL-3.0-only
"""Translations in flight: how many model calls run at once, and backing off on rate limits.

The server reads and draws one screen at a time (its pipeline's lock), but the model call, the
slow part, runs outside that lock: several screens may be asked at once (`Flight.call`). Their
number is the "Translations at once" setting (`limit`). On a rate limit (HTTP 429, after the
client's own retries), the limit in use (`cap`) is halved for COOL seconds and the call is made
again after a wait, up to RETRIES times; past COOL, the cap grows back by one every STEP
seconds. The player sees one hourglass when the backing off starts, not an error per call.

`count` (calls waiting for their turn or being made) is what the indicator's dots show.
"""

import threading
import time

LIMIT, MOST = 3, 16  # the setting's default and its highest value
COOL = 30.0          # seconds the cap stays lowered after a rate limit
STEP = 10.0          # seconds between two steps back up afterwards
RETRIES = 3          # a call that meets a rate limit is made again this many times
WAITS = (2.0, 5.0, 10.0)  # seconds before each of those


def rate_limited(e):
    """Whether an exception is a rate limit (the API's 429, Claude Code's quota event)."""
    name, text = type(e).__name__, str(e).lower()
    return name == "RateLimitError" or "rate limit" in text or "429" in text or "rate_limit" in text


class Flight:
    def __init__(self, limit=LIMIT, on_count=None, on_backoff=None, clock=time.monotonic, sleep=time.sleep):
        self.limit = self.cap = max(1, min(MOST, int(limit)))
        self.active = 0       # calls being made
        self.waiting = 0      # calls waiting for a free place
        self.cool_until = 0.0
        self.next_step = 0.0
        self.backoffs = 0     # rate limits met, for the journal and the measures
        self.most = 0         # the most calls made at once
        self.on_count, self.on_backoff = on_count, on_backoff
        self.clock, self.sleep = clock, sleep
        self.cond = threading.Condition()

    @property
    def count(self):
        return self.active + self.waiting

    def set_limit(self, limit):
        """The setting changed: the new limit at once (a lowered cap stays lowered until it cools)."""
        with self.cond:
            self.limit = max(1, min(MOST, int(limit)))
            self.cap = min(self.cap, self.limit) if self.clock() < self.cool_until else self.limit
            self.cond.notify_all()

    def room(self):
        """Whether another call would start at once."""
        with self.cond:
            self._recover()
            return self.active + self.waiting < self.cap

    def _recover(self):
        now = self.clock()
        if self.cap < self.limit and now >= self.cool_until and now >= self.next_step:
            self.cap += 1
            self.next_step = now + STEP
            self.cond.notify_all()

    def _told(self):
        if self.on_count is not None:
            self.on_count(self.count)

    def _enter(self):
        with self.cond:
            self.waiting += 1
            self._told()
            while True:
                self._recover()
                if self.active < self.cap:
                    break
                self.cond.wait(timeout=1.0)
            self.waiting -= 1
            self.active += 1
            self.most = max(self.most, self.active)

    def _leave(self, told=True):
        with self.cond:
            self.active -= 1
            self.cond.notify_all()
            if told:
                self._told()

    def _limited(self):
        with self.cond:
            first = self.clock() >= self.cool_until
            self.cap = max(1, self.cap // 2)
            self.cool_until = self.clock() + COOL
            self.next_step = self.cool_until
            self.backoffs += 1
        if first and self.on_backoff is not None:
            self.on_backoff()

    def call(self, fn):
        """`fn()` once a place is free, made again after a wait on a rate limit; its result, or
        the last error."""
        for attempt in range(RETRIES + 1):
            self._enter()
            try:
                return fn()
            except Exception as e:
                if not rate_limited(e) or attempt == RETRIES:
                    raise
                self._limited()
            finally:
                self._leave()
            self.sleep(WAITS[min(attempt, len(WAITS) - 1)])
