"""Live HUD reading off the frame loop (EPIC C, live performance).

Tesseract OCR of the top bar and selection panel takes seconds per frame, while the
numbers it reads (resources, population, phase) change over seconds. ``BackgroundHudReader``
wraps any ``HudReader`` so a live run keeps its frame rate: at most one read runs at a
time on a worker thread, a new one starts on the newest frame once ``interval_s`` has
passed since the last one began, and every frame gets the latest finished reading
(an empty, unknown ``HudState`` until the first one lands).

Only the live composition root uses it. Offline replay and eval keep reading every
frame synchronously, so a recording always yields the same world models (NF5).
"""

from __future__ import annotations

import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor

from zero_ad_eyes.application.frames import Frame
from zero_ad_eyes.application.ports import HudReader
from zero_ad_eyes.domain.calibration import Calibration
from zero_ad_eyes.domain.hud import HudState

from ..acquisition.timing import Clock


class BackgroundHudReader:
    """A ``HudReader`` that never blocks the frame loop on OCR."""

    def __init__(
        self, inner: HudReader, *, interval_s: float, clock: Clock = time.monotonic
    ) -> None:
        if interval_s < 0.0:
            raise ValueError("interval_s must be >= 0")
        self._inner = inner
        self._interval_s = interval_s
        self._clock = clock
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="hud")
        self._lock = threading.Lock()
        self._pending: Future[HudState] | None = None
        self._started_at: float | None = None
        self._latest = HudState()

    def read(self, frame: Frame, calibration: Calibration) -> HudState:
        with self._lock:
            if self._pending is not None and self._pending.done():
                try:
                    self._latest = self._pending.result()
                except Exception:  # noqa: BLE001 - a failed read keeps the last good one
                    pass
                self._pending = None
            now = self._clock()
            due = self._started_at is None or now - self._started_at >= self._interval_s
            if self._pending is None and due:
                self._started_at = now
                self._pending = self._executor.submit(self._inner.read, frame, calibration)
            return self._latest

    def close(self) -> None:
        self._executor.shutdown(wait=False, cancel_futures=True)
