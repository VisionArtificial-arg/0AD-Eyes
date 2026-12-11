"""BackgroundHudReader: OCR off the frame loop, latest finished reading per frame."""

from __future__ import annotations

import threading

import numpy as np

from zero_ad_eyes.application.frames import Frame
from zero_ad_eyes.domain.hud import HudState
from zero_ad_eyes.domain.taxonomy import Phase
from zero_ad_eyes.domain.world_model import FrameMeta
from zero_ad_eyes.infrastructure.hud.background import BackgroundHudReader


def _frame(i: int) -> Frame:
    return Frame(
        image=np.zeros((2, 2, 3), np.uint8),
        meta=FrameMeta(frame_id=i, timestamp=float(i), source="live", width=2, height=2),
    )


class _GatedReader:
    """Blocks until released, then reports which frame it read (as the phase)."""

    def __init__(self) -> None:
        self.release = threading.Event()
        self.calls: list[int] = []

    def read(self, frame: Frame, _calibration: object) -> HudState:
        self.calls.append(frame.meta.frame_id)
        self.release.wait(timeout=2.0)
        return HudState(phase=Phase.TOWN)


def test_returns_unknown_until_first_read_finishes_then_latest() -> None:
    clock = [0.0]
    inner = _GatedReader()
    reader = BackgroundHudReader(inner, interval_s=1.0, clock=lambda: clock[0])
    assert reader.read(_frame(0), None) == HudState()  # type: ignore[arg-type]
    assert reader.read(_frame(1), None) == HudState()  # type: ignore[arg-type]  # still running
    inner.release.set()
    reader._pending.result(timeout=2.0)  # type: ignore[union-attr]
    assert reader.read(_frame(2), None).phase is Phase.TOWN  # type: ignore[arg-type]
    assert inner.calls == [0]  # one read in flight at a time, and not before the interval


def test_starts_next_read_on_newest_frame_after_interval() -> None:
    clock = [0.0]
    inner = _GatedReader()
    inner.release.set()
    reader = BackgroundHudReader(inner, interval_s=1.0, clock=lambda: clock[0])
    reader.read(_frame(0), None)  # type: ignore[arg-type]
    reader._pending.result(timeout=2.0)  # type: ignore[union-attr]
    clock[0] = 0.5
    reader.read(_frame(5), None)  # type: ignore[arg-type]  # too soon: no new read
    clock[0] = 1.2
    reader.read(_frame(9), None)  # type: ignore[arg-type]
    reader._pending.result(timeout=2.0)  # type: ignore[union-attr]
    assert inner.calls == [0, 9]
