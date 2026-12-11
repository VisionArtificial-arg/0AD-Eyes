"""PrefetchingModel: inference runs one frame ahead, with the same detections."""

from __future__ import annotations

import threading
from collections.abc import Iterator

import numpy as np

from zero_ad_eyes.application.frames import Frame
from zero_ad_eyes.domain.detections import Detections
from zero_ad_eyes.domain.world_model import FrameMeta
from zero_ad_eyes.infrastructure.model.prefetch import PrefetchingModel


def _frame(i: int) -> Frame:
    return Frame(
        image=np.full((2, 2, 3), i, np.uint8),
        meta=FrameMeta(frame_id=i, timestamp=float(i), source="t", width=2, height=2),
    )


class _Source:
    def frames(self) -> Iterator[Frame]:
        yield from (_frame(i) for i in range(4))


class _Model:
    def __init__(self) -> None:
        self.calls: list[tuple[int, str]] = []

    def infer(self, frame: Frame, roi: object = None) -> Detections:
        self.calls.append((frame.meta.frame_id, threading.current_thread().name))
        return Detections(frame_id=frame.meta.frame_id, items=())


def test_each_frame_is_inferred_once_ahead_and_returned_in_order() -> None:
    inner = _Model()
    model = PrefetchingModel(inner)
    seen = []
    for frame in model.wrap_source(_Source()).frames():
        seen.append(model.infer(frame).frame_id)
    assert seen == [0, 1, 2, 3]
    assert sorted(fid for fid, _ in inner.calls) == [0, 1, 2, 3]  # no double inference
    assert all(name.startswith("infer") for _, name in inner.calls)  # on the worker thread


def test_a_frame_that_was_not_prefetched_is_inferred_on_the_spot() -> None:
    inner = _Model()
    model = PrefetchingModel(inner)
    assert model.infer(_frame(9)).frame_id == 9
    assert inner.calls[0][1] == threading.current_thread().name
