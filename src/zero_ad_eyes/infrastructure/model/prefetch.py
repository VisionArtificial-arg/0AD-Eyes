"""Overlap the model with the rest of the frame (NF1 throughput).

The pipeline runs its stages in order, so the GPU sat idle while the CPU tracked,
enriched and drew a frame, and the CPU waited while the GPU segmented the next one (a
traced live run: GPU at 35%, CPU at 31%). ``PrefetchingModel`` wraps any
``PerceptionModel`` and the frame source together: the wrapped source starts inference
of frame N+1 on a worker thread before it hands frame N to the pipeline, and the wrapped
model's ``infer`` returns frame N's already computed detections. PyTorch and OpenCV
release the GIL while they work, so the two threads genuinely run at once.

The pipeline itself is untouched and the detections are the same ones (same model, same
frame); a frame is handed over one inference later, which is the price of the overlap.
A frame the source did not prefetch (or a different image under the same id, e.g. after
a preprocessing step) is inferred on the spot, so correctness never depends on the cache.
"""

from __future__ import annotations

import threading
from collections.abc import Iterator
from concurrent.futures import Future, ThreadPoolExecutor
from typing import Any

from zero_ad_eyes.application.frames import Frame
from zero_ad_eyes.application.ports import FrameSource, PerceptionModel
from zero_ad_eyes.domain.detections import Detections
from zero_ad_eyes.domain.geometry import ScreenBBox


class PrefetchingModel:
    """A ``PerceptionModel`` whose source runs inference one frame ahead."""

    def __init__(self, model: PerceptionModel) -> None:
        self._model = model
        self._lock = threading.Lock()
        # frame_id -> (the image the detections were computed on, the detections)
        self._ready: dict[int, tuple[Any, Detections]] = {}

    def __getattr__(self, name: str) -> Any:  # schema, segment(), ... of the wrapped model
        return getattr(self._model, name)

    def infer(self, frame: Frame, roi: ScreenBBox | None = None) -> Detections:
        with self._lock:
            hit = self._ready.pop(frame.meta.frame_id, None)
        if roi is None and hit is not None and hit[0] is frame.image:
            return hit[1]
        return self._model.infer(frame, roi)

    def wrap_source(self, source: FrameSource) -> FrameSource:
        return _PrefetchSource(source, self)

    def _store(self, frame: Frame, detections: Detections) -> None:
        with self._lock:
            self._ready[frame.meta.frame_id] = (frame.image, detections)


class _PrefetchSource:
    def __init__(self, source: FrameSource, owner: PrefetchingModel) -> None:
        self._source = source
        self._owner = owner

    def frames(self) -> Iterator[Frame]:
        executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="infer")
        pending: tuple[Frame, Future[Detections]] | None = None
        try:
            for frame in self._source.frames():
                future = executor.submit(self._owner._model.infer, frame)
                if pending is not None:
                    yield self._ready(*pending)
                pending = (frame, future)
            if pending is not None:
                yield self._ready(*pending)
        finally:
            executor.shutdown(wait=True, cancel_futures=True)

    def _ready(self, frame: Frame, future: Future[Detections]) -> Frame:
        self._owner._store(frame, future.result())
        return frame
