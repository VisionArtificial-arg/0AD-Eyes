"""Per-frame trace of a live run (NF6), for finding where each frame's time goes.

``FrameTrace`` is both the pipeline's ``StageProfiler`` and a ``WorldModelSink``: it
collects each stage's duration while a frame is perceived and, when that frame's world
model is published, writes one JSON line:

- ``frame_id`` and ``capture_ts``: the capture clock's id and monotonic time, so gaps in
  ``frame_id`` are frames the decoupled capture dropped while the pipeline was busy;
- ``age_ms``: capture-to-publish latency, what the player actually waits for;
- ``stages``: milliseconds per stage (a stage the pipeline skipped this frame is absent;
  ``sink`` is the previous frame's publish, which runs after its line is written);
- ``entities`` / ``visible``: tracked entities and those seen this frame;
- ``hud``: whether the HUD reading carried any value.

A line per frame keeps the file greppable and lets a crashed run keep what it measured.
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import IO

from zero_ad_eyes.domain.world_model import WorldModel


class FrameTrace:
    """Writes one JSON line of stage timings and counts per published frame."""

    def __init__(
        self,
        path: str | Path,
        *,
        clock: Callable[[], float] = time.perf_counter,
        now: Callable[[], float] = time.monotonic,
    ) -> None:
        self._path = Path(path)
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._file: IO[str] | None = self._path.open("w", encoding="utf-8")
        self._clock = clock
        self._now = now
        self._stages: dict[str, float] = {}

    @property
    def path(self) -> Path:
        return self._path

    @contextmanager
    def measure(self, stage: str) -> Iterator[None]:
        start = self._clock()
        try:
            yield
        finally:
            elapsed = (self._clock() - start) * 1000.0
            self._stages[stage] = self._stages.get(stage, 0.0) + elapsed

    def publish(self, world_model: WorldModel) -> None:
        meta = world_model.meta
        hud = world_model.hud
        record = {
            "frame_id": meta.frame_id,
            "capture_ts": round(meta.timestamp, 4),
            "age_ms": round((self._now() - meta.timestamp) * 1000.0, 2),
            "stages": {name: round(ms, 3) for name, ms in self._stages.items()},
            "entities": len(world_model.entities),
            "visible": sum(1 for e in world_model.entities if e.staleness == 0),
            "events": len(world_model.events),
            "hud": hud is not None
            and (bool(hud.stockpiles) or hud.population is not None or hud.selection is not None),
        }
        self._stages = {}
        if self._file is not None:
            self._file.write(json.dumps(record) + "\n")
            self._file.flush()

    def close(self) -> None:
        if self._file is not None:
            self._file.close()
            self._file = None
