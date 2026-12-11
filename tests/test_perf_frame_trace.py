"""FrameTrace: one JSON line per published frame with its stage timings and counts."""

from __future__ import annotations

import json
from pathlib import Path

from zero_ad_eyes.domain.entities import Entity
from zero_ad_eyes.domain.taxonomy import EntityKind
from zero_ad_eyes.domain.world_model import FrameMeta, WorldModel
from zero_ad_eyes.infrastructure.perf.frame_trace import FrameTrace


def test_writes_stage_timings_age_and_counts_per_frame(tmp_path: Path) -> None:
    ticks = iter([0.0, 0.010, 0.010, 0.015])  # infer 10 ms, track 5 ms
    trace = FrameTrace(tmp_path / "t.jsonl", clock=lambda: next(ticks), now=lambda: 2.25)
    with trace.measure("infer"):
        pass
    with trace.measure("track"):
        pass
    entities = (
        Entity(entity_id=1, kind=EntityKind.UNIT),
        Entity(entity_id=2, kind=EntityKind.UNIT, staleness=3),
    )
    meta = FrameMeta(frame_id=7, timestamp=2.0, source="live", width=4, height=4)
    trace.publish(WorldModel(meta=meta, entities=entities))
    trace.close()

    (line,) = (tmp_path / "t.jsonl").read_text(encoding="utf-8").splitlines()
    record = json.loads(line)
    assert record["frame_id"] == 7 and record["age_ms"] == 250.0
    assert record["stages"] == {"infer": 10.0, "track": 5.0}
    assert (record["entities"], record["visible"], record["hud"]) == (2, 1, False)
