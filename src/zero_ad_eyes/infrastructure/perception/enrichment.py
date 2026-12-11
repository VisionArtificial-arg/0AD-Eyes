"""Classical entity enrichment (EPIC E → G) behind the ``EntityEnricher`` port.

Reads each tracked entity's crop from the frame to fill the attributes the detector
and tracker leave absent:

- **ownership** (E3) via player-colour segmentation (:mod:`.ownership`);
- **health** (E4) via health-bar fill fraction (:mod:`.health`);
- **selected** (E5) via the selection-ring cue (:mod:`.state`).

Fill-if-absent, per the port contract: a field already set by a more authoritative
source (e.g. a learned model's ownership) is never overwritten — only ``UNKNOWN`` /
``None`` fields are filled, and ``selected`` is OR-ed with the pixel cue. Entities
with no screen box are returned untouched (there is nothing to read).

Everything here is ``Provenance.CLASSICAL`` and deliberately coarse; it fills gaps,
it does not adjudicate against confident learned values.
"""

from __future__ import annotations

from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from typing import Any

from zero_ad_eyes.application.frames import Frame
from zero_ad_eyes.application.settings import (
    HealthReadSettings,
    PerceptionSettings,
    StateCueSettings,
)
from zero_ad_eyes.domain.entities import Entity
from zero_ad_eyes.domain.taxonomy import Ownership

from .health import read_health
from .ownership import assign_ownership
from .palette import PlayerPalette
from .state import detect_selection


class ClassicalEntityEnricher:
    """Fill ownership/health/selection onto tracked entities from pixels."""

    def __init__(
        self,
        *,
        ownership_palette: PlayerPalette,
        ownership_min_fraction: float,
        health: HealthReadSettings,
        state: StateCueSettings,
        max_workers: int = 8,
    ) -> None:
        self._ownership_palette = ownership_palette
        self._ownership_min_fraction = ownership_min_fraction
        self._health = health
        self._state = state
        # Each entity's crop is read-only and independent of every other entity's, so
        # this is embarrassingly parallel; cv2's colour-space/threshold calls release
        # the GIL, so threads (not processes) already parallelise the CPU work without
        # pickling the frame across a process boundary.
        self._executor = ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="enrich")
        # entity id -> (ownership, health) last read from that entity's own pixels
        self._last_read: dict[int, tuple[Ownership, Any]] = {}

    @classmethod
    def from_settings(cls, settings: PerceptionSettings) -> ClassicalEntityEnricher:
        """Construct from pure config (Approach B): build the cv2 palette at the boundary."""

        return cls(
            ownership_palette=PlayerPalette.from_settings(settings.ownership_palette),
            ownership_min_fraction=settings.ownership_min_fraction,
            health=settings.health,
            state=settings.state,
        )

    def enrich(self, entities: Sequence[Entity], frame: Frame) -> tuple[Entity, ...]:
        """Read pixels only for entities seen this frame (``staleness == 0``).

        A remembered entity the tracker did not match this frame is not on screen where
        its box says (it moved, left the view or is fogged), so its crop would describe
        something else. It keeps what was last read from its own pixels instead, and the
        per-frame cost scales with what is visible, not with the tracker's memory.
        """

        fresh = [entity for entity in entities if entity.staleness == 0]
        if len(fresh) < 2:
            read = [self._enrich_one(entity, frame) for entity in fresh]
        else:
            futures = [self._executor.submit(self._enrich_one, entity, frame) for entity in fresh]
            read = [future.result() for future in futures]
        by_id = {entity.entity_id: entity for entity in read}
        for entity in read:
            self._last_read[entity.entity_id] = (entity.ownership, entity.health)
        out = tuple(by_id.get(e.entity_id) or self._remembered(e) for e in entities)
        alive = {entity.entity_id for entity in entities}
        for entity_id in [k for k in self._last_read if k not in alive]:
            del self._last_read[entity_id]
        return out

    def _remembered(self, entity: Entity) -> Entity:
        """A stale entity with the attributes last read from its own pixels (fill-if-absent)."""

        last = self._last_read.get(entity.entity_id)
        if last is None:
            return entity
        ownership, health = last
        update: dict[str, Any] = {}
        if entity.ownership is Ownership.UNKNOWN and ownership is not Ownership.UNKNOWN:
            update["ownership"] = ownership
        if entity.health is None and health is not None:
            update["health"] = health
        return entity.model_copy(update=update) if update else entity

    def _enrich_one(self, entity: Entity, frame: Frame) -> Entity:
        bbox = entity.screen_bbox
        if bbox is None:
            return entity

        update: dict[str, Any] = {}

        if entity.ownership is Ownership.UNKNOWN:
            owner, _coverage = assign_ownership(
                frame, bbox, self._ownership_palette, self._ownership_min_fraction
            )
            if owner is not Ownership.UNKNOWN:
                update["ownership"] = owner

        if entity.health is None:
            health = read_health(
                frame,
                bbox,
                max_offset=self._health.max_offset,
                s_min=self._health.s_min,
                v_min=self._health.v_min,
                min_run=self._health.min_run,
            )
            if health is not None:
                update["health"] = health

        sel = self._state.selection
        if not entity.selected and detect_selection(
            frame, bbox, sel.thickness, sel.brightness, sel.min_fraction
        ):
            update["selected"] = True

        return entity.model_copy(update=update) if update else entity
