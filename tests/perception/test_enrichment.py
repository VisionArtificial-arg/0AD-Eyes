"""EntityEnricher — classical ownership/health/selection fill-if-absent (EPIC E → G)."""

from __future__ import annotations

import cv2
import numpy as np

from zero_ad_eyes.application.frames import Frame
from zero_ad_eyes.application.ports import EntityEnricher
from zero_ad_eyes.application.settings import (
    ConstructionCueSettings,
    GarrisonCueSettings,
    HealthReadSettings,
    SelectionCueSettings,
    StateCueSettings,
)
from zero_ad_eyes.domain.entities import Entity
from zero_ad_eyes.domain.geometry import ScreenBBox
from zero_ad_eyes.domain.taxonomy import EntityKind, Ownership
from zero_ad_eyes.domain.world_model import FrameMeta
from zero_ad_eyes.infrastructure.perception.enrichment import ClassicalEntityEnricher
from zero_ad_eyes.infrastructure.perception.palette import HsvBand, PlayerColor, PlayerPalette

BLUE = (200, 40, 40)  # lands in the SELF hue band (see perception/test_ownership)


def _enricher() -> ClassicalEntityEnricher:
    """The enricher wired with the historical defaults, spelled out explicitly."""

    return ClassicalEntityEnricher(
        ownership_palette=PlayerPalette(
            colors=(
                PlayerColor(
                    name="blue",
                    ownership=Ownership.SELF,
                    bands=(HsvBand(h_lo=100, h_hi=130, s_lo=70, s_hi=255, v_lo=50, v_hi=255),),
                ),
                PlayerColor(
                    name="green",
                    ownership=Ownership.ALLY,
                    bands=(HsvBand(h_lo=45, h_hi=85, s_lo=70, s_hi=255, v_lo=50, v_hi=255),),
                ),
                PlayerColor(
                    name="red",
                    ownership=Ownership.ENEMY,
                    bands=(
                        HsvBand(h_lo=0, h_hi=10, s_lo=70, s_hi=255, v_lo=50, v_hi=255),
                        HsvBand(h_lo=170, h_hi=179, s_lo=70, s_hi=255, v_lo=50, v_hi=255),
                    ),
                ),
                PlayerColor(
                    name="yellow",
                    ownership=Ownership.GAIA,
                    bands=(HsvBand(h_lo=22, h_hi=34, s_lo=70, s_hi=255, v_lo=50, v_hi=255),),
                ),
            )
        ),
        ownership_min_fraction=0.02,
        ownership_retry_frames=15,
        health=HealthReadSettings(max_offset=20, s_min=60, v_min=60, min_run=0.15),
        state=StateCueSettings(
            selection=SelectionCueSettings(thickness=3, brightness=200, min_fraction=0.4),
            construction=ConstructionCueSettings(
                edge_density_min=0.12, canny_lo=60.0, canny_hi=180.0
            ),
            garrison=GarrisonCueSettings(
                top_fraction=0.35,
                brightness=200,
                max_saturation=70,
                min_badge_area=6,
                max_badge_width_fraction=0.5,
            ),
        ),
    )


def _frame_with_box() -> Frame:
    image = np.zeros((90, 120, 3), dtype=np.uint8)
    cv2.rectangle(image, (10, 10), (50, 50), BLUE, -1)
    return Frame(
        image=image,
        meta=FrameMeta(frame_id=1, timestamp=1.0, source="test", width=120, height=90),
    )


def _entity(**kwargs: object) -> Entity:
    base: dict[str, object] = {
        "entity_id": 0,
        "kind": EntityKind.UNIT,
        "screen_bbox": ScreenBBox(x=10, y=10, width=40, height=40),
    }
    base.update(kwargs)
    return Entity(**base)


def test_enricher_conforms_to_port() -> None:
    assert isinstance(_enricher(), EntityEnricher)


def test_fills_ownership_when_unknown() -> None:
    enriched = _enricher().enrich((_entity(ownership=Ownership.UNKNOWN),), _frame_with_box())
    assert enriched[0].ownership is Ownership.SELF


def test_does_not_clobber_existing_ownership() -> None:
    # A confident prior owner (e.g. from a learned model) must survive enrichment.
    enriched = _enricher().enrich((_entity(ownership=Ownership.ENEMY),), _frame_with_box())
    assert enriched[0].ownership is Ownership.ENEMY


def test_entity_without_bbox_is_returned_untouched() -> None:
    entity = Entity(entity_id=7, kind=EntityKind.UNIT)
    enriched = _enricher().enrich((entity,), _frame_with_box())
    assert enriched[0] is entity


def test_unknown_stays_unknown_on_black_frame() -> None:
    black = Frame(
        image=np.zeros((90, 120, 3), dtype=np.uint8),
        meta=FrameMeta(frame_id=1, timestamp=1.0, source="test", width=120, height=90),
    )
    enriched = _enricher().enrich((_entity(ownership=Ownership.UNKNOWN),), black)
    assert enriched[0].ownership is Ownership.UNKNOWN  # honest "cannot tell", no fabrication
    assert enriched[0].health is None


def _blank_frame() -> Frame:
    return Frame(
        image=np.zeros((90, 120, 3), dtype=np.uint8),
        meta=FrameMeta(frame_id=2, timestamp=2.0, source="test", width=120, height=90),
    )


def test_stale_entity_keeps_what_its_own_pixels_said() -> None:
    # Seen: ownership is read from the blue box. Then unseen (staleness 1) over a blank
    # frame: its crop no longer shows it, so it keeps the last reading instead of losing it.
    enricher = _enricher()
    seen = enricher.enrich((_entity(),), _frame_with_box())
    assert seen[0].ownership is Ownership.SELF
    stale = enricher.enrich((_entity(staleness=1),), _blank_frame())
    assert stale[0].ownership is Ownership.SELF


def test_stale_entity_crop_is_not_read() -> None:
    # A remembered entity is never measured: a blue box under its stale bbox must not
    # give it an owner it was never observed with.
    stale = _enricher().enrich((_entity(staleness=3),), _frame_with_box())
    assert stale[0].ownership is Ownership.UNKNOWN


def test_shared_frame_hsv_gives_the_same_readings() -> None:
    # The enricher converts the frame to HSV once and slices it; every reader must
    # return exactly what converting its own crop gave.
    from zero_ad_eyes.infrastructure.perception.health import read_health
    from zero_ad_eyes.infrastructure.perception.ownership import assign_ownership
    from zero_ad_eyes.infrastructure.perception.state import detect_selection

    rng = np.random.default_rng(1)
    image = rng.integers(0, 256, size=(90, 120, 3), dtype=np.uint8)
    cv2.rectangle(image, (10, 10), (50, 50), BLUE, -1)
    cv2.line(image, (12, 6), (40, 6), (40, 220, 40), 3)  # a green health bar above it
    frame = Frame(
        image=image, meta=FrameMeta(frame_id=3, timestamp=3.0, source="t", width=120, height=90)
    )
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    box = ScreenBBox(x=10, y=10, width=40, height=40)
    palette = _enricher()._ownership_palette
    assert assign_ownership(frame, box, palette, 0.02) == assign_ownership(
        frame, box, palette, 0.02, hsv=hsv
    )
    plain = read_health(frame, box, max_offset=20, s_min=60, v_min=60, min_run=0.15)
    shared = read_health(frame, box, max_offset=20, s_min=60, v_min=60, min_run=0.15, hsv=hsv)
    assert plain == shared
    assert detect_selection(frame, box, 3, 200, 0.4) == detect_selection(
        frame, box, 3, 200, 0.4, hsv=hsv
    )


def test_ownership_is_read_once_per_entity_and_carried() -> None:
    # Owner read from the blue box; next frame the same (still visible) entity sits over
    # a blank frame: the owner is carried, while health/selection are read afresh.
    enricher = _enricher()
    first = enricher.enrich((_entity(),), _frame_with_box())
    assert first[0].ownership is Ownership.SELF
    again = enricher.enrich((_entity(),), _blank_frame())
    assert again[0].ownership is Ownership.SELF


def test_unowned_entity_is_remeasured_only_every_retry_frames() -> None:
    # Blank pixels give no owner; the entity is then left alone for retry-1 frames and
    # measured again on the retry-th, which now finds the blue box.
    enricher = _enricher()  # ownership_retry_frames=15
    enricher.enrich((_entity(),), _blank_frame())
    for _ in range(14):
        assert enricher.enrich((_entity(),), _frame_with_box())[0].ownership is Ownership.UNKNOWN
    assert enricher.enrich((_entity(),), _frame_with_box())[0].ownership is Ownership.SELF
