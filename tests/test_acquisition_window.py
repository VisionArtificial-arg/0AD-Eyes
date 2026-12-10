"""Tests for the per-window capture backend (A1) — screen-scrapes one named window."""

from __future__ import annotations

import numpy as np
import pytest

from zero_ad_eyes.infrastructure.acquisition import ScreenCaptureSource, WindowRegionGrabber
from zero_ad_eyes.infrastructure.acquisition.screen import CaptureRegion
from zero_ad_eyes.interface.default_config import default_config


class _FakeMss:
    def __init__(self, image: np.ndarray) -> None:
        self._image = image
        self.grabbed_areas: list[dict[str, int]] = []

    def grab(self, area: dict[str, int]) -> np.ndarray:
        self.grabbed_areas.append(area)
        return self._image

    def close(self) -> None:
        pass


def _grabber_with_fake_mss(
    image: np.ndarray, *, region: CaptureRegion, activate_calls: list[str]
) -> tuple[WindowRegionGrabber, _FakeMss]:
    grabber = WindowRegionGrabber(
        "0 A.D.",
        locate=lambda title: region,
        activate=lambda title: activate_calls.append(title),
        is_front=lambda title: True,
    )
    fake = _FakeMss(image)
    grabber._sct = fake  # bypass the lazy mss.MSS() open with the fake
    return grabber, fake


def test_grab_scrapes_the_located_region() -> None:
    image = np.zeros((6, 10, 3), dtype=np.uint8)
    region = CaptureRegion(top=5, left=4, width=10, height=6)
    activate_calls: list[str] = []
    grabber, fake = _grabber_with_fake_mss(image, region=region, activate_calls=activate_calls)

    out = grabber.grab()

    assert np.array_equal(out, image)
    assert fake.grabbed_areas == [region.as_mss()]


def test_grab_activates_the_window_once() -> None:
    image = np.zeros((2, 2, 3), dtype=np.uint8)
    region = CaptureRegion(top=0, left=0, width=2, height=2)
    activate_calls: list[str] = []
    grabber, _fake = _grabber_with_fake_mss(image, region=region, activate_calls=activate_calls)

    grabber.grab()
    grabber.grab()
    grabber.grab()

    assert activate_calls == ["0 A.D."]  # raised to foreground on the first grab only


def test_rejects_empty_title() -> None:
    with pytest.raises(ValueError, match="must not be empty"):
        WindowRegionGrabber("")


def test_from_settings_selects_window_backend() -> None:
    settings = default_config().acquisition.model_copy(
        update={"capture_backend": "window", "window_title": "0 A.D."}
    )

    source = ScreenCaptureSource.from_settings(settings)

    assert isinstance(source._grabber, WindowRegionGrabber)


def test_grab_waits_for_a_minimized_window_to_restore() -> None:
    image = np.zeros((2, 2, 3), dtype=np.uint8)
    minimized = CaptureRegion(top=-32000, left=-32000, width=0, height=0)
    restored = CaptureRegion(top=0, left=0, width=2, height=2)
    regions = [minimized, minimized, restored]
    activate_calls: list[str] = []
    sleeps: list[float] = []
    grabber = WindowRegionGrabber(
        "0 A.D.",
        locate=lambda title: regions.pop(0),
        activate=lambda title: activate_calls.append(title),
        is_front=lambda title: True,
        sleep=sleeps.append,
    )
    fake = _FakeMss(image)
    grabber._sct = fake

    grabber.grab()

    assert fake.grabbed_areas == [restored.as_mss()]
    assert len(activate_calls) == 3  # the first raise, then one per minimized poll
    assert len(sleeps) == 2


def test_grab_gives_up_on_a_window_that_stays_minimized() -> None:
    minimized = CaptureRegion(top=-32000, left=-32000, width=0, height=0)
    grabber = WindowRegionGrabber(
        "0 A.D.",
        locate=lambda title: minimized,
        activate=lambda title: None,
        is_front=lambda title: True,
        sleep=lambda seconds: None,
        restore_timeout_s=1.0,
        restore_poll_s=0.5,
    )

    with pytest.raises(OSError, match="not in front"):
        grabber.grab()


def test_grab_waits_while_another_window_covers_the_target() -> None:
    image = np.zeros((2, 2, 3), dtype=np.uint8)
    region = CaptureRegion(top=0, left=0, width=2, height=2)
    fronts = [False, False, True]
    activate_calls: list[str] = []
    grabber = WindowRegionGrabber(
        "0 A.D.",
        locate=lambda title: region,
        activate=lambda title: activate_calls.append(title),
        is_front=lambda title: fronts.pop(0),
        sleep=lambda seconds: None,
    )
    fake = _FakeMss(image)
    grabber._sct = fake

    grabber.grab()

    assert fake.grabbed_areas == [region.as_mss()]  # one grab, only once it was in front
    assert len(activate_calls) == 3
