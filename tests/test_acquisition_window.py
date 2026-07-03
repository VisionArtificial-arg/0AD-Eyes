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
