"""overlay_bgra: only what the annotator drew is opaque; the rest lets the game show."""

from __future__ import annotations

import numpy as np

from zero_ad_eyes.interface.screen_overlay import overlay_bgra


def test_only_annotated_pixels_are_opaque() -> None:
    frame = np.full((4, 6, 3), 50, np.uint8)
    annotated = frame.copy()
    annotated[1, 2] = (0, 0, 255)  # a red box pixel
    bgra = overlay_bgra(frame, annotated)
    assert bgra.shape == (4, 6, 4)
    assert tuple(bgra[1, 2]) == (0, 0, 255, 255)
    assert int(bgra[..., 3].sum()) == 255  # every other pixel fully transparent
    assert int(bgra[0, 0, :3].sum()) == 0  # premultiplied: transparent means black
