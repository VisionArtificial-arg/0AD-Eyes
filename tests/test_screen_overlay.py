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


def test_segmentation_painter_colours_classes_and_clears_unlabeled() -> None:
    from zero_ad_eyes.interface.screen_overlay import SegmentationPainter

    colors = np.array([[0, 0, 0], [255, 0, 0], [0, 255, 0]], np.uint8)  # RGB per class
    painter = SegmentationPainter(colors, alpha=1.0)
    class_map = np.array([[0, 1], [2, 1]], np.uint8)
    bgra = painter.paint(class_map, 4, 4)  # scaled up by nearest neighbour
    assert bgra.shape == (4, 4, 4)
    assert tuple(bgra[0, 0]) == (0, 0, 0, 0)  # unlabeled: transparent
    assert tuple(bgra[0, 3]) == (0, 0, 255, 255)  # class 1, red, in BGRA
    assert tuple(bgra[3, 0]) == (0, 255, 0, 255)


def test_segmentation_painter_premultiplies_alpha() -> None:
    from zero_ad_eyes.interface.screen_overlay import SegmentationPainter

    colors = np.array([[0, 0, 0], [200, 100, 0]], np.uint8)
    bgra = SegmentationPainter(colors, alpha=0.5).paint(np.ones((1, 1), np.uint8), 1, 1)
    assert tuple(bgra[0, 0]) == (0, 50, 100, 128)
