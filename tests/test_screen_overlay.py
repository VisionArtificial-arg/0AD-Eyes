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


def test_camera_motion_measures_a_pan_and_the_painter_follows_it() -> None:
    from zero_ad_eyes.interface.screen_overlay import CameraMotion, SegmentationPainter

    rng = np.random.default_rng(0)
    scene = rng.integers(0, 255, size=(1080, 1920 + 64, 3), dtype=np.uint8)
    scene = np.ascontiguousarray(np.repeat(np.repeat(scene[::8, ::8], 8, 0), 8, 1)[:1080, :1984])
    seen, now = scene[:, 32 : 32 + 1920], scene[:, 0:1920]  # camera pans: content moves +32 px
    fx, fy = CameraMotion().shift(np.ascontiguousarray(seen), np.ascontiguousarray(now))
    assert abs(fx * 1920 - 32) < 4 and abs(fy * 1080) < 4

    colors = np.array([[0, 0, 0], [255, 0, 0]], np.uint8)
    class_map = np.zeros((10, 20), np.uint8)
    class_map[:, 5] = 1  # one column of class 1
    moved = SegmentationPainter(colors, 1.0).paint(class_map, 20, 10, shift=(3 / 20, 0.0))
    assert moved[0, 8, 3] == 255 and moved[0, 5, 3] == 0  # the column moved 3 px right


def test_legend_lists_classes_on_screen_and_keeps_the_button_clear() -> None:
    from zero_ad_eyes.interface.screen_overlay import SegmentationPainter

    colors = np.array([[0, 0, 0], [255, 0, 0], [0, 255, 0]], np.uint8)
    painter = SegmentationPainter(colors, 1.0, names={0: "unlabeled", 1: "grass", 2: "tree"})
    class_map = np.ones((90, 160), np.uint8)
    class_map[:30] = 2
    bgra = painter.paint(class_map, 640, 360)
    assert painter._classes_on_screen(class_map)[0][0] == 1  # the most common class first
    assert int(bgra[50, 640 - 100, 3]) == 0  # the model button area is not painted
    assert int(bgra[90, 640 - 100, 3]) > 0  # the legend panel is drawn under it
    assert tuple(bgra[200, 10]) == (0, 0, 255, 255)  # elsewhere: class colours (grass, red)
    assert tuple(bgra[60, 10]) == (0, 255, 0, 255)  # the top rows are tree (green)
