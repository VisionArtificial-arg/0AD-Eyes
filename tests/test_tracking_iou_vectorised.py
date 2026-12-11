"""The vectorised IoU matrix equals the scalar ``iou`` on every pair (perf refactor guard)."""

from __future__ import annotations

import numpy as np

from zero_ad_eyes.domain.geometry import ScreenBBox
from zero_ad_eyes.infrastructure.tracking.association import iou, iou_matrix


def _random_boxes(rng: np.random.Generator, n: int) -> list[ScreenBBox]:
    xy = rng.uniform(0, 200, size=(n, 2))
    wh = rng.uniform(0, 60, size=(n, 2))  # includes near-degenerate boxes
    return [ScreenBBox(x=x, y=y, width=w, height=h) for (x, y), (w, h) in zip(xy, wh, strict=True)]


def test_iou_matrix_matches_scalar_iou() -> None:
    rng = np.random.default_rng(0)
    tracks, dets = _random_boxes(rng, 40), _random_boxes(rng, 35)
    matrix = iou_matrix(tracks, dets)
    expected = np.array([[iou(t, d) for d in dets] for t in tracks])
    assert matrix.shape == (40, 35)
    np.testing.assert_allclose(matrix, expected, rtol=0, atol=1e-12)


def test_iou_matrix_handles_empty_sides() -> None:
    box = [ScreenBBox(x=0, y=0, width=1, height=1)]
    assert iou_matrix([], box).shape == (0, 1)
    assert iou_matrix(box, []).shape == (1, 0)
