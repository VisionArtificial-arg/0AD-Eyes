"""Data association for multi-object tracking (REQUIREMENTS.md G1, CV-15/CV-16).

Greedy IoU / nearest-neighbour matching between the tracks carried from the previous
frame and the detections of the current frame. Deliberately dependency-light: a
small numpy IoU matrix plus a greedy assignment, so no scipy/Hungarian is needed
(the greedy solver is deterministic and adequate for the RTS entity densities we
target; it can be swapped for a full assignment later without touching callers).

All geometry is expressed in screen pixels via the domain ``ScreenBBox``; the module
knows nothing about tracks or entities, only boxes — keeping association reusable.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from zero_ad_eyes.domain.geometry import ScreenBBox


def iou(a: ScreenBBox, b: ScreenBBox) -> float:
    """Intersection-over-union of two axis-aligned screen boxes, in [0, 1]."""

    ax2, ay2 = a.x + a.width, a.y + a.height
    bx2, by2 = b.x + b.width, b.y + b.height

    inter_w = max(0.0, min(ax2, bx2) - max(a.x, b.x))
    inter_h = max(0.0, min(ay2, by2) - max(a.y, b.y))
    intersection = inter_w * inter_h
    if intersection <= 0.0:
        return 0.0

    union = a.area + b.area - intersection
    if union <= 0.0:
        return 0.0
    return intersection / union


def _boxes(boxes: Sequence[ScreenBBox]) -> np.ndarray:
    """``(n, 4)`` array of ``x0, y0, x1, y1``."""

    return np.array(
        [(b.x, b.y, b.x + b.width, b.y + b.height) for b in boxes], dtype=np.float64
    ).reshape(-1, 4)


def iou_matrix(tracks: Sequence[ScreenBBox], detections: Sequence[ScreenBBox]) -> np.ndarray:
    """Row = track, column = detection; entry = IoU. Shape ``(len(t), len(d))``.

    Vectorised over all pairs (the same arithmetic as :func:`iou`): with hundreds of
    remembered tracks a per-pair Python loop cost tens of milliseconds per frame.
    """

    t, d = _boxes(tracks), _boxes(detections)
    if len(t) == 0 or len(d) == 0:
        return np.zeros((len(t), len(d)), dtype=np.float64)
    inter_w = np.clip(
        np.minimum(t[:, None, 2], d[None, :, 2]) - np.maximum(t[:, None, 0], d[None, :, 0]),
        0.0,
        None,
    )
    inter_h = np.clip(
        np.minimum(t[:, None, 3], d[None, :, 3]) - np.maximum(t[:, None, 1], d[None, :, 1]),
        0.0,
        None,
    )
    intersection = inter_w * inter_h
    area_t = (t[:, 2] - t[:, 0]) * (t[:, 3] - t[:, 1])
    area_d = (d[:, 2] - d[:, 0]) * (d[:, 3] - d[:, 1])
    union = area_t[:, None] + area_d[None, :] - intersection
    with np.errstate(divide="ignore", invalid="ignore"):
        matrix = np.where((intersection > 0.0) & (union > 0.0), intersection / union, 0.0)
    return matrix


@dataclass(frozen=True)
class Assignment:
    """Result of matching tracks to detections for one frame.

    Indices reference the input sequences positionally: ``matches`` pairs a track
    index with a detection index; the two ``unmatched_*`` tuples list the leftovers.
    """

    matches: tuple[tuple[int, int], ...]
    unmatched_tracks: tuple[int, ...]
    unmatched_detections: tuple[int, ...]


def greedy_match(
    tracks: Sequence[ScreenBBox],
    detections: Sequence[ScreenBBox],
    *,
    iou_threshold: float = 0.3,
) -> Assignment:
    """Greedily pair the highest-IoU track/detection boxes above ``iou_threshold``.

    Pairs are considered in descending IoU order; each track and each detection can
    be claimed at most once. Ties break deterministically on (track, detection)
    index so the same inputs always yield the same assignment (NF5).
    """

    n_tracks, n_dets = len(tracks), len(detections)
    if n_tracks == 0 or n_dets == 0:
        return Assignment(
            matches=(),
            unmatched_tracks=tuple(range(n_tracks)),
            unmatched_detections=tuple(range(n_dets)),
        )

    matrix = iou_matrix(tracks, detections)

    # Candidate pairs above threshold, ordered by -IoU then indices (determinism).
    rows, cols = np.nonzero(matrix >= iou_threshold)
    candidates = sorted(
        zip((-matrix[rows, cols]).tolist(), rows.tolist(), cols.tolist(), strict=True)
    )

    used_tracks: set[int] = set()
    used_dets: set[int] = set()
    matches: list[tuple[int, int]] = []
    for _, i, j in candidates:
        if i in used_tracks or j in used_dets:
            continue
        matches.append((i, j))
        used_tracks.add(i)
        used_dets.add(j)

    unmatched_tracks = tuple(i for i in range(n_tracks) if i not in used_tracks)
    unmatched_detections = tuple(j for j in range(n_dets) if j not in used_dets)
    return Assignment(
        matches=tuple(matches),
        unmatched_tracks=unmatched_tracks,
        unmatched_detections=unmatched_detections,
    )
