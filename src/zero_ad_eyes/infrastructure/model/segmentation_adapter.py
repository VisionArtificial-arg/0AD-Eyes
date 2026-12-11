"""Learned ``PerceptionModel`` adapter (MP4) — U-Net semantic segmentation.

Bridges a per-pixel segmentation model to the entity-level ``Detections`` the port
promises: run the U-Net, argmax to a class map, then per foreground class run
connected-components to recover one ``Detection`` (bbox + coarse ``EntityKind``)
per blob. Every detection is tagged :class:`Provenance.LEARNED`.

Torch is a heavy, *optional* dependency (`uv sync --extra gpu` or `--extra cpu`); it
and the :mod:`unet` architecture are imported lazily inside ``from_weights`` so the
core (numpy + opencv) stays framework-free and headless-importable. Inference runs on
CUDA automatically when a GPU is visible (see ``from_weights``).

Deliberate v1 simplifications (config-externalise later, per NF7):
- input size / normalization / thresholds are named constants here, not yet in the
  typed config — the training spec was not shipped with the checkpoint;
- semantic (not instance) segmentation, so touching same-class entities merge into
  one blob → one detection; matches ``best.pt``'s nature, revisit with an entity-id
  render pass (see the exporter/dataset strategy).
- ``roi`` is accepted for port-compatibility but not yet used to crop.
"""

from __future__ import annotations

import threading
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, Any

import cv2
import numpy as np

from zero_ad_eyes.application.frames import Frame
from zero_ad_eyes.domain.confidence import Confidence, Provenance
from zero_ad_eyes.domain.detections import Detection, Detections
from zero_ad_eyes.domain.geometry import ScreenBBox

from .segmentation_classes import (  # noqa: F401  (legacy names re-exported for callers)
    CLASS_NAMES,
    ENTITY_CLASS_IDS,
    KIND_BY_CLASS_ID,
    LEGACY17,
    NUM_CLASSES,
    ClassSchema,
    schema_for,
)
from .v3_nets import V3_ARCHS, build_v3

if TYPE_CHECKING:  # torch only present with the `learned` extra
    import torch

    from zero_ad_eyes.application.settings import SegmentationModelSettings

# --- Model-intrinsic constants (tied to best.pt; not user tunables) --------- #

DEFAULT_WEIGHTS = Path(__file__).with_name("best.pt")
BASE_CHANNELS = 32

#: The classes emitted as entities (alias kept for the adapter tests).
_EMIT_CLASSES = ENTITY_CLASS_IDS


# --- Preprocessing / post-processing defaults (v1; pre-config) -------------- #

INPUT_HEIGHT = 288  # training input is 384×288 (W×H) → tensor (1, 3, 288, 384)
INPUT_WIDTH = 384
PIXEL_SCALE = 1.0 / 255.0  # [0,1] scaling; no ImageNet mean/std (matches training)
SCORE_THRESHOLD = 0.0  # the model has no confidence gate — argmax always wins
MIN_REGION_AREA = 16  # drop pixel-speckle components (seg→entity denoise, adapter concern)


class SegmentationPerceptionModel:
    """A ``PerceptionModel`` backed by the U-Net weights in ``best.pt``."""

    def __init__(
        self,
        model: Any,
        *,
        device: Any = None,
        input_size: tuple[int, int] = (INPUT_HEIGHT, INPUT_WIDTH),
        score_threshold: float = SCORE_THRESHOLD,
        min_region_area: int = MIN_REGION_AREA,
        schema: ClassSchema = LEGACY17,
        pixel_scale: float = PIXEL_SCALE,
        region_max_width: int | None = None,
    ) -> None:
        self._schema = schema  # what the output channels mean (legacy 17 or taxonomy 38)
        self._model = model  # a torch.nn.Module in eval mode, on ``device``
        self._device = device  # torch.device the model + inputs live on (None until loaded)
        self._input_h, self._input_w = input_size
        self._score_threshold = score_threshold
        self._min_region_area = min_region_area
        # what the network wants per 0..255 pixel: 1/255 for the from-scratch U-Nets
        # ([0,1] input); 1.0 for the v3 nets, whose wrapper normalises itself.
        self._pixel_scale = pixel_scale
        self._region_max_width = region_max_width
        # frame_id -> class map (uint8, model resolution) of the last few frames, for the
        # live segmentation overlay (inference may run a frame ahead of the overlay)
        self._recent_maps: dict[int, np.ndarray] = {}
        self._recent_lock = threading.Lock()
        # called with (frame_id, class map) the moment a map is computed, on whichever
        # thread ran inference: the live overlay paints it without waiting for the rest
        # of the pipeline (tracking, enrichment, events), which would add visible lag
        self._class_map_listener: Callable[[int, np.ndarray], None] | None = None

    @classmethod
    def from_weights(
        cls, weights: Path | str = DEFAULT_WEIGHTS, *, device: str | None = None, **kwargs: Any
    ) -> Any:
        """Load the U-Net weights and return the adapter, on GPU when one is visible.

        Needs the optional torch extra (``uv sync --extra gpu`` or ``--extra cpu``).
        ``device`` defaults to CUDA when ``torch.cuda.is_available()``, else CPU; pass
        e.g. ``"cpu"`` or ``"cuda:1"`` to pin it.
        """

        import torch

        from .unet import UNet

        resolved = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        checkpoint = torch.load(Path(weights), map_location=resolved, weights_only=True)
        state = checkpoint["model_state"] if "model_state" in checkpoint else checkpoint
        if checkpoint.get("arch") in V3_ARCHS:
            # A train_v3.py checkpoint: pretrained encoder + its own normalising wrapper,
            # run at the size it was evaluated at (1280x720).
            num_classes = int(checkpoint["num_classes"])
            net = build_v3(
                checkpoint["arch"], num_classes=num_classes, config=checkpoint.get("config")
            )
            net.load_state_dict(state)
            net.to(resolved)
            net.eval()
            height, width = (int(v) for v in checkpoint["image_size"])
            kwargs["input_size"] = (height, width)
            kwargs["pixel_scale"] = 1.0
            return cls(net, device=resolved, schema=schema_for(num_classes), **kwargs)
        # The checkpoint says what it is: class count (→ schema), width and, for
        # dataset-v2 models, the input size it was trained at (which then wins).
        num_classes = int(state["outc.weight"].shape[0])
        base_channels = int(checkpoint.get("base_channels", BASE_CHANNELS))
        schema = schema_for(num_classes)
        if "image_size" in checkpoint:
            height, width = (int(v) for v in checkpoint["image_size"])
            kwargs["input_size"] = (height, width)
        model = UNet(n_classes=num_classes, base_channels=base_channels)
        model.load_state_dict(state)
        model.to(resolved)
        model.eval()
        return cls(model, device=resolved, schema=schema, **kwargs)

    @classmethod
    def from_settings(
        cls, settings: SegmentationModelSettings, *, device: str | None = None
    ) -> Any:
        """Build the adapter from typed config (NF7 composition-root wiring)."""

        return cls.from_weights(
            settings.weights_path,
            device=device,
            input_size=(settings.input_height, settings.input_width),
            score_threshold=settings.score_threshold,
            min_region_area=settings.min_region_area,
            region_max_width=settings.region_max_width,
        )

    @property
    def schema(self) -> ClassSchema:
        """What the class ids of ``segment`` and the detections' types mean."""

        return self._schema

    def infer(self, frame: Frame, roi: ScreenBBox | None = None) -> Detections:
        source_h, source_w = frame.image.shape[:2]
        class_map, prob_map = self._predict(frame.image)
        with self._recent_lock:
            self._recent_maps[frame.meta.frame_id] = class_map
            while len(self._recent_maps) > 4:
                del self._recent_maps[next(iter(self._recent_maps))]
        if self._class_map_listener is not None:
            self._class_map_listener(frame.meta.frame_id, class_map)
        # Regions from a map reduced by an integer step (nearest: no class mixing), so a
        # 1280x720 model map does not cost ~6x a 512x288 one to turn into detections.
        step = 1
        if self._region_max_width is not None and class_map.shape[1] > self._region_max_width:
            step = -(-class_map.shape[1] // self._region_max_width)
            class_map, prob_map = class_map[::step, ::step], prob_map[::step, ::step]
        scale_x = source_w / self._input_w * step
        scale_y = source_h / self._input_h * step
        items = self._detections_from_mask(class_map, prob_map, scale_x, scale_y)
        return Detections(frame_id=frame.meta.frame_id, items=tuple(items))

    def set_class_map_listener(self, listener: Callable[[int, np.ndarray], None] | None) -> None:
        """Be told of every class map as soon as it is computed (see the attribute)."""

        self._class_map_listener = listener

    def class_map_for(self, frame_id: int) -> np.ndarray | None:
        """The class map ``infer`` computed for ``frame_id`` (recent frames only)."""

        with self._recent_lock:
            return self._recent_maps.get(frame_id)

    def class_colors(self) -> np.ndarray:
        """``(num_classes, 3)`` RGB colour of each class id (the dataset's mask colours)."""

        colors = np.zeros((max(self._schema.names) + 1, 3), dtype=np.uint8)
        for rgb, class_id in self._schema.colors.items():
            colors[class_id] = rgb
        return colors

    def segment(self, frame: Frame) -> np.ndarray:
        """Per-pixel class ids at the frame's own resolution (uint8, nearest-upscaled).

        The dense output behind ``infer``; offline audits score it as mIoU.
        """

        source_h, source_w = frame.image.shape[:2]
        class_map, _ = self._predict(frame.image)
        return cv2.resize(
            class_map.astype(np.uint8), (source_w, source_h), interpolation=cv2.INTER_NEAREST
        )

    def _predict(self, image_bgr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Argmax class map and its probability, at the model's input size."""

        import torch

        tensor = self._to_input_tensor(image_bgr)
        on_gpu = tensor.device.type == "cuda"
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16, enabled=on_gpu):
            logits = self._model(tensor)  # (1, C, h, w); fp16 on GPU, as trained (AMP)
        with torch.no_grad():
            best, class_ids = torch.softmax(logits.float(), dim=1)[0].max(dim=0)
        # The argmax and its probability are reduced on the device; only an 8-bit class
        # map and one probability plane cross to the CPU.
        class_map = class_ids.to(torch.uint8).cpu().numpy()
        prob_map = best.cpu().numpy()
        return class_map, prob_map

    def _to_input_tensor(self, image_bgr: np.ndarray) -> torch.Tensor:
        import torch
        import torch.nn.functional as F

        rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        tensor = torch.from_numpy(np.ascontiguousarray(rgb)).permute(2, 0, 1).unsqueeze(0)
        if self._device is not None:
            tensor = tensor.to(self._device)
        # Antialiased bilinear, as PIL's resize in training. cv2.INTER_LINEAR does not
        # low-pass when shrinking, and on 1080p frames that cost 20-35 points of pixel
        # accuracy against the model's own test numbers.
        resized = F.interpolate(
            tensor.float(),
            size=(self._input_h, self._input_w),
            mode="bilinear",
            antialias=True,
            align_corners=False,
        )
        return resized * self._pixel_scale

    def _detections_from_mask(
        self, class_map: np.ndarray, prob_map: np.ndarray, scale_x: float, scale_y: float
    ) -> list[Detection]:
        items: list[Detection] = []
        # One pass counts every class; classes absent from the frame (most of the 27
        # entity groups, most of the time) are skipped without a full-map compare.
        present = np.bincount(class_map.ravel(), minlength=256)
        for class_id in sorted(self._schema.entity_ids):
            if present[class_id] < self._min_region_area:
                continue
            mask = (class_map == class_id).astype(np.uint8)
            count, labels, stats, _centroids = cv2.connectedComponentsWithStats(
                mask, connectivity=8
            )
            for label in range(1, count):  # 0 is background
                x, y, w, h, area = stats[label]
                if area < self._min_region_area:
                    continue
                # Mean probability over the component, read inside its own box: a mask
                # over the whole map per region cost one full-map scan per region.
                box = labels[y : y + h, x : x + w] == label
                region_conf = float(prob_map[y : y + h, x : x + w][box].mean())
                if region_conf < self._score_threshold:
                    continue
                items.append(
                    Detection(
                        kind=self._schema.kinds[class_id],
                        bbox=ScreenBBox(
                            x=x * scale_x, y=y * scale_y, width=w * scale_x, height=h * scale_y
                        ),
                        confidence=Confidence(value=region_conf, provenance=Provenance.LEARNED),
                        entity_type=self._schema.names[class_id],
                    )
                )
        return items
