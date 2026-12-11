"""v3 checkpoints (train_v3.py): the adapter rebuilds the net, loads it and runs it.

Built small and random here and saved in train_v3.py's checkpoint layout, so the test
needs neither the real weights nor a GPU; skipped without the ``v3`` extra.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("segmentation_models_pytorch")
transformers = pytest.importorskip("transformers")

from zero_ad_eyes.application.frames import Frame  # noqa: E402
from zero_ad_eyes.domain.world_model import FrameMeta  # noqa: E402
from zero_ad_eyes.infrastructure.model import SegmentationPerceptionModel  # noqa: E402
from zero_ad_eyes.infrastructure.model.v3_nets import build_v3  # noqa: E402

NUM_CLASSES = 38


def _save(tmp_path: Path, arch: str, config: dict | None, size: tuple[int, int]) -> Path:
    net = build_v3(arch, num_classes=NUM_CLASSES, config=config)
    path = tmp_path / f"{arch}.pt"
    torch.save(
        {
            "arch": arch,
            "model_state": net.state_dict(),
            "config": config,
            "num_classes": NUM_CLASSES,
            "image_size": list(size),
        },
        path,
    )
    return path


def _frame() -> Frame:
    image = np.random.default_rng(0).integers(0, 256, size=(90, 160, 3), dtype=np.uint8)
    return Frame(
        image=image, meta=FrameMeta(frame_id=0, timestamp=0.0, source="t", width=160, height=90)
    )


def _tiny_segformer_config() -> dict:
    cfg = transformers.SegformerConfig(
        num_labels=NUM_CLASSES,
        hidden_sizes=[8, 16, 24, 32],
        depths=[1, 1, 1, 1],
        num_attention_heads=[1, 1, 1, 1],
        decoder_hidden_size=16,
    )
    return cfg.to_dict()


@pytest.mark.parametrize("arch", ["unet_r34", "segformer_b2"])
def test_v3_checkpoint_loads_and_segments_at_its_input_size(tmp_path: Path, arch: str) -> None:
    config = _tiny_segformer_config() if arch == "segformer_b2" else None
    path = _save(tmp_path, arch, config, (64, 96))
    model = SegmentationPerceptionModel.from_weights(path, device="cpu", region_max_width=48)

    assert (model._input_h, model._input_w) == (64, 96)  # the checkpoint's size wins
    assert model._pixel_scale == 1.0  # the v3 wrapper normalises 0..255 itself
    seg = model.segment(_frame())
    assert seg.shape == (90, 160) and int(seg.max()) < NUM_CLASSES
    detections = model.infer(_frame())
    for d in detections.items:  # boxes come back in source pixels despite the reduced map
        assert 0 <= d.bbox.x and d.bbox.x + d.bbox.width <= 160 + 1e-6
