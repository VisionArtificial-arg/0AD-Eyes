"""Dataset v2 (0A.DDataset ``dataset-v2``): split layout, colour class mask, 24-bit ids."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from zero_ad_eyes.domain.taxonomy import EntityKind
from zero_ad_eyes.infrastructure.data.engine_dataset import (
    MASK_ENCODING_V2,
    EngineDatasetRun,
    find_runs,
)
from zero_ad_eyes.infrastructure.data.segmentation_audit import audit_segmentation
from zero_ad_eyes.infrastructure.model.segmentation_classes import (
    LEGACY17,
    TAXONOMY38,
    TAXONOMY38_GROUPS,
    schema_for,
)

H, W = 40, 60
GRASS, WORKER, HOUSE = 1, 18, 29
UNIT_ID, HOUSE_ID = 7, 70_000  # 70,000 > 65,535: exercises the B byte of the instance PNG


def _rgb(group: int) -> tuple[int, int, int]:
    return TAXONOMY38_GROUPS[group][1]


def _maps() -> tuple[np.ndarray, np.ndarray]:
    groups = np.full((H, W), GRASS, np.uint8)
    ids = np.zeros((H, W), np.uint32)
    groups[5:15, 10:14] = WORKER
    ids[5:15, 10:14] = UNIT_ID
    groups[20:35, 30:50] = HOUSE
    ids[20:35, 30:50] = HOUSE_ID
    return groups, ids


def _write_png_rgb(path: Path, rgb: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))


def write_v2_run(root: Path, run_id: str, split: str, *, frames: int = 2, gui: bool = True) -> Path:
    """One v2 run in ``root/<split>``; the last frame has no meta (cut off mid-capture)."""
    split_dir = root / split
    groups, ids = _maps()
    mask = np.zeros((H, W, 3), np.uint8)
    for group in np.unique(groups):
        mask[groups == group] = _rgb(int(group))
    instance = np.dstack([(ids & 0xFF), (ids >> 8) & 0xFF, (ids >> 16) & 0xFF]).astype(np.uint8)
    for i in range(frames + 1):
        name = f"frame_{run_id}_{i:06d}"
        _write_png_rgb(split_dir / "rgb" / f"{name}.png", np.full((H, W, 3), 10, np.uint8))
        if gui:
            _write_png_rgb(split_dir / "rgb_gui" / f"{name}.png", np.full((H, W, 3), 200, np.uint8))
        _write_png_rgb(split_dir / "mask" / f"{name}.png", mask)
        _write_png_rgb(split_dir / "instance" / f"{name}.png", instance)
        (split_dir / "truth").mkdir(exist_ok=True)
        (split_dir / "truth" / f"{name}.json").write_text(
            json.dumps(
                {
                    "frame_id": i,
                    "timestamp": float(i),
                    "frame": name,
                    "run_id": run_id,
                    "entities": [
                        {
                            "entity_id": UNIT_ID,
                            "kind": "unit",
                            "owner": 1,
                            "mask_index": UNIT_ID,
                            "visibility": "visible",
                            "group": "worker",
                            "fine_class": "unit_worker",
                        },
                        {
                            "entity_id": HOUSE_ID,
                            "kind": "building",
                            "owner": 1,
                            "mask_index": HOUSE_ID,
                            "visibility": "visible",
                            "group": "house",
                        },
                        {
                            "entity_id": 9,
                            "kind": "unit",
                            "owner": 2,
                            "mask_index": None,
                            "visibility": "visible",
                        },
                    ],
                }
            ),
            encoding="utf-8",
        )
        if i < frames:
            (split_dir / "meta").mkdir(exist_ok=True)
            (split_dir / "meta" / f"{name}.json").write_text("{}", encoding="utf-8")
    (split_dir / "runs").mkdir(exist_ok=True)
    (split_dir / "runs" / f"{run_id}.json").write_text(
        json.dumps(
            {
                "run_id": run_id,
                "split": split,
                "map": "maps/skirmishes/x",
                "map_name": "X",
                "view_player": 1,
                "ally_players": [],
                "width": W,
                "height": H,
                "map_size": 1024,
                "mask_encoding": MASK_ENCODING_V2,
                "gui_image": gui,
                "fog": False,
                "engine_commit": None,
            }
        ),
        encoding="utf-8",
    )
    return split_dir


def test_find_runs_reads_v2_manifests_from_a_dataset_root_or_a_split(tmp_path: Path) -> None:
    write_v2_run(tmp_path, "aaaa0001", "train")
    write_v2_run(tmp_path, "aaaa0002", "test")
    runs = find_runs(tmp_path)
    assert sorted((r.manifest.run_id, r.manifest.split) for r in runs) == [
        ("aaaa0001", "train"),
        ("aaaa0002", "test"),
    ]
    assert all(r.is_v2 and r.schema is TAXONOMY38 for r in runs)
    assert [r.manifest.run_id for r in find_runs(tmp_path / "test")] == ["aaaa0002"]


def test_v2_frames_are_the_runs_complete_frames_with_gui_as_rgb(tmp_path: Path) -> None:
    split_dir = write_v2_run(tmp_path, "aaaa0001", "train", frames=2)
    write_v2_run(tmp_path, "bbbb0002", "train", frames=3)  # shares the split directory
    run = EngineDatasetRun.load_v2(split_dir / "runs" / "aaaa0001.json")
    frames = run.frames()
    # 3 written, the last without meta: 2 complete, and none of the other run's.
    assert [f.stem for f in frames] == ["frame_aaaa0001_000000", "frame_aaaa0001_000001"]
    assert frames[0].rgb.parent.name == "rgb_gui"
    assert frames[0].rgb_nogui is not None and frames[0].rgb_nogui.parent.name == "rgb"


def test_v2_frames_fall_back_to_plain_rgb_without_gui_images(tmp_path: Path) -> None:
    split_dir = write_v2_run(tmp_path, "aaaa0001", "val", gui=False)
    run = EngineDatasetRun.load_v2(split_dir / "runs" / "aaaa0001.json")
    assert run.frames()[0].rgb.parent.name == "rgb"


def test_v2_class_and_instance_maps_decode_groups_and_24_bit_ids(tmp_path: Path) -> None:
    split_dir = write_v2_run(tmp_path, "aaaa0001", "train")
    run = EngineDatasetRun.load_v2(split_dir / "runs" / "aaaa0001.json")
    class_map, instance_map = run.class_instance_maps(run.frames()[0])
    groups, ids = _maps()
    np.testing.assert_array_equal(class_map, groups)
    np.testing.assert_array_equal(instance_map, ids)


def test_v2_labelled_truth_boxes_entities_by_entity_id(tmp_path: Path) -> None:
    split_dir = write_v2_run(tmp_path, "aaaa0001", "train")
    run = EngineDatasetRun.load_v2(split_dir / "runs" / "aaaa0001.json")
    truth = run.labelled_truth(run.frames()[0])
    by_id = {e.entity_id: e for e in truth.entities}
    unit, house, unseen = by_id[UNIT_ID], by_id[HOUSE_ID], by_id[9]
    assert unit.bbox is not None and (
        unit.bbox.x,
        unit.bbox.y,
        unit.bbox.width,
        unit.bbox.height,
    ) == (10, 5, 4, 10)
    assert house.bbox is not None and (house.bbox.x, house.bbox.width) == (30, 20)
    assert unseen.bbox is None
    # Group ids are not legacy class ids: the scorecard must not name them as such.
    assert unit.seg_class is None and house.seg_class is None


def test_run_export_carries_v2_boxes(tmp_path: Path) -> None:
    split_dir = write_v2_run(tmp_path, "aaaa0001", "train")
    export = EngineDatasetRun.load_v2(split_dir / "runs" / "aaaa0001.json").to_export()
    assert len(export.frames) == 2
    assert sum(e.bbox is not None for e in export.frames[0].entities) == 2


def test_taxonomy38_schema() -> None:
    assert TAXONOMY38.num_classes == 38 and len(TAXONOMY38.colors) == 38  # colours are unique
    assert TAXONOMY38.names[WORKER] == "worker" and TAXONOMY38.names[35] == "cliff"
    assert TAXONOMY38.kinds[WORKER] is EntityKind.UNIT
    assert TAXONOMY38.kinds[HOUSE] is EntityKind.BUILDING
    assert TAXONOMY38.kinds[9] is EntityKind.RESOURCE_NODE  # tree
    assert TAXONOMY38.kinds[35] is EntityKind.OTHER  # cliff: scene, not an entity
    assert {WORKER, HOUSE, 9, 27, 37} <= TAXONOMY38.entity_ids
    assert TAXONOMY38.entity_ids.isdisjoint(
        {0, 1, 8, 16, 35}
    )  # unlabeled, grass, water, decoration, cliff
    assert schema_for(38) is TAXONOMY38 and schema_for(17) is LEGACY17
    with pytest.raises(ValueError):
        schema_for(5)


def test_audit_scores_v2_runs_in_taxonomy_groups(tmp_path: Path) -> None:
    split_dir = write_v2_run(tmp_path, "aaaa0001", "train")
    run = EngineDatasetRun.load_v2(split_dir / "runs" / "aaaa0001.json")
    groups, _ = _maps()
    audit = audit_segmentation(lambda frame: groups, [run], schema=TAXONOMY38)
    assert audit.frames == 2 and audit.miou == 1.0 and audit.miou_entities == 1.0
    assert set(audit.iou) == {"grass", "worker", "house"}


def test_audit_refuses_a_schema_mismatch(tmp_path: Path) -> None:
    split_dir = write_v2_run(tmp_path, "aaaa0001", "train")
    run = EngineDatasetRun.load_v2(split_dir / "runs" / "aaaa0001.json")
    with pytest.raises(ValueError, match="taxonomy38"):
        audit_segmentation(lambda frame: np.zeros((H, W), np.uint8), [run], schema=LEGACY17)


def test_adapter_loads_a_38_group_checkpoint_with_its_input_size(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    from zero_ad_eyes.application.frames import Frame
    from zero_ad_eyes.domain.world_model import FrameMeta
    from zero_ad_eyes.infrastructure.model.segmentation_adapter import SegmentationPerceptionModel
    from zero_ad_eyes.infrastructure.model.unet import UNet

    weights = tmp_path / "v2.pt"
    model = UNet(n_classes=38, base_channels=4)
    torch.save(
        {
            "model_state": model.state_dict(),
            "base_channels": 4,
            "num_classes": 38,
            "image_size": [32, 64],
        },
        weights,
    )
    adapter = SegmentationPerceptionModel.from_weights(weights, device="cpu", input_size=(288, 384))
    assert adapter.schema is TAXONOMY38
    frame = Frame(
        image=np.zeros((H, W, 3), np.uint8),
        meta=FrameMeta(frame_id=0, timestamp=0.0, source="t", width=W, height=H),
    )
    assert adapter.segment(frame).shape == (H, W)
    detections = adapter.infer(frame)
    assert all(d.entity_type in TAXONOMY38.names.values() for d in detections.items)
