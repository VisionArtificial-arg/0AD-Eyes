"""SwitchableModel: the in-game button's choice (argos.model in user.cfg) picks the model."""

from __future__ import annotations

import threading
from pathlib import Path

import numpy as np

from zero_ad_eyes.application.frames import Frame
from zero_ad_eyes.domain.detections import Detections
from zero_ad_eyes.domain.world_model import FrameMeta
from zero_ad_eyes.infrastructure.model.switchable import SwitchableModel, read_choice


def _frame(i: int = 0) -> Frame:
    return Frame(
        image=np.zeros((2, 2, 3), np.uint8),
        meta=FrameMeta(frame_id=i, timestamp=0.0, source="t", width=2, height=2),
    )


class _Model:
    def __init__(self, name: str) -> None:
        self.name = name
        self.listener: object = None

    def infer(self, frame: Frame, roi: object = None) -> Detections:
        return Detections(frame_id=frame.meta.frame_id, items=())

    def set_class_map_listener(self, listener: object) -> None:
        self.listener = listener


def test_reads_the_choice_from_user_cfg(tmp_path: Path) -> None:
    cfg = tmp_path / "user.cfg"
    cfg.write_text('windowed = "true"\nargos.model = "segformer_b2"\n', encoding="utf-8")
    assert read_choice(cfg) == "segformer_b2"
    assert read_choice(tmp_path / "missing.cfg") is None


def test_switches_live_and_back_without_rebuilding(tmp_path: Path) -> None:
    cfg = tmp_path / "user.cfg"
    built: list[str] = []
    clock = [0.0]

    def build(path: str) -> _Model:
        built.append(path)
        return _Model(path)

    files = {"unet_r34": "r34.pt", "segformer_b2": "sf.pt"}
    model = SwitchableModel(
        files, build, choice_file=str(cfg), default="unet_r34", clock=lambda: clock[0]
    )
    assert model.current == "unet_r34" and built == ["r34.pt"]

    cfg.write_text('argos.model = "segformer_b2"\n', encoding="utf-8")
    clock[0] = 1.0
    model.infer(_frame())  # sees the new choice and starts building it in the background
    for thread in threading.enumerate():
        if thread is not threading.current_thread() and thread.daemon:
            thread.join(timeout=2.0)
    assert model.current == "segformer_b2"

    cfg.write_text('argos.model = "unet_r34"\n', encoding="utf-8")
    clock[0] = 2.0
    model.infer(_frame())
    assert model.current == "unet_r34" and built == ["r34.pt", "sf.pt"]  # cached, instant


def test_off_runs_no_model_and_clears_the_overlay(tmp_path: Path) -> None:
    cfg = tmp_path / "user.cfg"
    cfg.write_text('argos.model = "off"\n', encoding="utf-8")
    cleared: list[object] = []
    model = SwitchableModel(
        {"unet_r34": "r34.pt"}, _Model, choice_file=str(cfg), default="unet_r34", clock=lambda: 5.0
    )
    model.set_class_map_listener(lambda frame, class_map: cleared.append(class_map))
    detections = model.infer(_frame(3))
    assert detections.items == () and model.current == "off" and cleared == [None]
