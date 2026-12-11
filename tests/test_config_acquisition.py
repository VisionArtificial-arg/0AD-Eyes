"""Config guards for acquisition — offline replay + live capture (Approach B, P3)."""

from __future__ import annotations

from pathlib import Path

from zero_ad_eyes.infrastructure.acquisition import (
    ImageFolderSource,
    ScreenCaptureSource,
    ThreadedFrameSource,
)
from zero_ad_eyes.infrastructure.config import load_config
from zero_ad_eyes.interface.cli import _offline_source
from zero_ad_eyes.interface.default_config import default_config


def test_defaults_match_historical() -> None:
    # Guard the generated acquisition defaults against the frozen historical values.
    a = default_config().acquisition
    assert a.offline_fps == 30.0
    assert a.image_extensions == (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")
    assert (a.live_monitor, a.live_fps) == (1, 30.0)
    assert (a.record_fourcc, a.record_container) == ("FFV1", ".mkv")
    # Windows branch: GPU-encoded recording, decoupled capture of the game window via WGC.
    assert (a.record_encoder, a.record_ffmpeg_path) == ("ffmpeg", "")
    assert "h264_nvenc" in a.record_ffmpeg_args
    assert a.live_decoupled is True
    assert (a.capture_backend, a.wgc_cursor) == ("wgc", False)
    assert a.wayland_capture_command == ("grim", "-")
    assert (a.portal_source_type, a.portal_cursor) == ("window", "embedded")
    assert a.portal_helper_python == "/usr/bin/python"
    assert a.portal_restore_token_file == ""


def test_config_file_threads_offline_fps(tmp_path: Path) -> None:
    (tmp_path / "frames").mkdir()
    cfg_path = tmp_path / "config.json"
    cfg_path.write_text('{"acquisition": {"offline_fps": 10.0}}', encoding="utf-8")

    config = load_config(default_config(), cfg_path, env={})
    source = _offline_source(str(tmp_path / "frames"), config.acquisition)

    assert isinstance(source, ImageFolderSource)
    assert source._fps == 10.0


def test_config_threads_live_capture_knobs_into_source() -> None:
    config = load_config(
        default_config(),
        env={"ZAE_ACQUISITION__LIVE_MONITOR": "2", "ZAE_ACQUISITION__LIVE_FPS": "12.0"},
    )
    source = ScreenCaptureSource.from_settings(config.acquisition)

    # Built from config, not in-code defaults: the pacer runs at the configured fps.
    assert source._pacer._interval == 1.0 / 12.0


def test_build_live_pipeline_wires_live_source_and_fuser() -> None:
    # The live composition root builds the classical chain over a screen-capture source
    # (constructed, not run — no display needed). mss is imported lazily on first grab.
    from zero_ad_eyes.application.pipeline import PerceptionPipeline
    from zero_ad_eyes.interface.cli import _build_live_pipeline

    pipeline = _build_live_pipeline(config=default_config(), max_frames=2)

    assert isinstance(pipeline, PerceptionPipeline)
    # live_decoupled: capture runs on its own thread behind a newest-frame buffer
    assert isinstance(pipeline._source, ThreadedFrameSource)
    assert isinstance(pipeline._source._source, ScreenCaptureSource)
    assert pipeline._fuser is not None


def test_record_path_wraps_live_source_in_video_recorder(tmp_path: Path) -> None:
    # --record wraps the live capture in a passthrough recorder (A5) so the pipeline
    # still consumes frames while they are persisted. Constructed, not run — no display.
    from zero_ad_eyes.infrastructure.acquisition import VideoFrameRecorder
    from zero_ad_eyes.interface.cli import _build_live_pipeline

    out = tmp_path / "live.mkv"
    pipeline = _build_live_pipeline(config=default_config(), max_frames=2, record_path=out)

    # the recorder sits on the capture thread, so it records every captured frame
    assert isinstance(pipeline._source, ThreadedFrameSource)
    recorder = pipeline._source._source
    assert isinstance(recorder, VideoFrameRecorder)
    assert recorder.out_path == out


def test_overlay_output_wraps_live_source_and_sink() -> None:
    from zero_ad_eyes.interface.cli import _build_live_pipeline, _OverlaySink

    class DummyOverlay:
        def publish(self, _frame: object, _world_model: object) -> None:
            pass

    pipeline = _build_live_pipeline(
        config=default_config(),
        max_frames=2,
        overlay_output=DummyOverlay(),
    )

    assert pipeline._source.__class__.__name__ == "_LatestFrameSource"
    assert isinstance(pipeline._sink, _OverlaySink)


def test_run_record_requires_live() -> None:
    # --record without --live is a usage error: there is no live source to record.
    import pytest

    from zero_ad_eyes.interface.cli import main

    with pytest.raises(SystemExit) as exc:
        main(["run", "--record"])
    assert exc.value.code == 2  # argparse usage error


def test_run_overlay_requires_live() -> None:
    import pytest

    from zero_ad_eyes.interface.cli import main

    with pytest.raises(SystemExit) as exc:
        main(["run", "--overlay"])
    assert exc.value.code == 2


def test_run_record_overlay_requires_record() -> None:
    import pytest

    from zero_ad_eyes.interface.cli import main

    with pytest.raises(SystemExit) as exc:
        main(["run", "--live", "--record-overlay"])
    assert exc.value.code == 2


def test_calibrate_requires_exactly_one_source() -> None:
    import pytest

    from zero_ad_eyes.interface.cli import main

    with pytest.raises(SystemExit) as exc:
        main(["calibrate"])
    assert exc.value.code == 2
