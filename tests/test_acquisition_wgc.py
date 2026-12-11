"""Windows branch capture pieces, tested through their seams (no Windows needed).

- ``WgcGrabber``: crops the captured window to its client area, keeps only the newest
  frame, and reports a closed window instead of hanging;
- ``FfmpegVideoSink``: builds the ffmpeg command and pipes raw BGR bytes;
- ``ThreadedFrameSource``: stops an endless producer when the consumer stops, and closes
  the wrapped generator so a recorder can finalise.
"""

from __future__ import annotations

import itertools
import threading
from collections.abc import Iterator

import numpy as np
import pytest

from zero_ad_eyes.application.frames import Frame
from zero_ad_eyes.domain.world_model import FrameMeta
from zero_ad_eyes.infrastructure.acquisition import ThreadedFrameSource
from zero_ad_eyes.infrastructure.acquisition.video_recorder import FfmpegVideoSink
from zero_ad_eyes.infrastructure.acquisition.wgc import ClientCrop, WgcGrabber


class _FakeCapture:
    def __init__(self) -> None:
        self.stopped = False

    def stop(self) -> None:
        self.stopped = True


def _grabber(frames: list[np.ndarray], crop: ClientCrop, *, closed: bool = False) -> WgcGrabber:
    control = _FakeCapture()

    def start(_hwnd, _cursor, on_frame, on_closed):
        for f in frames:
            on_frame(f)
        if closed:
            on_closed()
        return control

    return WgcGrabber(
        "0 A.D.",
        find_window=lambda _title: 42,
        locate_crop=lambda _hwnd: crop,
        start_capture=start,
        first_frame_timeout_s=0.2,
    )


def test_wgc_crops_window_to_client_area() -> None:
    window = np.zeros((40, 60, 4), np.uint8)
    window[10:30, 5:55] = 255  # the client area, under a 10 px title bar
    grab = _grabber([window], ClientCrop(left=5, top=10, width=50, height=20)).grab()
    assert grab.shape == (20, 50, 4)
    assert grab.min() == 255


def test_wgc_returns_newest_frame_as_a_copy() -> None:
    old = np.full((4, 4, 4), 1, np.uint8)
    new = np.full((4, 4, 4), 2, np.uint8)
    grabber = _grabber([old, new], ClientCrop(0, 0, 4, 4))
    grab = grabber.grab()
    assert int(grab[0, 0, 0]) == 2
    grab[:] = 9
    assert int(new[0, 0, 0]) == 2  # the grab never aliases the capture buffer


def test_wgc_closed_window_raises_instead_of_hanging() -> None:
    grabber = _grabber([], ClientCrop(0, 0, 4, 4), closed=True)
    with pytest.raises(OSError):
        grabber.grab()


class _FakeProc:
    def __init__(self) -> None:
        self.written = bytearray()
        self.closed = False
        self.stdin = self

    def write(self, data: bytes) -> None:
        self.written += data

    def close(self) -> None:
        self.closed = True

    def poll(self) -> None:
        return None

    def wait(self) -> int:
        return 0


def test_ffmpeg_sink_pipes_raw_bgr_frames() -> None:
    procs: list[tuple[list[str], _FakeProc]] = []

    def spawn(argv: list[str]) -> _FakeProc:
        proc = _FakeProc()
        procs.append((argv, proc))
        return proc

    sink = FfmpegVideoSink(
        "out.mkv", 30.0, (4, 2), ("-c:v", "h264_nvenc"), ffmpeg="ff", spawn=spawn
    )
    assert sink.isOpened()
    sink.write(np.zeros((2, 4, 4), np.uint8))  # BGRA in, BGR out
    sink.release()
    argv, proc = procs[0]
    assert argv[0] == "ff" and argv[-1] == "out.mkv"
    assert ["-s", "4x2"] == argv[argv.index("-s") : argv.index("-s") + 2]
    assert "h264_nvenc" in argv
    assert len(proc.written) == 2 * 4 * 3 and proc.closed


class _EndlessSource:
    def __init__(self) -> None:
        self.cleaned_up = threading.Event()

    def frames(self) -> Iterator[Frame]:
        try:
            for i in itertools.count():
                yield Frame(
                    image=np.zeros((2, 2, 3), np.uint8),
                    meta=FrameMeta(
                        frame_id=i, timestamp=float(i), source="live", width=2, height=2
                    ),
                )
        finally:
            self.cleaned_up.set()


def test_threaded_source_stops_endless_producer_and_finalises_it() -> None:
    source = _EndlessSource()
    threaded = ThreadedFrameSource(source, maxsize=1)
    taken = list(itertools.islice(threaded.frames(), 3))
    assert len(taken) == 3
    assert source.cleaned_up.wait(timeout=2.0)
