"""Windows Graphics Capture of the game window (Windows branch, EPIC A1).

``WgcGrabber`` captures the 0 A.D. window itself through Windows Graphics Capture
(``windows-capture``): the frames are the window's own composited pixels, exactly what
the player sees, so it

- does not need the game in front: windows partly covering it are not captured;
- never sees other top-level windows drawn over the game (an overlay included);
- runs on its own native thread, pushing frames as the game presents them.

The grabber keeps only the newest frame. ``grab`` returns a copy of it, cropped from
the window's visual bounds to its client area (WGC includes the title bar and borders
of a windowed game). The capture library and the window geometry are reached through
injected seams, so the cropping and waiting logic is testable without Windows.
"""

from __future__ import annotations

import sys
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np

from .screen import RawImage, _win32_find_window


@dataclass(frozen=True)
class ClientCrop:
    """Where the client area sits inside the captured window image, in pixels."""

    left: int
    top: int
    width: int
    height: int


# hwnd -> the client area relative to the window's visual (DWM) bounds.
CropLocator = Callable[[int], ClientCrop]
# (hwnd, cursor, on_frame(bgra), on_closed()) -> a handle with ``stop()``.
CaptureStarter = Callable[[int, bool, Callable[[RawImage], None], Callable[[], None]], Any]
WindowFinder = Callable[[str], int | None]


class WgcGrabber:
    """``Grabber`` backed by Windows Graphics Capture of one window."""

    def __init__(
        self,
        window_title: str,
        *,
        cursor: bool = False,
        find_window: WindowFinder | None = None,
        locate_crop: CropLocator | None = None,
        start_capture: CaptureStarter | None = None,
        first_frame_timeout_s: float = 60.0,
        poll_s: float = 0.25,
    ) -> None:
        if not window_title:
            raise ValueError("window_title must not be empty")
        self._title = window_title
        self._cursor = cursor
        self._find = find_window if find_window is not None else _win32_find_window
        self._locate_crop = locate_crop if locate_crop is not None else _win32_client_crop
        self._start = start_capture if start_capture is not None else _start_windows_capture
        self._timeout_s = first_frame_timeout_s
        self._poll_s = poll_s
        self._lock = threading.Condition()
        self._latest: RawImage | None = None
        self._closed = False
        self._hwnd: int | None = None
        self._control: Any | None = None

    def _on_frame(self, bgra: RawImage) -> None:
        with self._lock:
            self._latest = bgra
            self._lock.notify_all()

    def _on_closed(self) -> None:
        with self._lock:
            self._closed = True
            self._lock.notify_all()

    def _ensure_started(self) -> None:
        if self._control is not None:
            return
        waited = 0.0
        hwnd = self._find(self._title)
        while hwnd is None:
            if waited >= self._timeout_s:
                raise OSError(f"no visible window with title containing {self._title!r}")
            if waited == 0.0:
                print(f"waiting for a window titled {self._title!r}", file=sys.stderr)
            time.sleep(self._poll_s)
            waited += self._poll_s
            hwnd = self._find(self._title)
        self._hwnd = hwnd
        self._control = self._start(hwnd, self._cursor, self._on_frame, self._on_closed)

    def grab(self) -> RawImage:
        self._ensure_started()
        with self._lock:
            if self._latest is None:
                self._lock.wait_for(
                    lambda: self._latest is not None or self._closed, timeout=self._timeout_s
                )
            if self._latest is None:
                raise OSError(f"window {self._title!r} produced no frame (closed or minimized?)")
            image = self._latest
        assert self._hwnd is not None
        crop = self._locate_crop(self._hwnd)
        h, w = image.shape[:2]
        x0, y0 = max(0, crop.left), max(0, crop.top)
        x1, y1 = min(w, x0 + crop.width), min(h, y0 + crop.height)
        if x1 <= x0 or y1 <= y0:  # minimized: no client area, hand back the whole image
            return np.array(image, copy=True)
        return np.array(image[y0:y1, x0:x1], copy=True)

    def peek(self) -> RawImage | None:
        """The newest captured frame as it stands (no copy, not cropped; read only)."""

        with self._lock:
            image = self._latest
        if image is None or self._hwnd is None:
            return None
        crop = self._locate_crop(self._hwnd)
        h, w = image.shape[:2]
        x0, y0 = max(0, crop.left), max(0, crop.top)
        x1, y1 = min(w, x0 + crop.width), min(h, y0 + crop.height)
        return image[y0:y1, x0:x1] if x1 > x0 and y1 > y0 else image

    def close(self) -> None:
        if self._control is not None:
            try:
                self._control.stop()
            except Exception:  # noqa: BLE001 - the capture may already be finished
                pass
            self._control = None


def _win32_client_crop(hwnd: int) -> ClientCrop:
    """Client rectangle relative to the window's DWM visual bounds (what WGC captures)."""

    import ctypes
    from ctypes import wintypes

    import win32gui

    left, top, right, bottom = win32gui.GetClientRect(hwnd)
    cx, cy = win32gui.ClientToScreen(hwnd, (left, top))
    rect = wintypes.RECT()
    dwmwa_extended_frame_bounds = 9
    result = ctypes.windll.dwmapi.DwmGetWindowAttribute(
        wintypes.HWND(hwnd),
        ctypes.c_uint(dwmwa_extended_frame_bounds),
        ctypes.byref(rect),
        ctypes.sizeof(rect),
    )
    if result != 0:  # DWM unavailable: fall back to the window rectangle
        rect.left, rect.top, _r, _b = win32gui.GetWindowRect(hwnd)
    return ClientCrop(
        left=cx - rect.left, top=cy - rect.top, width=right - left, height=bottom - top
    )


def _start_windows_capture(
    hwnd: int,
    cursor: bool,
    on_frame: Callable[[RawImage], None],
    notify_closed: Callable[[], None],
) -> Any:
    """Start ``windows-capture`` on ``hwnd`` in its own native thread.

    The library dispatches on the handler's name, so the inner callbacks must be called
    exactly ``on_frame_arrived`` and ``on_closed``."""

    from windows_capture import WindowsCapture

    capture = WindowsCapture(cursor_capture=cursor, draw_border=None, window_hwnd=hwnd)

    @capture.event
    def on_frame_arrived(frame: Any, _control: Any) -> None:
        # The buffer is a view into a mapped GPU frame that is reused after this
        # callback returns, so keep a copy (BGRA, row padding already stripped).
        on_frame(np.array(frame.frame_buffer, copy=True))

    @capture.event
    def on_closed() -> None:
        notify_closed()

    return capture.start_free_threaded()
