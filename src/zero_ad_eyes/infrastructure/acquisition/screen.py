"""Live screen/window capture via ``mss`` (EPIC A / A1).

``ScreenCaptureSource`` grabs a monitor or an arbitrary region at a target FPS and
emits ``Frame`` objects tagged ``source="live"``. The actual pixel grab is behind
the tiny ``Grabber`` seam, so the source is unit-testable with a fake grabber and
never needs a display; the default ``MssGrabber`` is the only place that touches
``mss`` and it does so lazily (import + handle created on first grab).
"""

from __future__ import annotations

import sys
import time
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from typing import Any, Protocol

import cv2
import numpy as np
from numpy.typing import NDArray

from zero_ad_eyes.application.frames import Frame
from zero_ad_eyes.application.settings import AcquisitionSettings
from zero_ad_eyes.domain.world_model import FrameMeta

from .timing import Clock, FramePacer, Sleep

RawImage = NDArray[Any]


@dataclass(frozen=True)
class CaptureRegion:
    """A rectangular capture area in screen pixels (``mss`` ``top/left`` origin)."""

    top: int
    left: int
    width: int
    height: int

    def as_mss(self) -> dict[str, int]:
        return {"top": self.top, "left": self.left, "width": self.width, "height": self.height}


class Grabber(Protocol):
    """Returns one raw screenshot (BGRA or BGR ``ndarray``) per call."""

    def grab(self) -> RawImage: ...


class MssGrabber:
    """Default ``Grabber``: captures a monitor or region with ``mss`` (lazy handle)."""

    def __init__(self, monitor: int, region: CaptureRegion | None = None) -> None:
        self._monitor = monitor
        self._region = region
        self._sct: Any | None = None

    def _ensure_open(self) -> Any:
        if self._sct is None:
            import mss

            self._sct = mss.MSS()
        return self._sct

    def grab(self) -> RawImage:
        sct = self._ensure_open()
        area = self._region.as_mss() if self._region is not None else sct.monitors[self._monitor]
        return np.asarray(sct.grab(area))

    def close(self) -> None:
        if self._sct is not None:
            self._sct.close()
            self._sct = None


CommandRunner = Callable[[Sequence[str]], bytes]


class WaylandGrabber:
    """``Grabber`` for Wayland sessions, via a screenshot CLI that writes one encoded
    image to stdout (e.g. ``grim -`` on wlroots/Hyprland).

    X11 ``GetImage`` (what ``mss`` uses) is blocked under Wayland/XWayland, so live
    capture there goes through the compositor's own screenshot tool over the Wayland
    protocol. The command is config-driven (``acquisition.wayland_capture_command``) so
    it adapts per compositor; the process runner is injected so the decode/crop path is
    unit-testable without spawning anything or needing a display.
    """

    def __init__(
        self,
        command: Sequence[str],
        region: CaptureRegion | None = None,
        *,
        runner: CommandRunner | None = None,
    ) -> None:
        if not command:
            raise ValueError("wayland capture command must not be empty")
        self._command = tuple(command)
        self._region = region
        self._runner = runner if runner is not None else self._default_runner

    def grab(self) -> RawImage:
        encoded = self._runner(self._command)
        image = cv2.imdecode(np.frombuffer(encoded, dtype=np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            raise OSError(f"cannot decode image from capture command {self._command!r}")
        if self._region is not None:
            r = self._region
            image = image[r.top : r.top + r.height, r.left : r.left + r.width]
        return image

    @staticmethod
    def _default_runner(command: Sequence[str]) -> bytes:
        import subprocess

        result = subprocess.run(tuple(command), capture_output=True, check=True)
        return result.stdout


WindowLocator = Callable[[str], CaptureRegion]
WindowActivator = Callable[[str], None]
WindowFrontCheck = Callable[[str], bool]


class WindowRegionGrabber:
    """``Grabber`` that captures a single named window on Windows.

    Locates the window by a title substring on every grab (so it tracks the window
    as it is moved or resized), computes the client-area rectangle in screen pixels,
    and grabs exactly that region with ``mss``. Scraping the composited desktop
    region — rather than asking the window to paint itself via ``PrintWindow``/BitBlt
    — is what makes this work for OpenGL games like 0 A.D., which otherwise hand back
    black frames. The window must be visible and un-occluded; that is the accepted
    limitation of a screen scrape — most commonly violated by the terminal the run
    was launched from sitting in front of it, so the first ``grab`` raises the
    target window to the foreground once (best-effort; Windows may decline to
    transfer foreground focus depending on which process last had it).

    The title→region lookup and the raise-to-foreground step are both injected
    (default: ``win32gui`` probes) so the capture path stays unit-testable without
    ``pywin32`` or a display.
    """

    def __init__(
        self,
        window_title: str,
        *,
        locate: WindowLocator | None = None,
        activate: WindowActivator | None = None,
        is_front: WindowFrontCheck | None = None,
        sleep: Sleep = time.sleep,
        restore_timeout_s: float = 60.0,
        restore_poll_s: float = 0.25,
    ) -> None:
        if not window_title:
            raise ValueError("window_title must not be empty")
        self._title = window_title
        self._locate = locate if locate is not None else _win32_client_region
        self._activate = activate if activate is not None else _win32_raise_window
        self._is_front = is_front if is_front is not None else _win32_is_foreground
        self._sleep = sleep
        self._restore_timeout_s = restore_timeout_s
        self._restore_poll_s = restore_poll_s
        self._sct: Any | None = None
        self._activated = False
        self._told_waiting = False

    def _ensure_open(self) -> Any:
        if self._sct is None:
            import mss

            self._sct = mss.MSS()
        return self._sct

    def grab(self) -> RawImage:
        if not self._activated:
            self._activate(self._title)
            self._activated = True
        region = self._restored_region()
        sct = self._ensure_open()
        return np.asarray(sct.grab(region.as_mss()))

    def _restored_region(self) -> CaptureRegion:
        """The window's client area, once the window is restored and in front.

        A minimized window reports a zero-size client area parked at (-32000, -32000),
        and Alt-Tab away from a fullscreen game minimizes it. A window that is not in
        front is covered by whatever is, and a screen scrape would record that instead
        (Windows may refuse to hand focus to a background process). Either way, raise
        it again and wait rather than grab the wrong pixels.
        """

        waited = 0.0
        region = self._locate(self._title)
        while region.width <= 0 or region.height <= 0 or not self._is_front(self._title):
            if waited >= self._restore_timeout_s:
                raise OSError(
                    f"window {self._title!r} was not in front for {waited:.1f}s; "
                    "click it to bring it to the front"
                )
            if not self._told_waiting:
                print(
                    f"waiting for {self._title!r} to be the front window (click it)",
                    file=sys.stderr,
                )
                self._told_waiting = True
            self._activate(self._title)
            self._sleep(self._restore_poll_s)
            waited += self._restore_poll_s
            region = self._locate(self._title)
        if self._told_waiting:
            print(f"{self._title!r} is in front; capturing", file=sys.stderr)
            self._told_waiting = False
        return region

    def close(self) -> None:
        if self._sct is not None:
            self._sct.close()
            self._sct = None


def _win32_find_window(title_substr: str) -> int | None:
    """Return the hwnd of the first visible top-level window whose title contains
    ``title_substr``, or ``None`` if none is found (Windows only)."""

    import win32gui

    matches: list[int] = []

    def _collect(hwnd: int, _: Any) -> None:
        if win32gui.IsWindowVisible(hwnd) and title_substr in win32gui.GetWindowText(hwnd):
            matches.append(hwnd)

    win32gui.EnumWindows(_collect, None)
    return matches[0] if matches else None


def _win32_client_region(title_substr: str) -> CaptureRegion:
    """Locate a visible top-level window whose title contains ``title_substr`` and
    return its client area as a screen-pixel :class:`CaptureRegion` (Windows only)."""

    import win32gui

    hwnd = _win32_find_window(title_substr)
    if hwnd is None:
        raise OSError(f"no visible window with title containing {title_substr!r}")
    left, top, right, bottom = win32gui.GetClientRect(hwnd)
    sx, sy = win32gui.ClientToScreen(hwnd, (left, top))
    ex, ey = win32gui.ClientToScreen(hwnd, (right, bottom))
    return CaptureRegion(top=sy, left=sx, width=ex - sx, height=ey - sy)


def _win32_raise_window(title_substr: str) -> None:
    """Best-effort: restore (if minimized) and raise the matching window to the
    foreground, so the screen scrape captures it instead of whatever currently
    occludes it (e.g. the terminal the run was launched from)."""

    import win32con
    import win32gui

    hwnd = _win32_find_window(title_substr)
    if hwnd is None:
        return
    import win32api

    if win32gui.IsIconic(hwnd):
        win32gui.ShowWindow(hwnd, win32con.SW_RESTORE)
    # Windows only lets the process that received the last input take the foreground.
    # A synthetic Alt tap counts as that input; it is the usual way round the lock.
    win32api.keybd_event(win32con.VK_MENU, 0, 0, 0)
    win32api.keybd_event(win32con.VK_MENU, 0, win32con.KEYEVENTF_KEYUP, 0)
    try:
        win32gui.SetForegroundWindow(hwnd)
    except win32gui.error:
        pass


def _win32_is_foreground(title_substr: str) -> bool:
    """Whether the matching window is the foreground window (Windows only)."""

    import win32gui

    hwnd = _win32_find_window(title_substr)
    return hwnd is not None and win32gui.GetForegroundWindow() == hwnd


def _to_bgr(raw: RawImage) -> RawImage:
    """Normalise a raw grab to 3-channel BGR (``mss`` yields BGRA)."""

    arr = np.asarray(raw)
    if arr.ndim == 3 and arr.shape[2] == 4:
        return cv2.cvtColor(arr, cv2.COLOR_BGRA2BGR)
    return arr


class ScreenCaptureSource:
    """A ``FrameSource`` that captures the screen live at a target FPS."""

    def __init__(
        self,
        *,
        monitor: int,
        target_fps: float,
        region: CaptureRegion | None = None,
        grabber: Grabber | None = None,
        max_frames: int | None = None,
        source: str = "live",
        clock: Clock = time.monotonic,
        sleep: Sleep = time.sleep,
    ) -> None:
        self._grabber: Grabber = grabber if grabber is not None else MssGrabber(monitor, region)
        self._pacer = FramePacer(target_fps, clock=clock, sleep=sleep)
        self._max_frames = max_frames
        self._source = source

    @classmethod
    def from_settings(
        cls,
        settings: AcquisitionSettings,
        *,
        region: CaptureRegion | None = None,
        grabber: Grabber | None = None,
        max_frames: int | None = None,
    ) -> ScreenCaptureSource:
        """Build the live source from the ``acquisition`` config (Approach B).

        The tuning values (which monitor, target FPS) come from config; ``region`` and
        the run-control / test seams (``grabber``, ``max_frames``) are supplied by the
        composition root, since they are not tuning defaults. The grabber is chosen by
        ``capture_backend``: the default ``mss`` (X11) is built lazily in ``__init__``;
        ``wayland`` builds a :class:`WaylandGrabber` from ``wayland_capture_command``;
        ``portal`` builds a ``PortalPipeWireGrabber`` (window/screen capture via
        xdg-desktop-portal + PipeWire); ``wgc`` builds a ``WgcGrabber`` (Windows Graphics
        Capture of the game window). An explicitly injected ``grabber`` overrides
        the backend selection (tests).
        """

        if grabber is None and settings.capture_backend == "wayland":
            grabber = WaylandGrabber(settings.wayland_capture_command, region)
        elif grabber is None and settings.capture_backend == "window":
            grabber = WindowRegionGrabber(settings.window_title)
        elif grabber is None and settings.capture_backend == "wgc":
            from .wgc import WgcGrabber

            grabber = WgcGrabber(settings.window_title, cursor=settings.wgc_cursor)
        elif grabber is None and settings.capture_backend == "portal":
            from .portal import PortalPipeWireGrabber

            grabber = PortalPipeWireGrabber.from_settings(settings, region)
        return cls(
            monitor=settings.live_monitor,
            target_fps=settings.live_fps,
            region=region,
            grabber=grabber,
            max_frames=max_frames,
        )

    @property
    def dropped_total(self) -> int:
        """Frame intervals missed so far (see :class:`FramePacer`)."""

        return self._pacer.dropped_total

    def frames(self) -> Iterator[Frame]:
        emitted = 0
        for tick in self._pacer.ticks():
            if self._max_frames is not None and emitted >= self._max_frames:
                return
            image = _to_bgr(self._grabber.grab())
            height, width = image.shape[:2]
            yield Frame(
                image=image,
                meta=FrameMeta(
                    frame_id=tick.frame_id,
                    timestamp=tick.timestamp,
                    source=self._source,
                    width=width,
                    height=height,
                ),
            )
            emitted += 1
