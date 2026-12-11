"""The live overlay drawn on top of the game window (Windows branch).

``ScreenOverlay`` owns a borderless, always-on-top, click-through *layered* window that
sits exactly over the game's client area and shows what the overlay annotator drew, with
per-pixel alpha: where the annotated frame equals the captured one the window is fully
transparent, so the player sees the live game through it and plays as usual (clicks pass
through to the game).

It never contaminates what the model sees: capture reads the game window's own pixels
(Windows Graphics Capture), which never include windows above it, and the overlay is
also marked ``WDA_EXCLUDEFROMCAPTURE``. It hides while the game is not the foreground
window, so it does not float over other applications.

All Win32 work happens on one dedicated thread (a layered window must be updated from
the thread that created it, and that thread must pump its messages); ``show`` only hands
over the newest pair of images and returns at once, so the pipeline is never blocked.
"""

from __future__ import annotations

import ctypes
import threading
from collections.abc import Callable
from ctypes import wintypes
from typing import Any

import numpy as np

_WS_POPUP = 0x80000000
_EX_STYLE = (
    0x00080000  # WS_EX_LAYERED: per-pixel alpha via UpdateLayeredWindow
    | 0x00000020  # WS_EX_TRANSPARENT: mouse clicks go through to the game
    | 0x00000008  # WS_EX_TOPMOST
    | 0x00000080  # WS_EX_TOOLWINDOW: no taskbar button
    | 0x08000000  # WS_EX_NOACTIVATE: never takes focus from the game
)
_SW_HIDE, _SW_SHOWNOACTIVATE = 0, 4
_ULW_ALPHA = 0x02
_AC_SRC_OVER, _AC_SRC_ALPHA = 0x00, 0x01
_WDA_EXCLUDEFROMCAPTURE = 0x11
_PM_REMOVE = 0x0001
_HWND_TOPMOST = -1
_SWP_KEEP = 0x0001 | 0x0002 | 0x0010  # SWP_NOSIZE | SWP_NOMOVE | SWP_NOACTIVATE
_REPAINT_S = 1 / 60  # between model updates, re-align and repaint the last map this often


class _BLENDFUNCTION(ctypes.Structure):
    _fields_ = [
        ("BlendOp", ctypes.c_ubyte),
        ("BlendFlags", ctypes.c_ubyte),
        ("SourceConstantAlpha", ctypes.c_ubyte),
        ("AlphaFormat", ctypes.c_ubyte),
    ]


class _BITMAPINFOHEADER(ctypes.Structure):
    _fields_ = [
        ("biSize", wintypes.DWORD),
        ("biWidth", wintypes.LONG),
        ("biHeight", wintypes.LONG),
        ("biPlanes", wintypes.WORD),
        ("biBitCount", wintypes.WORD),
        ("biCompression", wintypes.DWORD),
        ("biSizeImage", wintypes.DWORD),
        ("biXPelsPerMeter", wintypes.LONG),
        ("biYPelsPerMeter", wintypes.LONG),
        ("biClrUsed", wintypes.DWORD),
        ("biClrImportant", wintypes.DWORD),
    ]


def overlay_bgra(frame_bgr: np.ndarray, annotated_bgr: np.ndarray) -> np.ndarray:
    """Premultiplied BGRA: the annotator's pixels opaque, everything else transparent."""

    drawn = np.any(annotated_bgr != frame_bgr, axis=2)
    out = np.zeros((*annotated_bgr.shape[:2], 4), dtype=np.uint8)
    out[drawn, :3] = annotated_bgr[drawn]  # alpha 255 there, so premultiplied == itself
    out[drawn, 3] = 255
    return out


class CameraMotion:
    """How far the scene moved between two captures, by phase correlation.

    The class map is from the frame the model saw; by the time it is painted the camera
    may have panned. In an RTS a camera move is close to a pure translation of the
    screen, so the shift between that frame and the newest capture, measured on a small
    grey copy of the play area (the interface does not move with the camera and would
    pull the estimate to zero), says how far to move the map. Weak or implausible
    estimates (a cut, a minimap jump) give no shift.
    """

    _W, _H = 480, 270
    _ROWS = (0.06, 0.72)  # the play area between the top bar and the bottom panels

    def __init__(self, min_response: float = 0.05, max_fraction: float = 0.25) -> None:
        self._min_response = min_response
        self._max_fraction = max_fraction
        self._window: np.ndarray | None = None
        self._ref_id = 0
        self._ref_grey: np.ndarray | None = None

    def _grey(self, image: np.ndarray) -> np.ndarray:
        import cv2

        small = cv2.resize(image[..., :3], (self._W, self._H), interpolation=cv2.INTER_AREA)
        grey = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).astype(np.float32)
        y0, y1 = (int(r * self._H) for r in self._ROWS)
        return grey[y0:y1]

    def shift(self, reference: np.ndarray, current: np.ndarray) -> tuple[float, float]:
        """(dx, dy) of the content from ``reference`` to ``current``, as image fractions."""

        import cv2

        # The reference is the same frame for every repaint of one map: reduce it once.
        if self._ref_id != id(reference) or self._ref_grey is None:
            self._ref_id, self._ref_grey = id(reference), self._grey(reference)
        a, b = self._ref_grey, self._grey(current)
        if self._window is None or self._window.shape != a.shape:
            self._window = cv2.createHanningWindow((a.shape[1], a.shape[0]), cv2.CV_32F)
        (dx, dy), response = cv2.phaseCorrelate(a, b, self._window)
        fx, fy = dx / self._W, dy / (self._H)
        if response < self._min_response or max(abs(fx), abs(fy)) > self._max_fraction:
            return 0.0, 0.0
        return fx, fy


# Where the in-game model button sits (mod/argos: size="100%-238 40 100%-12 68") and
# the legend panel under it, in window pixels from the right edge and the top.
_PANEL_FROM_RIGHT, _PANEL_RIGHT_MARGIN = 238, 12
_BUTTON_TOP, _BUTTON_BOTTOM = 40, 68
_LEGEND_TOP, _LEGEND_ROW = 76, 20
_LEGEND_MAX_BOTTOM = 0.70  # stay above the bottom panels
_LEGEND_MIN_SHARE = 0.001
_PANEL_BGRA = (int(20 * 200 / 255), int(17 * 200 / 255), int(14 * 200 / 255), 200)


def _button_rect(width: int) -> tuple[int, int, int, int]:
    return (width - _PANEL_FROM_RIGHT, _BUTTON_TOP, width - _PANEL_RIGHT_MARGIN, _BUTTON_BOTTOM)


def _clear(bgra: np.ndarray, rect: tuple[int, int, int, int]) -> None:
    x0, y0, x1, y1 = rect
    bgra[max(0, y0) : y1, max(0, x0) : x1] = 0


class SegmentationPainter:
    """Colours a class map for the overlay: the class's colour at ``alpha``, premultiplied.

    Class 0 (unlabeled) and, when given, the game interface (white in
    ``ignore_mask_path``) stay fully transparent: the model never learnt the interface.
    """

    def __init__(
        self,
        colors_rgb: np.ndarray,
        alpha: float,
        ignore_mask_path: str = "",
        names: dict[int, str] | None = None,
    ) -> None:
        a = int(round(alpha * 255))
        # names given: a legend of the classes on screen, right under the in-game model
        # button; neither the button nor the legend gets painted over
        self._names = names
        self._swatch = colors_rgb[:, ::-1].astype(np.uint8)  # opaque BGR per class
        self._stats_key = 0
        self._stats: list[tuple[int, float]] = []
        lut = np.zeros((256, 4), dtype=np.uint8)
        bgr = colors_rgb[:, ::-1].astype(np.uint16)
        lut[: len(bgr), :3] = (bgr * a // 255).astype(np.uint8)  # premultiplied
        lut[: len(bgr), 3] = a
        lut[0] = 0
        self._lut = lut
        self._ignore_src: np.ndarray | None = None
        if ignore_mask_path:
            import cv2

            mask = cv2.imread(ignore_mask_path, cv2.IMREAD_GRAYSCALE)
            if mask is None:
                raise OSError(f"cannot read segmentation_ignore_mask {ignore_mask_path!r}")
            self._ignore_src = mask
        self._ignore: np.ndarray | None = None

    def paint(
        self,
        class_map: np.ndarray,
        width: int,
        height: int,
        shift: tuple[float, float] = (0.0, 0.0),
    ) -> np.ndarray:
        """Coloured map at ``width``x``height``, moved by ``shift`` (fractions of the size).

        Everything runs at the map's own resolution (move, clear the interface, colour)
        and only the final BGRA is scaled to the window: a 1080p colour lookup and mask
        cost about three times as much.
        """

        import cv2

        mh, mw = class_map.shape[:2]
        dx, dy = shift[0] * mw, shift[1] * mh
        if abs(dx) >= 0.5 or abs(dy) >= 0.5:
            moved = np.array([[1.0, 0.0, dx], [0.0, 1.0, dy]], dtype=np.float32)
            class_map = cv2.warpAffine(
                class_map, moved, (mw, mh), flags=cv2.INTER_NEAREST, borderValue=0
            )
        if self._ignore_src is not None:
            if self._ignore is None or self._ignore.shape != (mh, mw):
                self._ignore = (
                    cv2.resize(self._ignore_src, (mw, mh), interpolation=cv2.INTER_NEAREST) > 127
                )
            class_map = np.where(self._ignore, 0, class_map).astype(np.uint8)
        stats_source = class_map
        bgra = self._lut[class_map]
        if (mw, mh) != (width, height):
            bgra = cv2.resize(bgra, (width, height), interpolation=cv2.INTER_NEAREST)
        if self._names is not None:
            _clear(bgra, _button_rect(width))
            self._draw_legend(bgra, stats_source, width, height)
        return bgra

    def _classes_on_screen(self, class_map: np.ndarray) -> list[tuple[int, float]]:
        """(class id, share of the coloured pixels), largest first; computed once per map."""

        if id(class_map) != self._stats_key:
            counts = np.bincount(class_map.ravel(), minlength=256).astype(np.float64)
            counts[0] = 0.0  # unlabeled and the cleared interface are not coloured
            total = counts.sum()
            order = np.argsort(-counts)
            self._stats = [
                (int(c), float(counts[c] / total))
                for c in order
                if total > 0 and counts[c] / total >= _LEGEND_MIN_SHARE
            ]
            self._stats_key = id(class_map)
        return self._stats

    def _draw_legend(
        self, bgra: np.ndarray, class_map: np.ndarray, width: int, height: int
    ) -> None:
        import cv2

        assert self._names is not None
        x0, y0, x1 = width - _PANEL_FROM_RIGHT, _LEGEND_TOP, width - _PANEL_RIGHT_MARGIN
        rows = self._classes_on_screen(class_map)
        max_rows = max(0, int((height * _LEGEND_MAX_BOTTOM - y0 - 30) // _LEGEND_ROW))
        rows = rows[:max_rows]
        y1 = y0 + 30 + len(rows) * _LEGEND_ROW + 6
        bgra[y0:y1, x0:x1] = _PANEL_BGRA
        font = cv2.FONT_HERSHEY_SIMPLEX
        cv2.putText(bgra, "Argos: clases en pantalla", (x0 + 8, y0 + 20), font, 0.45,
                    (235, 235, 235, 255), 1, cv2.LINE_AA)  # fmt: skip
        for k, (class_id, share) in enumerate(rows):
            top = y0 + 30 + k * _LEGEND_ROW
            b, g, r = (int(v) for v in self._swatch[class_id])
            bgra[top + 3 : top + 17, x0 + 8 : x0 + 22] = (b, g, r, 255)
            label = f"{self._names.get(class_id, str(class_id))}"
            cv2.putText(bgra, label, (x0 + 30, top + 15), font, 0.45, (255, 255, 255, 255), 1,
                        cv2.LINE_AA)  # fmt: skip
            cv2.putText(bgra, f"{share * 100:4.1f}%", (x1 - 52, top + 15), font, 0.42,
                        (200, 200, 200, 255), 1, cv2.LINE_AA)  # fmt: skip


class ScreenOverlay:
    """A click-through, per-pixel-alpha window kept over the game's client area."""

    def __init__(self, window_title: str) -> None:
        self._title = window_title
        self._cond = threading.Condition()
        # builds the BGRA image for the current client size, on the window thread
        self._pending: Callable[[int, int], np.ndarray] | None = None
        # the newest motion-compensated builder: repainted between model updates, each
        # time against the newest capture, so the colours follow a pan at the window's
        # rate instead of the model's
        self._live: Callable[[int, int], np.ndarray] | None = None
        self._stop = False
        self._thread = threading.Thread(target=self._run, name="screen-overlay", daemon=True)
        self._thread.start()

    def show(self, frame_bgr: Any, annotated_bgr: Any) -> None:
        """Hand over the newest frame and its annotation (older ones are dropped)."""

        self._submit(lambda _w, _h: overlay_bgra(frame_bgr, annotated_bgr))

    def clear(self) -> None:
        """Show nothing (e.g. the in-game button turned Argos off)."""

        self._submit(lambda w, h: np.zeros((h, w, 4), dtype=np.uint8))

    def show_segmentation(
        self,
        class_map: np.ndarray,
        painter: SegmentationPainter,
        seen: np.ndarray | None = None,
        latest: Callable[[], np.ndarray | None] | None = None,
        motion: CameraMotion | None = None,
    ) -> None:
        """Hand over the newest class map; it is scaled and coloured on the window thread.

        With ``seen`` (the frame the model saw), ``latest`` (the newest capture) and
        ``motion``, the map is first moved by the camera's motion since ``seen``, so the
        colours stay on the terrain while the camera pans.
        """

        def build(w: int, h: int) -> np.ndarray:
            shift = (0.0, 0.0)
            if seen is not None and latest is not None and motion is not None:
                now = latest()
                if now is not None:
                    shift = motion.shift(seen, now)
            return painter.paint(class_map, w, h, shift)

        self._submit(build, live=seen is not None and latest is not None and motion is not None)

    def _submit(self, build: Callable[[int, int], np.ndarray], *, live: bool = False) -> None:
        with self._cond:
            self._pending = build
            self._live = build if live else None
            self._cond.notify()

    def close(self) -> None:
        with self._cond:
            self._stop = True
            self._cond.notify()
        self._thread.join(timeout=2.0)

    def _next(self) -> tuple[bool, Callable[[int, int], np.ndarray] | None]:
        """(stop?, the newest pending pair) after waiting briefly for one."""

        with self._cond:
            if self._pending is None and not self._stop:
                self._cond.wait(timeout=_REPAINT_S if self._live is not None else 0.05)
            pending, self._pending = self._pending, None
            if pending is None:
                pending = self._live  # no new map yet: repaint the last one, re-aligned
            return self._stop, pending

    def _run(self) -> None:  # the window thread: create, update and pump the window
        from zero_ad_eyes.infrastructure.acquisition.screen import (
            _win32_client_region,
            _win32_is_foreground,
        )

        win = _Win32Layered()
        visible = False
        try:
            while True:
                win.pump()
                stop, pending = self._next()
                if stop:
                    return
                try:
                    region = (
                        _win32_client_region(self._title)
                        if _win32_is_foreground(self._title)
                        else None
                    )
                except OSError:
                    region = None
                if region is None or region.width <= 0:
                    if visible:
                        win.hide()
                        visible = False
                    continue
                if pending is None:
                    continue
                win.update(pending(region.width, region.height), region.left, region.top)
                if not visible:
                    win.show()
                    visible = True
        finally:
            win.destroy()


def _declare(user32: Any, gdi32: Any, kernel32: Any) -> None:
    """Exact Win32 signatures: without them ctypes passes handles as 32-bit ints, and a
    64-bit handle overflows (or, worse, is silently truncated)."""

    w = wintypes
    pt = ctypes.POINTER
    sigs = {
        (kernel32, "GetModuleHandleW"): (w.HMODULE, [w.LPCWSTR]),
        (user32, "CreateWindowExW"): (
            w.HWND,
            [
                w.DWORD,
                w.LPCWSTR,
                w.LPCWSTR,
                w.DWORD,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_int,
                w.HWND,
                w.HMENU,
                w.HINSTANCE,
                w.LPVOID,
            ],
        ),
        (user32, "SetWindowDisplayAffinity"): (w.BOOL, [w.HWND, w.DWORD]),
        (user32, "GetDC"): (w.HDC, [w.HWND]),
        (user32, "ReleaseDC"): (ctypes.c_int, [w.HWND, w.HDC]),
        (user32, "PeekMessageW"): (w.BOOL, [pt(w.MSG), w.HWND, w.UINT, w.UINT, w.UINT]),
        (user32, "TranslateMessage"): (w.BOOL, [pt(w.MSG)]),
        (user32, "DispatchMessageW"): (ctypes.c_ssize_t, [pt(w.MSG)]),
        (user32, "UpdateLayeredWindow"): (
            w.BOOL,
            [
                w.HWND,
                w.HDC,
                pt(w.POINT),
                pt(w.SIZE),
                w.HDC,
                pt(w.POINT),
                w.COLORREF,
                pt(_BLENDFUNCTION),
                w.DWORD,
            ],
        ),
        (user32, "ShowWindow"): (w.BOOL, [w.HWND, ctypes.c_int]),
        (user32, "SetWindowPos"): (
            w.BOOL,
            [w.HWND, w.HWND, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, w.UINT],
        ),
        (user32, "DestroyWindow"): (w.BOOL, [w.HWND]),
        (gdi32, "CreateCompatibleDC"): (w.HDC, [w.HDC]),
        (gdi32, "CreateDIBSection"): (
            w.HBITMAP,
            [w.HDC, ctypes.c_void_p, w.UINT, pt(ctypes.c_void_p), w.HANDLE, w.DWORD],
        ),
        (gdi32, "SelectObject"): (w.HGDIOBJ, [w.HDC, w.HGDIOBJ]),
        (gdi32, "DeleteObject"): (w.BOOL, [w.HGDIOBJ]),
        (gdi32, "DeleteDC"): (w.BOOL, [w.HDC]),
    }
    for (lib, name), (restype, argtypes) in sigs.items():
        fn = getattr(lib, name)
        fn.restype, fn.argtypes = restype, argtypes


class _Win32Layered:
    """The raw Win32 layered window; every call must come from the creating thread."""

    def __init__(self) -> None:
        self._user32 = user32 = ctypes.windll.user32
        self._gdi32 = gdi32 = ctypes.windll.gdi32
        kernel32 = ctypes.windll.kernel32
        _declare(user32, gdi32, kernel32)
        # The predefined STATIC class needs no window procedure of our own.
        self._hwnd = user32.CreateWindowExW(
            _EX_STYLE, "STATIC", "Argos overlay", _WS_POPUP, 0, 0, 1, 1,
            None, None, kernel32.GetModuleHandleW(None), None,
        )  # fmt: skip
        if not self._hwnd:
            raise OSError("could not create the overlay window")
        user32.SetWindowDisplayAffinity(self._hwnd, _WDA_EXCLUDEFROMCAPTURE)
        self._screen_dc = user32.GetDC(None)
        self._mem_dc = gdi32.CreateCompatibleDC(self._screen_dc)
        self._bitmap: Any = None
        self._old: Any = None
        self._bits = ctypes.c_void_p()
        self._size = (0, 0)
        self._blend = _BLENDFUNCTION(_AC_SRC_OVER, 0, 255, _AC_SRC_ALPHA)
        self._msg = wintypes.MSG()

    def pump(self) -> None:
        msg = ctypes.byref(self._msg)
        while self._user32.PeekMessageW(msg, None, 0, 0, _PM_REMOVE):
            self._user32.TranslateMessage(msg)
            self._user32.DispatchMessageW(msg)

    def update(self, bgra: np.ndarray, left: int, top: int) -> None:
        h, w = bgra.shape[:2]
        if (w, h) != self._size:  # (re)allocate the 32-bit top-down DIB the window reads
            self._free_bitmap()
            header = _BITMAPINFOHEADER(
                ctypes.sizeof(_BITMAPINFOHEADER), w, -h, 1, 32, 0, 0, 0, 0, 0, 0
            )
            self._bitmap = self._gdi32.CreateDIBSection(
                self._mem_dc, ctypes.byref(header), 0, ctypes.byref(self._bits), None, 0
            )
            self._old = self._gdi32.SelectObject(self._mem_dc, self._bitmap)
            self._size = (w, h)
        ctypes.memmove(self._bits, np.ascontiguousarray(bgra).ctypes.data, w * h * 4)
        self._user32.UpdateLayeredWindow(
            self._hwnd,
            self._screen_dc,
            ctypes.byref(wintypes.POINT(left, top)),
            ctypes.byref(wintypes.SIZE(w, h)),
            self._mem_dc,
            ctypes.byref(wintypes.POINT(0, 0)),
            0,
            ctypes.byref(self._blend),
            _ULW_ALPHA,
        )

    def show(self) -> None:
        self._user32.ShowWindow(self._hwnd, _SW_SHOWNOACTIVATE)
        self._user32.SetWindowPos(self._hwnd, wintypes.HWND(_HWND_TOPMOST), 0, 0, 0, 0, _SWP_KEEP)

    def hide(self) -> None:
        self._user32.ShowWindow(self._hwnd, _SW_HIDE)

    def _free_bitmap(self) -> None:
        if self._bitmap is not None:
            self._gdi32.SelectObject(self._mem_dc, self._old)
            self._gdi32.DeleteObject(self._bitmap)
            self._bitmap = None

    def destroy(self) -> None:
        self._free_bitmap()
        self._gdi32.DeleteDC(self._mem_dc)
        self._user32.ReleaseDC(None, self._screen_dc)
        self._user32.DestroyWindow(self._hwnd)
