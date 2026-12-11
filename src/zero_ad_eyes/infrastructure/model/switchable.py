"""Switch the live segmentation model from inside the game (Windows branch, QoL).

The ``argos`` game mod adds a button to the match screen that saves the chosen model as
``argos.model`` in the game's ``user.cfg``. ``SwitchableModel`` is the
``PerceptionModel`` the live pipeline runs: it reads that key every ``poll_s`` and moves
to the chosen model, so the player changes models without leaving the game. The game
only stores a name; it never sees or runs the models (pixel-only inference holds).

A model is built the first time it is chosen, on a background thread, while the current
one keeps running; once built it stays loaded, so switching back is instant. ``off``
runs no model: no detections, and the overlay is told to clear.
"""

from __future__ import annotations

import os
import re
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from zero_ad_eyes.application.frames import Frame
from zero_ad_eyes.domain.detections import Detections
from zero_ad_eyes.domain.geometry import ScreenBBox

OFF = "off"
CHOICE_KEY = "argos.model"
_LINE = re.compile(r'^\s*argos\.model\s*=\s*"?([^"\s]+)"?\s*$')


def read_choice(cfg_path: Path) -> str | None:
    """The ``argos.model`` value in a 0 A.D. ``user.cfg``, or ``None`` if unset/unreadable."""

    try:
        text = cfg_path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None
    for line in text.splitlines():
        match = _LINE.match(line)
        if match:
            return match.group(1)
    return None


class SwitchableModel:
    """A ``PerceptionModel`` that runs whichever model the game's button chose."""

    def __init__(
        self,
        files: dict[str, str],
        build: Callable[[str], Any],
        *,
        choice_file: str,
        default: str,
        poll_s: float = 0.5,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if default != OFF and default not in files:
            raise ValueError(f"default model {default!r} is not one of {sorted(files)}")
        self._files = files
        self._build = build
        self._choice_file = Path(os.path.expandvars(choice_file)) if choice_file else None
        self._default = default
        self._poll_s = poll_s
        self._clock = clock
        self._lock = threading.Lock()
        self._loaded: dict[str, Any] = {}
        self._loading: set[str] = set()
        self._current = OFF
        self._wanted = default
        self._last_poll = float("-inf")
        self._listener: Callable[[Frame, Any], None] | None = None
        self._request(default, wait=True)  # the first model is built before the run starts

    # -- PerceptionModel ------------------------------------------------------

    def infer(self, frame: Frame, roi: ScreenBBox | None = None) -> Detections:
        self._poll()
        model = self._active()
        if model is None:
            if self._listener is not None:
                self._listener(frame, None)  # off: clear the overlay
            return Detections(frame_id=frame.meta.frame_id, items=())
        return model.infer(frame, roi)

    # -- what the overlay and the rest of Argos ask of a segmentation model ----

    @property
    def current(self) -> str:
        return self._current

    def set_class_map_listener(self, listener: Callable[[Frame, Any], None] | None) -> None:
        with self._lock:
            self._listener = listener
            for model in self._loaded.values():
                model.set_class_map_listener(listener)

    def class_map_for(self, frame_id: int) -> Any:
        model = self._active()
        return None if model is None else model.class_map_for(frame_id)

    def class_colors(self) -> Any:
        with self._lock:
            model = next(iter(self._loaded.values()))
        return model.class_colors()

    def __getattr__(self, name: str) -> Any:  # schema, segment(), ... of the active model
        model = self.__dict__.get("_loaded", {}).get(self.__dict__.get("_current"))
        if model is None:
            raise AttributeError(name)
        return getattr(model, name)

    # -- switching ------------------------------------------------------------

    def _active(self) -> Any:
        with self._lock:
            return self._loaded.get(self._current)

    def _poll(self) -> None:
        now = self._clock()
        if self._choice_file is None or now - self._last_poll < self._poll_s:
            return
        self._last_poll = now
        choice = read_choice(self._choice_file) or self._default
        if choice != OFF and choice not in self._files:
            return  # an unknown name in user.cfg: keep what runs
        if choice != self._wanted:
            self._wanted = choice
            self._request(choice, wait=False)

    def _request(self, name: str, *, wait: bool) -> None:
        if name == OFF:
            with self._lock:
                self._current = OFF
            return
        with self._lock:
            if name in self._loaded:
                self._current = name
                return
            if name in self._loading:
                return
            self._loading.add(name)
        if wait:
            self._load(name)
        else:
            threading.Thread(target=self._load, args=(name,), daemon=True).start()

    def _load(self, name: str) -> None:
        try:
            model = self._build(self._files[name])
        finally:
            with self._lock:
                self._loading.discard(name)
        with self._lock:
            if self._listener is not None:
                model.set_class_map_listener(self._listener)
            self._loaded[name] = model
            if self._wanted == name:  # still the one asked for (it may have changed meanwhile)
                self._current = name
