"""Keyboard input handler for manual car control.

Uses pynput to capture key presses in real-time without blocking.
Keys (any of the following groups works — layout-independent arrows recommended):
    Arrow Up / Z / W       : accelerate
    Arrow Down / S         : reverse
    Arrow Left / Q / A     : steer left
    Arrow Right / D        : steer right
    SPACE                  : commit current buffer (validate clean lap(s))
    ESC                    : quit (auto-commits remaining buffer)
"""

import logging
import threading
from dataclasses import dataclass, field

import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class InputState:
    """Thread-safe container for current input state."""

    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)
    _keys: set = field(default_factory=set, repr=False)
    quit_requested: bool = False
    _commit_pending: bool = False

    def press(self, key: str) -> None:
        with self._lock:
            if key == "esc":
                self.quit_requested = True
            elif key == "commit":
                self._commit_pending = True
            else:
                self._keys.add(key)

    def release(self, key: str) -> None:
        with self._lock:
            self._keys.discard(key)

    def consume_commit(self) -> bool:
        """Returns True iff a commit was requested since the last call (one-shot)."""
        with self._lock:
            if self._commit_pending:
                self._commit_pending = False
                return True
            return False

    def get_action(self) -> np.ndarray:
        """Convert current key state to [acceleration, steering] (sim convention)."""
        with self._lock:
            steering = 0.0
            acceleration = 0.0

            if "left" in self._keys:
                steering -= 1.0
            if "right" in self._keys:
                steering += 1.0
            if "up" in self._keys:
                acceleration += 1.0
            if "down" in self._keys:
                acceleration -= 1.0

            return np.array([acceleration, steering], dtype=np.float32)


# Key name normalization (supports AZERTY and QWERTY)
_KEY_MAP = {
    "z": "up",
    "w": "up",
    "s": "down",
    "q": "left",
    "a": "left",
    "d": "right",
}


class KeyboardHandler:
    """Captures keyboard inputs via pynput in a background thread."""

    def __init__(self, debug_keys: bool = False):
        self.state = InputState()
        self._listener = None
        self._debug_keys = debug_keys

    def _normalize_key(self, key) -> str | None:
        """Convert a pynput key object to our internal key name.

        Special keys (arrows, esc, space) are matched by enum identity, which
        is layout-independent. Letter keys fall back to ``key.char`` lookup —
        depending on the OS/backend this may report either the AZERTY-translated
        char or the US-positional char, so the map covers both families.
        """
        from pynput.keyboard import Key

        if key == Key.esc:
            return "esc"
        if key == Key.up:
            return "up"
        if key == Key.down:
            return "down"
        if key == Key.left:
            return "left"
        if key == Key.right:
            return "right"
        if key == Key.space:
            return "commit"
        try:
            char = key.char.lower() if key.char else None
        except AttributeError:
            return None
        return _KEY_MAP.get(char)

    def _on_press(self, key) -> None:
        name = self._normalize_key(key)
        if self._debug_keys:
            char = getattr(key, "char", None)
            logger.info("key press: raw=%r char=%r → %r", key, char, name)
        if name:
            self.state.press(name)

    def _on_release(self, key) -> None:
        name = self._normalize_key(key)
        if name:
            self.state.release(name)

    def start(self) -> None:
        from pynput.keyboard import Listener

        self._listener = Listener(on_press=self._on_press, on_release=self._on_release)
        self._listener.daemon = True
        self._listener.start()

    def stop(self) -> None:
        if self._listener:
            self._listener.stop()
            self._listener = None

    def get_action(self) -> np.ndarray:
        return self.state.get_action()

    def consume_commit(self) -> bool:
        """Returns True once if SPACE was pressed since last call."""
        return self.state.consume_commit()

    @property
    def should_quit(self) -> bool:
        return self.state.quit_requested

    def __enter__(self):
        self.start()
        return self

    def __exit__(self, *args):
        self.stop()
