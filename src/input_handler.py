"""Keyboard input handler for manual car control.

Uses pynput to capture key presses in real-time without blocking.
Keys:
    Z/W (up)    : accelerate
    S (down)    : brake / reverse
    Q/A (left)  : steer left
    D (right)   : steer right
    SPACE       : emergency brake
    ESC         : quit
"""

import threading
from dataclasses import dataclass, field

import numpy as np


@dataclass
class InputState:
    """Thread-safe container for current input state."""

    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)
    _keys: set = field(default_factory=set, repr=False)
    quit_requested: bool = False

    def press(self, key: str) -> None:
        with self._lock:
            if key == "esc":
                self.quit_requested = True
            else:
                self._keys.add(key)

    def release(self, key: str) -> None:
        with self._lock:
            self._keys.discard(key)

    def get_action(self) -> np.ndarray:
        """Convert current key state to [steering, acceleration]."""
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
            if "brake" in self._keys:
                acceleration = -1.0
                steering = 0.0

            return np.array([steering, acceleration], dtype=np.float32)


# Key name normalization (supports AZERTY and QWERTY)
_KEY_MAP = {
    "z": "up",
    "w": "up",
    "s": "down",
    "q": "left",
    "a": "left",
    "d": "right",
    " ": "brake",
}


class KeyboardHandler:
    """Captures keyboard inputs via pynput in a background thread."""

    def __init__(self):
        self.state = InputState()
        self._listener = None

    def _normalize_key(self, key) -> str | None:
        """Convert a pynput key object to our internal key name."""
        from pynput.keyboard import Key

        if key == Key.esc:
            return "esc"
        try:
            char = key.char.lower() if key.char else None
        except AttributeError:
            return None
        return _KEY_MAP.get(char)

    def _on_press(self, key) -> None:
        name = self._normalize_key(key)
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

    @property
    def should_quit(self) -> bool:
        return self.state.quit_requested

    def __enter__(self):
        self.start()
        return self

    def __exit__(self, *args):
        self.stop()
