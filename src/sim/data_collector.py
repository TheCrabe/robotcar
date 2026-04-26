"""Records driving trajectories (observations + actions) for training.

Frames are buffered in memory. The buffer is persisted only on an explicit
``commit_buffer`` call (driven by the SPACE key in main.py). On a detected
sim reset (= crash) or on quit (ESC), the pending buffer is dropped — only
explicitly validated segments ever reach the CSV.
"""

import csv
import logging
from datetime import datetime
from pathlib import Path

import numpy as np

logger = logging.getLogger(__name__)

DATA_DIR = Path(__file__).parent.parent.parent / "data"


class DataCollector:
    def __init__(
        self,
        num_rays: int,
        session_name: str | None = None,
        track: str | None = None,
    ):
        self.num_rays = num_rays
        self.session_name = session_name or datetime.now().strftime("%Y%m%d_%H%M%S")
        self.track = track
        prefix = f"track-{track}_" if track else ""
        self.file_path = DATA_DIR / f"{prefix}session_{self.session_name}.csv"
        self._file = None
        self._writer = None
        self._count = 0
        self._buffer: list[tuple[np.ndarray, np.ndarray]] = []
        self._segments_kept = 0
        self._samples_dropped = 0

    def _make_header(self) -> list[str]:
        ray_cols = [f"ray_{i}" for i in range(self.num_rays)]
        return ray_cols + ["acceleration", "steering"]

    def start(self) -> None:
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        self._file = open(self.file_path, "w", newline="")
        self._writer = csv.writer(self._file)
        self._writer.writerow(self._make_header())
        self._count = 0
        logger.info("Recording to %s", self.file_path)

    def record(self, observations: np.ndarray, action: np.ndarray) -> None:
        if self._writer is None:
            return
        self._buffer.append((observations.copy(), action.copy()))

    def commit_buffer(self, reason: str = "quit") -> int:
        """Write the pending buffer to disk. Returns number of samples written."""
        n = len(self._buffer)
        if n == 0:
            return 0
        for obs, act in self._buffer:
            row = list(obs) + list(act)
            self._writer.writerow([f"{v:.6f}" for v in row])
        self._buffer.clear()
        self._count += n
        self._segments_kept += 1
        logger.info("Committed (%s): +%d samples (total kept: %d)", reason, n, self._count)
        return n

    def drop_buffer(self, reason: str = "crash") -> int:
        """Discard the pending buffer. Returns number of samples discarded."""
        n = len(self._buffer)
        if n == 0:
            return 0
        self._buffer.clear()
        self._samples_dropped += n
        logger.info("Dropped (%s): -%d samples discarded (total dropped: %d)",
                    reason, n, self._samples_dropped)
        return n

    def stop(self) -> None:
        # Quit does NOT auto-commit: anything still in buffer at ESC time is
        # considered unvalidated by the user (they would have pressed SPACE
        # if they wanted to keep it).
        if self._buffer:
            self.drop_buffer(reason="quit (uncommitted buffer discarded)")
        if self._file:
            self._file.close()
            self._file = None
            self._writer = None
            logger.info(
                "Session done: %d samples kept (%d segments) | %d samples dropped | %s",
                self._count, self._segments_kept, self._samples_dropped, self.file_path,
            )

    @property
    def sample_count(self) -> int:
        return self._count

    @property
    def buffer_size(self) -> int:
        return len(self._buffer)

    def __enter__(self):
        self.start()
        return self

    def __exit__(self, *args):
        self.stop()
