"""Records driving trajectories (observations + actions) for training."""

import csv
import logging
from datetime import datetime
from pathlib import Path

import numpy as np

logger = logging.getLogger(__name__)

DATA_DIR = Path(__file__).parent.parent / "data"


class DataCollector:
    """Writes observation-action pairs to CSV during manual driving sessions."""

    def __init__(self, num_rays: int, session_name: str | None = None):
        self.num_rays = num_rays
        self.session_name = session_name or datetime.now().strftime("%Y%m%d_%H%M%S")
        self.file_path = DATA_DIR / f"session_{self.session_name}.csv"
        self._file = None
        self._writer = None
        self._count = 0

    def _make_header(self) -> list[str]:
        ray_cols = [f"ray_{i}" for i in range(self.num_rays)]
        return ray_cols + ["steering", "acceleration"]

    def start(self) -> None:
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        self._file = open(self.file_path, "w", newline="")
        self._writer = csv.writer(self._file)
        self._writer.writerow(self._make_header())
        self._count = 0
        logger.info("Recording to %s", self.file_path)

    def record(self, observations: np.ndarray, action: np.ndarray) -> None:
        """Record one observation-action pair.

        Args:
            observations: raycast values, shape (num_rays,)
            action: [steering, acceleration]
        """
        if self._writer is None:
            return
        row = list(observations) + list(action)
        self._writer.writerow([f"{v:.6f}" for v in row])
        self._count += 1

    def stop(self) -> None:
        if self._file:
            self._file.close()
            self._file = None
            self._writer = None
            logger.info("Saved %d samples to %s", self._count, self.file_path)

    @property
    def sample_count(self) -> int:
        return self._count

    def __enter__(self):
        self.start()
        return self

    def __exit__(self, *args):
        self.stop()
