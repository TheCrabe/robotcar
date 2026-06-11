"""Load a trained MLP and turn raw raycasts into driving actions."""

import logging
from collections import deque
from pathlib import Path

import numpy as np
import torch

from src.ml.dataset import normalize_observations
from src.ml.model import DrivingMLP

logger = logging.getLogger(__name__)


class ModelDriver:
    """Wraps a trained checkpoint as a callable: raw_obs → [accel, steer].

    When ``stack_size > 1`` (read from the checkpoint), maintains a rolling
    buffer of the last N normalised frames and feeds them concatenated. The
    buffer is filled by repeating the first received frame, matching the
    cold-start padding used in dataset.stack_observations.
    """

    def __init__(self, checkpoint_path: str | Path):
        ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        self.num_rays = ckpt["num_rays"]
        self.hidden = ckpt["hidden"]
        self.stack_size = ckpt.get("stack_size", 1)
        self.model = DrivingMLP(
            num_rays=self.num_rays, hidden=self.hidden, stack_size=self.stack_size
        )
        self.model.load_state_dict(ckpt["state_dict"])
        self.model.eval()
        self._buffer: deque[np.ndarray] = deque(maxlen=self.stack_size)
        logger.info(
            "Loaded checkpoint %s (epoch %d, val_loss %.4f, %d rays × %d stack → %d hidden)",
            checkpoint_path, ckpt["epoch"], ckpt["val_loss"],
            self.num_rays, self.stack_size, self.hidden,
        )

    def reset(self) -> None:
        """Drop the temporal buffer (call on episode boundary if known)."""
        self._buffer.clear()

    @torch.no_grad()
    def get_action(self, raw_obs: np.ndarray) -> np.ndarray:
        """Take a single raw raycast vector, return ``[accel, steer]`` floats."""
        normalised = normalize_observations(raw_obs)
        if self.stack_size == 1:
            x = torch.from_numpy(normalised).float().unsqueeze(0)
            return self.model(x).squeeze(0).numpy().astype(np.float32)

        if not self._buffer:
            # Cold-start: fill the buffer with copies of the first frame so
            # the input is well-defined and matches the dataset's padding.
            for _ in range(self.stack_size):
                self._buffer.append(normalised)
        else:
            self._buffer.append(normalised)
        stacked = np.concatenate(list(self._buffer))
        x = torch.from_numpy(stacked).float().unsqueeze(0)
        return self.model(x).squeeze(0).numpy().astype(np.float32)
