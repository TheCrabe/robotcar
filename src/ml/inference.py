"""Load a trained MLP and turn raw raycasts into driving actions."""

import logging
from pathlib import Path

import numpy as np
import torch

from src.ml.dataset import normalize_observations
from src.ml.model import DrivingMLP

logger = logging.getLogger(__name__)


class ModelDriver:
    """Wraps a trained checkpoint as a callable: raw_obs → [accel, steer]."""

    def __init__(self, checkpoint_path: str | Path):
        ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        self.num_rays = ckpt["num_rays"]
        self.hidden = ckpt["hidden"]
        self.model = DrivingMLP(num_rays=self.num_rays, hidden=self.hidden)
        self.model.load_state_dict(ckpt["state_dict"])
        self.model.eval()
        logger.info(
            "Loaded checkpoint %s (epoch %d, val_loss %.4f, %d rays → %d hidden)",
            checkpoint_path, ckpt["epoch"], ckpt["val_loss"],
            self.num_rays, self.hidden,
        )

    @torch.no_grad()
    def get_action(self, raw_obs: np.ndarray) -> np.ndarray:
        """Take a single raw raycast vector, return ``[accel, steer]`` floats."""
        normalised = normalize_observations(raw_obs)
        x = torch.from_numpy(normalised).float().unsqueeze(0)  # add batch dim
        y = self.model(x).squeeze(0).numpy()
        return y.astype(np.float32)
