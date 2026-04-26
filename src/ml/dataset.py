"""Dataset loader for behavioral cloning on the racing simulator.

Reads the per-track CSVs produced by ``src/sim/data_collector.py``,
normalises raycast observations into [0, 1], and exposes a PyTorch
``Dataset`` ready for ``DataLoader``-driven training.
"""

import logging
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset, random_split

logger = logging.getLogger(__name__)

DATA_DIR = Path(__file__).parent.parent.parent / "data"

# Maximum raycast distance observed in collected sessions.
# Used both to clamp positive distances and as the "no-hit" replacement.
RAY_MAX_DISTANCE = 305.0


def normalize_observations(obs: np.ndarray) -> np.ndarray:
    """Map raw raycast values to [0, 1].

    Convention: -1 (no hit) → 1.0 (clear path), positive distance →
    ``distance / RAY_MAX_DISTANCE`` clipped to [0, 1].
    Semantically: 0 = wall right next to the car, 1 = nothing in sight.

    MUST be reused at inference time before feeding obs to the trained model.
    """
    out = obs.astype(np.float32).copy()
    out[out < 0] = RAY_MAX_DISTANCE
    out = np.clip(out, 0.0, RAY_MAX_DISTANCE) / RAY_MAX_DISTANCE
    return out


def load_track_csv(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Load one CSV. Returns (X, y) with X normalised, y = [accel, steer]."""
    data = np.loadtxt(path, delimiter=",", skiprows=1, dtype=np.float32)
    n_rays = data.shape[1] - 2
    raw_obs = data[:, :n_rays]
    actions = data[:, n_rays:]
    return normalize_observations(raw_obs), actions


def load_all_tracks(data_dir: Path = DATA_DIR) -> tuple[np.ndarray, np.ndarray]:
    """Concat all track-Track*.csv into one (X, y) dataset."""
    paths = sorted(data_dir.glob("track-Track*.csv"))
    if not paths:
        raise FileNotFoundError(f"No track CSV found in {data_dir}")

    Xs, ys = [], []
    for path in paths:
        x, y = load_track_csv(path)
        Xs.append(x)
        ys.append(y)
        logger.info("Loaded %s: %d samples", path.name, len(x))

    X = np.concatenate(Xs)
    y = np.concatenate(ys)
    logger.info(
        "Total: %d samples, %d ray features, %d action dims",
        X.shape[0], X.shape[1], y.shape[1],
    )
    return X, y


class DrivingDataset(Dataset):
    """PyTorch Dataset wrapping (obs, action) pairs as float32 tensors."""

    def __init__(self, X: np.ndarray, y: np.ndarray):
        self.X = torch.from_numpy(X).float()
        self.y = torch.from_numpy(y).float()

    def __len__(self) -> int:
        return len(self.X)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.X[idx], self.y[idx]


def make_train_val(
    val_fraction: float = 0.2,
    seed: int = 42,
    data_dir: Path = DATA_DIR,
) -> tuple[Dataset, Dataset]:
    """Build train/val datasets with a deterministic random split."""
    X, y = load_all_tracks(data_dir)
    full = DrivingDataset(X, y)
    n_val = int(len(full) * val_fraction)
    n_train = len(full) - n_val
    gen = torch.Generator().manual_seed(seed)
    return random_split(full, [n_train, n_val], generator=gen)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    train_ds, val_ds = make_train_val()
    print(f"\ntrain: {len(train_ds)} samples | val: {len(val_ds)} samples")
    x, y = train_ds[0]
    print(f"obs shape: {tuple(x.shape)}  action shape: {tuple(y.shape)}")
    print(f"obs range: [{x.min():.3f}, {x.max():.3f}]  "
          f"action range: [{y.min():.3f}, {y.max():.3f}]")
