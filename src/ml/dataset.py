"""Dataset loader for behavioral cloning on the racing simulator.

Reads the per-track CSVs produced by ``src/sim/data_collector.py``,
normalises raycast observations into [0, 1], and exposes a PyTorch
``Dataset`` ready for ``DataLoader``-driven training.
"""

import logging
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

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


def stack_observations(X: np.ndarray, stack_size: int) -> np.ndarray:
    """Concatenate consecutive frames so the model gets temporal context.

    For row ``i``, the output is ``concat(X[i-stack+1], ..., X[i])`` of shape
    ``(stack_size * num_rays,)``. For the first ``stack_size - 1`` rows
    (where there's no history), missing past frames are filled by repeating
    ``X[0]`` — matching the cold-start behavior of the inference buffer.

    Pass-through when ``stack_size == 1``.
    """
    if stack_size <= 1:
        return X
    n, d = X.shape
    pad = np.tile(X[0:1], (stack_size - 1, 1))
    padded = np.concatenate([pad, X], axis=0)
    out = np.empty((n, stack_size * d), dtype=X.dtype)
    for k in range(stack_size):
        out[:, k * d:(k + 1) * d] = padded[k:k + n]
    return out


def load_track_csv(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Load one CSV. Returns (X, y) with X normalised, y = [accel, steer]."""
    data = np.loadtxt(path, delimiter=",", skiprows=1, dtype=np.float32)
    n_rays = data.shape[1] - 2
    raw_obs = data[:, :n_rays]
    actions = data[:, n_rays:]
    return normalize_observations(raw_obs), actions


def load_all_tracks(
    data_dir: Path = DATA_DIR, stack_size: int = 1
) -> tuple[np.ndarray, np.ndarray]:
    """Concat all track-Track*.csv into one (X, y) dataset.

    Stacking is applied **per CSV** so frames from different tracks are never
    mixed into the same temporal context.
    """
    paths = sorted(data_dir.glob("track-Track*.csv"))
    if not paths:
        raise FileNotFoundError(f"No track CSV found in {data_dir}")

    Xs, ys = [], []
    for path in paths:
        x, y = load_track_csv(path)
        x = stack_observations(x, stack_size)
        Xs.append(x)
        ys.append(y)
        logger.info("Loaded %s: %d samples", path.name, len(x))

    X = np.concatenate(Xs)
    y = np.concatenate(ys)
    logger.info(
        "Total: %d samples, %d input features (%d rays × %d stack), %d action dims",
        X.shape[0], X.shape[1], X.shape[1] // stack_size, stack_size, y.shape[1],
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


def compute_sample_weights(
    y: np.ndarray,
    alpha_steer: float = 1.0,
    alpha_accel: float = 1.0,
    base: float = 0.1,
) -> np.ndarray:
    """Per-sample importance weights for ``WeightedRandomSampler``.

    ``weight = base + alpha_steer * |steering| + alpha_accel * (1 - accel)``

    Two axes pulled away from "easy baseline = full gas, straight":
      - ``|steering|``   → over-samples turn frames (the rare ones)
      - ``1 - accel``    → over-samples "let-off-the-gas" frames (the user
                            confirmed releasing accel is enough to slow
                            down the car; we want the model to learn WHEN
                            to release)

    With defaults (base=0.1, alpha_steer=1.0, alpha_accel=1.0):
      - cruising (straight, full gas) → weight = 0.10
      - hard turn while braking       → weight = 2.10  (= 21x more likely)
      - turn only or release only     → weight ≈ 1.10  (= 11x more likely)
    """
    abs_steer = np.abs(y[:, 1])
    release = 1.0 - y[:, 0]  # how far below full-gas the human was
    return (base + alpha_steer * abs_steer + alpha_accel * release).astype(np.float32)


def make_train_val(
    val_fraction: float = 0.2,
    seed: int = 42,
    data_dir: Path = DATA_DIR,
    stack_size: int = 1,
    alpha_steer: float = 1.0,
    alpha_accel: float = 1.0,
) -> tuple[Dataset, Dataset, np.ndarray]:
    """Build train/val datasets and per-sample weights for the train set.

    Returns ``(train_ds, val_ds, train_weights)``. ``train_weights`` is
    aligned with ``train_ds``'s sample order.
    """
    X, y = load_all_tracks(data_dir, stack_size=stack_size)

    rng = np.random.default_rng(seed)
    indices = rng.permutation(len(X))
    n_val = int(len(X) * val_fraction)
    val_idx = indices[:n_val]
    train_idx = indices[n_val:]

    train_ds = DrivingDataset(X[train_idx], y[train_idx])
    val_ds = DrivingDataset(X[val_idx], y[val_idx])
    train_weights = compute_sample_weights(
        y[train_idx], alpha_steer=alpha_steer, alpha_accel=alpha_accel
    )

    return train_ds, val_ds, train_weights


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    train_ds, val_ds, train_w = make_train_val()
    print(f"\ntrain: {len(train_ds)} samples | val: {len(val_ds)} samples")
    x, y = train_ds[0]
    print(f"obs shape: {tuple(x.shape)}  action shape: {tuple(y.shape)}")
    print(f"obs range: [{x.min():.3f}, {x.max():.3f}]  "
          f"action range: [{y.min():.3f}, {y.max():.3f}]")
    print(f"\ntrain weights: min={train_w.min():.2f}  max={train_w.max():.2f}  "
          f"mean={train_w.mean():.2f}  ratio_max/min={train_w.max()/train_w.min():.1f}x")
    # Buckets to see what the sampler will favour
    n_easy = int((train_w < 0.2).sum())              # full gas + straight
    n_mid = int(((train_w >= 0.2) & (train_w < 1.0)).sum())
    n_hard = int((train_w >= 1.0).sum())             # turn or release or both
    total = len(train_w)
    print(f"  easy   (w<0.2,  cruise)       : {n_easy:6d} ({100*n_easy/total:4.1f}%)")
    print(f"  mid    (0.2 ≤ w < 1.0)        : {n_mid:6d} ({100*n_mid/total:4.1f}%)")
    print(f"  hard   (w≥1.0, turn/release)  : {n_hard:6d} ({100*n_hard/total:4.1f}%)")
