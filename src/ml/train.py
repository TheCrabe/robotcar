"""Train the behavioral cloning MLP on collected driving sessions.

Usage::

    python -m src.ml.train               # train with defaults
    python -m src.ml.train --epochs 100  # override knobs

Outputs:
    models/best.pt   — checkpoint with the lowest val loss across epochs
    models/last.pt   — checkpoint at the end of training
"""

import argparse
import logging
import time
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, WeightedRandomSampler

from src.ml.dataset import make_train_val
from src.ml.model import DrivingMLP

logger = logging.getLogger(__name__)
MODELS_DIR = Path(__file__).parent.parent.parent / "models"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Behavioral cloning trainer")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--hidden", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--val-fraction", type=float, default=0.2)
    parser.add_argument(
        "--weighted-sampling",
        action="store_true",
        help="Over-sample turn frames during training (counters dataset bias "
             "toward straight-line driving). See compute_sample_weights().",
    )
    parser.add_argument(
        "--stack-size",
        type=int,
        default=1,
        help="Stack the last N raycast frames into the model's input. "
             "Gives temporal context to disambiguate identical-looking "
             "frames during turns (combats compounding-error failures).",
    )
    parser.add_argument(
        "--alpha-steer",
        type=float,
        default=1.0,
        help="Sample-weight multiplier for |steering|. Higher = more "
             "aggressive over-sampling of turn frames. Used with "
             "--weighted-sampling. Default 1.0; try 5.0 to fight under-"
             "commitment in hard turns.",
    )
    parser.add_argument(
        "--alpha-accel",
        type=float,
        default=1.0,
        help="Sample-weight multiplier for (1 - acceleration). Higher = "
             "more over-sampling of brake/release frames.",
    )
    return parser.parse_args()


def axis_mse(pred: torch.Tensor, target: torch.Tensor) -> tuple[float, float]:
    """Return per-axis MSE (acceleration, steering) for diagnostics."""
    err = (pred - target) ** 2
    return err[:, 0].mean().item(), err[:, 1].mean().item()


def run_epoch(
    model: nn.Module,
    loader: DataLoader,
    loss_fn: nn.Module,
    optimizer: torch.optim.Optimizer | None,
) -> tuple[float, float, float]:
    """One pass over ``loader``. Trains if ``optimizer`` is given, else evals.

    Returns (mean_loss, mean_accel_mse, mean_steer_mse).
    """
    is_train = optimizer is not None
    model.train(is_train)

    total_loss, total_accel, total_steer, n = 0.0, 0.0, 0.0, 0
    with torch.set_grad_enabled(is_train):
        for x, y in loader:
            pred = model(x)
            loss = loss_fn(pred, y)

            if is_train:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

            bs = x.size(0)
            total_loss += loss.item() * bs
            a_mse, s_mse = axis_mse(pred, y)
            total_accel += a_mse * bs
            total_steer += s_mse * bs
            n += bs

    return total_loss / n, total_accel / n, total_steer / n


def main() -> None:
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")

    torch.manual_seed(args.seed)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    train_ds, val_ds, train_weights = make_train_val(
        val_fraction=args.val_fraction,
        seed=args.seed,
        stack_size=args.stack_size,
        alpha_steer=args.alpha_steer,
        alpha_accel=args.alpha_accel,
    )
    if args.weighted_sampling:
        sampler = WeightedRandomSampler(
            weights=torch.from_numpy(train_weights).double(),
            num_samples=len(train_weights),
            replacement=True,
        )
        train_loader = DataLoader(train_ds, batch_size=args.batch_size, sampler=sampler)
        logger.info(
            "Weighted sampling enabled (turn frames over-sampled ~%.0fx)",
            train_weights.max() / train_weights.min(),
        )
    else:
        train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False)

    # Probe the dataset to size the input layer. The training tensor is
    # already stacked, so we recover the per-frame ray count by dividing.
    input_dim = train_ds[0][0].shape[0]
    num_rays = input_dim // args.stack_size
    model = DrivingMLP(num_rays=num_rays, hidden=args.hidden, stack_size=args.stack_size)
    n_params = sum(p.numel() for p in model.parameters())
    logger.info(
        "Model: %d params (%d rays × %d stack = %d input → %d hidden → 2)",
        n_params, num_rays, args.stack_size, input_dim, args.hidden,
    )

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    loss_fn = nn.MSELoss()

    best_val = float("inf")
    t0 = time.time()
    for epoch in range(1, args.epochs + 1):
        tr_loss, tr_a, tr_s = run_epoch(model, train_loader, loss_fn, optimizer)
        va_loss, va_a, va_s = run_epoch(model, val_loader, loss_fn, None)

        marker = ""
        if va_loss < best_val:
            best_val = va_loss
            torch.save(
                {
                    "epoch": epoch,
                    "val_loss": va_loss,
                    "num_rays": num_rays,
                    "hidden": args.hidden,
                    "stack_size": args.stack_size,
                    "state_dict": model.state_dict(),
                },
                MODELS_DIR / "best.pt",
            )
            marker = "  ← best"

        logger.info(
            "epoch %3d | train MSE %.4f (a=%.4f s=%.4f) | val MSE %.4f (a=%.4f s=%.4f)%s",
            epoch, tr_loss, tr_a, tr_s, va_loss, va_a, va_s, marker,
        )

    torch.save(
        {
            "epoch": args.epochs,
            "val_loss": va_loss,
            "num_rays": num_rays,
            "hidden": args.hidden,
            "state_dict": model.state_dict(),
        },
        MODELS_DIR / "last.pt",
    )

    elapsed = time.time() - t0
    logger.info(
        "Done in %.1fs. best val MSE = %.4f → models/best.pt | last → models/last.pt",
        elapsed, best_val,
    )


if __name__ == "__main__":
    main()
