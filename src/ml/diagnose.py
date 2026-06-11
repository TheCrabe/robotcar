"""Diagnose how well the model reproduces human driving on a recorded CSV.

Computes per-frame prediction error and identifies the worst frames — which
typically correspond to the spots where compounding errors will start.

Usage:
    python -m src.ml.diagnose --model models/best_t2t3_capped073.pt \
        --csv data/track-Track2_session_20260426_210946.csv
"""

import argparse
from pathlib import Path

import numpy as np
import torch

from src.ml.dataset import load_track_csv, stack_observations
from src.ml.inference import ModelDriver


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--csv", required=True)
    parser.add_argument("--top-k", type=int, default=20)
    args = parser.parse_args()

    driver = ModelDriver(args.model)

    X, y = load_track_csv(Path(args.csv))
    print(f"\nLoaded {len(X)} frames from {Path(args.csv).name}")

    # Apply temporal stacking to match the model's expected input.
    X_stacked = stack_observations(X, driver.stack_size)

    # Run inference frame by frame (X is already normalised by load_track_csv,
    # so we bypass driver.get_action which would normalise twice)
    with torch.no_grad():
        x_t = torch.from_numpy(X_stacked).float()
        preds = driver.model(x_t).numpy()

    err = preds - y                     # signed
    abs_err = np.abs(err)

    print("\n=== Overall fit ===")
    print(f"  accel : mean |err| = {abs_err[:, 0].mean():.4f}  "
          f"max = {abs_err[:, 0].max():.4f}")
    print(f"  steer : mean |err| = {abs_err[:, 1].mean():.4f}  "
          f"max = {abs_err[:, 1].max():.4f}")
    print(f"  combined L2 mean = {np.linalg.norm(err, axis=1).mean():.4f}")

    print("\n=== Where the model UNDER-steers (sign-aware) ===")
    print("  (positive value = model steers less hard than human)")
    under = (np.abs(y[:, 1]) - np.abs(preds[:, 1]))
    print(f"  mean : {under.mean():+.4f}  | model {'under' if under.mean() > 0 else 'over'}-steers on average")

    print("\n=== Where the model THROTTLES MORE than human ===")
    over_accel = preds[:, 0] - y[:, 0]
    print(f"  mean : {over_accel.mean():+.4f}  | model {'over' if over_accel.mean() > 0 else 'under'}-throttles on average")
    n_over = int((over_accel > 0.1).sum())
    print(f"  frames where model throttles >0.1 more than human: {n_over} / {len(X)} ({100*n_over/len(X):.1f}%)")

    print(f"\n=== Top {args.top_k} worst frames (combined L2) ===")
    l2 = np.linalg.norm(err, axis=1)
    worst = np.argsort(l2)[::-1][:args.top_k]
    print(f"  {'frame':>6}  {'L2':>6}  {'human (a, s)':>16}  {'pred (a, s)':>16}")
    for i in worst:
        h = f"({y[i, 0]:+.2f}, {y[i, 1]:+.2f})"
        p = f"({preds[i, 0]:+.2f}, {preds[i, 1]:+.2f})"
        print(f"  {i:>6}  {l2[i]:6.3f}  {h:>16}  {p:>16}")

    # Bucket by what the human did
    print("\n=== Per-bucket error ===")
    buckets = [
        ("cruise (|s|<0.2, a>0.5)",      (np.abs(y[:, 1]) < 0.2) & (y[:, 0] > 0.5)),
        ("hard turn (|s|>0.7)",          np.abs(y[:, 1]) > 0.7),
        ("braking (a<0.2)",              y[:, 0] < 0.2),
        ("light turn (0.2<|s|<0.7)",     (np.abs(y[:, 1]) > 0.2) & (np.abs(y[:, 1]) < 0.7)),
    ]
    for name, mask in buckets:
        n = int(mask.sum())
        if n == 0:
            continue
        sub_l2 = l2[mask].mean()
        print(f"  {name:30s}  n={n:5d}  mean L2 = {sub_l2:.4f}")


if __name__ == "__main__":
    main()
