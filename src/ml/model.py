"""Behavioral cloning model: a small MLP mapping raycasts to driving actions."""

import torch
import torch.nn as nn


class DrivingMLP(nn.Module):
    """Simple feed-forward network: rays → hidden → action.

    Architecture: ``num_rays → hidden → hidden → 2 (accel, steer)``,
    ReLU activations between layers, ``tanh`` on the output to bound
    predictions to [-1, 1] — matching the simulator's action range.

    Default ``hidden=64`` keeps the model under ~8k parameters: trivial to
    train on CPU, plenty of capacity for behavioral cloning on 70k samples.
    """

    def __init__(self, num_rays: int = 50, hidden: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(num_rays, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, 2),
            nn.Tanh(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


if __name__ == "__main__":
    model = DrivingMLP()
    n_params = sum(p.numel() for p in model.parameters())
    print(f"DrivingMLP: {n_params} trainable parameters")

    # Smoke test: forward on a batch of random "raycast" inputs
    x = torch.rand(8, 50)
    y = model(x)
    print(f"input  shape: {tuple(x.shape)}")
    print(f"output shape: {tuple(y.shape)}")
    print(f"output range: [{y.min().item():+.3f}, {y.max().item():+.3f}]")
