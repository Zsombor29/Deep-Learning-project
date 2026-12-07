from __future__ import annotations
import torch
from torch import nn


class CompactMLP(nn.Module):
    """Compact two-hidden-layer feed-forward neural network."""
    def __init__(self, n_features: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_features, 64),
            nn.ReLU(),
            nn.Dropout(0.05),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


class DeepMLP(nn.Module):
    """Deeper, regularized MLP with layer normalization."""
    def __init__(self, n_features: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_features, 128), nn.LayerNorm(128), nn.GELU(), nn.Dropout(0.15),
            nn.Linear(128, 96), nn.LayerNorm(96), nn.GELU(), nn.Dropout(0.12),
            nn.Linear(96, 64), nn.LayerNorm(64), nn.GELU(), nn.Dropout(0.10),
            nn.Linear(64, 32), nn.GELU(),
            nn.Linear(32, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


def build_model(name: str, n_features: int) -> nn.Module:
    if name == "CompactMLP":
        return CompactMLP(n_features)
    if name == "DeepMLP":
        return DeepMLP(n_features)
    raise ValueError(f"Unknown neural architecture: {name}")
