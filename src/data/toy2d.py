"""Reproducible 2D synthetic distribution generators for controlled optimization studies.

All datasets are scaled to approximately zero mean and ~O(1) standard deviation
so that base noise p_0 = N(0, I_2) and data p_1 = q_data share a well-conditioned scale.
"""

from __future__ import annotations

import math
from typing import Dict, Tuple

import numpy as np
import torch

TOY2D_DATASETS = ("checkerboard", "eight_gaussians")


def sample_checkerboard(n: int, rng: np.random.Generator) -> np.ndarray:
    """Sample n points from a 4x4 2D checkerboard distribution on [-2, 2]^2.

    Standard deviation per coordinate is approx 1.15.
    """
    x1 = rng.uniform(-2.0, 2.0, size=n)
    x2_base = rng.uniform(0.0, 1.0, size=n)
    shift = rng.integers(0, 2, size=n) * 2.0
    parity = np.floor(x1) % 2.0
    x2 = x2_base + shift - 2.0 + parity
    # Map any point that wrapped to [2, 3) back into [-2, -1)
    x2 = np.where(x2 >= 2.0, x2 - 4.0, x2)
    pts = np.stack([x1, x2], axis=1).astype(np.float32)
    return pts


def sample_eight_gaussians(
    n: int,
    rng: np.random.Generator,
    radius: float = 2.0,
    std: float = 0.14,
) -> np.ndarray:
    """Sample n points from an 8-mode isotropic Gaussian mixture arranged on a circle."""
    angles = np.linspace(0.0, 2.0 * math.pi, 8, endpoint=False)
    centers = np.stack([radius * np.cos(angles), radius * np.sin(angles)], axis=1)
    idx = rng.integers(0, 8, size=n)
    noise = rng.normal(loc=0.0, scale=std, size=(n, 2))
    pts = (centers[idx] + noise).astype(np.float32)
    return pts


def sample_toy2d(name: str, n: int, seed: int) -> torch.Tensor:
    """Generate a reproducible float32 tensor of shape (n, 2)."""
    rng = np.random.default_rng(seed)
    if name == "checkerboard":
        arr = sample_checkerboard(n, rng)
    elif name == "eight_gaussians":
        arr = sample_eight_gaussians(n, rng)
    else:
        raise ValueError(f"Unknown 2D dataset '{name}'. Expected one of {TOY2D_DATASETS}.")
    return torch.from_numpy(arr)


def get_toy2d_splits(
    name: str,
    n_train: int = 100_000,
    n_val: int = 10_000,
    n_test: int = 10_000,
    data_seed: int = 202601,
) -> Dict[str, torch.Tensor]:
    """Create fixed, non-overlapping train/val/test splits shared across all algorithms."""
    return {
        "train": sample_toy2d(name, n_train, seed=data_seed),
        "val": sample_toy2d(name, n_val, seed=data_seed + 1),
        "test": sample_toy2d(name, n_test, seed=data_seed + 2),
    }


def get_toy2d_bounds(name: str) -> Tuple[float, float]:
    """Recommended symmetric axis limits [-lim, lim] for plotting."""
    if name == "checkerboard":
        return (-2.6, 2.6)
    if name == "eight_gaussians":
        return (-2.8, 2.8)
    return (-3.0, 3.0)
