"""Exact distribution distance and trajectory geometry metrics for 2D synthetic tasks."""

from __future__ import annotations

from typing import Dict, Sequence

import numpy as np
from scipy.optimize import linear_sum_assignment
import torch


def compute_w2_exact(
    x_gen: torch.Tensor,
    x_real: torch.Tensor,
    max_samples: int = 1000,
    n_repeats: int = 2,
) -> float:
    """Compute exact empirical 2-Wasserstein distance via linear assignment.

    Uses SciPy's Jonker-Volgenant solver on non-overlapping blocks of size max_samples
    and averages across n_repeats blocks for low variance and fast execution (~0.2s).
    """
    xg = x_gen.detach().cpu().float()
    xr = x_real.detach().cpu().float()
    total = min(xg.shape[0], xr.shape[0])
    block = min(max_samples, total)
    repeats = max(1, min(n_repeats, total // block))

    w2_vals = []
    for r in range(repeats):
        s = r * block
        e = s + block
        a = xg[s:e]
        b = xr[s:e]
        cost_sq = torch.cdist(a, b, p=2.0).pow(2).numpy()
        row_ind, col_ind = linear_sum_assignment(cost_sq)
        w2_sq = float(cost_sq[row_ind, col_ind].mean())
        w2_vals.append(float(np.sqrt(max(w2_sq, 0.0))))
    return float(np.mean(w2_vals))


@torch.no_grad()
def compute_mmd_rbf(
    x_gen: torch.Tensor,
    x_real: torch.Tensor,
    sigmas: Sequence[float] = (0.1, 0.25, 0.5, 1.0, 2.0),
    max_samples: int = 4000,
    device: torch.device | None = None,
) -> float:
    """Compute unbiased multi-scale RBF kernel MMD^2 between generated and real 2D samples."""
    m = min(x_gen.shape[0], x_real.shape[0], max_samples)
    dev = device or x_gen.device
    xg = x_gen[:m].detach().to(dev, dtype=torch.float32)
    xr = x_real[:m].detach().to(dev, dtype=torch.float32)

    d_xx = torch.cdist(xg, xg, p=2.0).pow(2)
    d_yy = torch.cdist(xr, xr, p=2.0).pow(2)
    d_xy = torch.cdist(xg, xr, p=2.0).pow(2)

    diag_mask = ~torch.eye(m, dtype=torch.bool, device=dev)
    mmd2_total = 0.0
    for sigma in sigmas:
        gamma = 1.0 / (2.0 * sigma * sigma)
        k_xx = torch.exp(-gamma * d_xx)[diag_mask].mean()
        k_yy = torch.exp(-gamma * d_yy)[diag_mask].mean()
        k_xy = torch.exp(-gamma * d_xy).mean()
        mmd2_total += float((k_xx + k_yy - 2.0 * k_xy).item())
    return mmd2_total / float(len(sigmas))


def compute_trajectory_geometry(trajectory: torch.Tensor) -> Dict[str, float]:
    """Compute path straightness ratio and arc length from a recorded trajectory tensor.

    Args:
        trajectory: Tensor of shape (T_steps + 1, N, D).
    """
    traj = trajectory.detach().float()
    diffs = traj[1:] - traj[:-1]  # (T_steps, N, D)
    seg_lengths = diffs.flatten(2).norm(dim=2)  # (T_steps, N)
    total_path_len = seg_lengths.sum(dim=0)  # (N,)
    displacement = (traj[-1] - traj[0]).flatten(1).norm(dim=1)  # (N,)
    straightness_ratio = (displacement / total_path_len.clamp(min=1e-12)).mean().item()
    return {
        "straightness_ratio": float(straightness_ratio),
        "mean_path_length": float(total_path_len.mean().item()),
        "mean_displacement": float(displacement.mean().item()),
    }


def evaluate_2d_samples(
    x_gen: torch.Tensor,
    x_real: torch.Tensor,
    w2_samples: int = 1000,
    w2_repeats: int = 2,
    mmd_samples: int = 4000,
    device: torch.device | None = None,
) -> Dict[str, float]:
    """Return W2 distance, multi-scale RBF MMD, and summary moment errors."""
    w2 = compute_w2_exact(x_gen, x_real, max_samples=w2_samples, n_repeats=w2_repeats)
    mmd = compute_mmd_rbf(x_gen, x_real, max_samples=mmd_samples, device=device)

    xg = x_gen.detach().cpu().float()
    xr = x_real.detach().cpu().float()
    mean_err = float((xg.mean(dim=0) - xr.mean(dim=0)).norm().item())
    cov_g = torch.cov(xg.T)
    cov_r = torch.cov(xr.T)
    cov_err = float((cov_g - cov_r).norm(p="fro").item())
    return {
        "w2": w2,
        "mmd_rbf": mmd,
        "mean_l2_err": mean_err,
        "cov_fro_err": cov_err,
    }
