"""Hand-implemented Denoising Diffusion Probabilistic Models (DDPM) and DDIM sampler.

Time convention (see docs/math_derivations.md Section 1.1):
  - Discrete diffusion index k in {1, ..., T}, stored 0-indexed as idx = k - 1 in {0, ..., T-1}.
  - k = 0 corresponds to clean data x^(0) = x_1 ~ q_data; k = T corresponds to noise x^(T).
  - Normalized continuous time fed to the network is tau = k / T = 1 - t in (0, 1].
"""

from __future__ import annotations

from contextlib import nullcontext
import time
from typing import Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn


class DDPM:
    """DDPM training objectives (Simple MSE & VLB-weighted) and DDPM/DDIM samplers."""

    def __init__(
        self,
        num_steps: int = 1000,
        beta_start: float = 1e-4,
        beta_end: float = 2e-2,
        loss_type: str = "simple",
        device: torch.device = torch.device("cpu"),
    ) -> None:
        if loss_type not in ("simple", "vlb_weighted"):
            raise ValueError(f"Unsupported DDPM loss_type: {loss_type}")
        self.num_steps = num_steps
        self.beta_start = beta_start
        self.beta_end = beta_end
        self.loss_type = loss_type
        self.device = device

        # [Formula Ref: Eq. (2)] Linear variance schedule beta_1 < ... < beta_T
        betas = torch.linspace(beta_start, beta_end, num_steps, dtype=torch.float64)
        alphas = 1.0 - betas
        alpha_bars = torch.cumprod(alphas, dim=0)
        alpha_bars_prev = torch.cat([torch.ones(1, dtype=torch.float64), alpha_bars[:-1]], dim=0)

        # [Formula Ref: Eq. (6)] Posterior variance tilde_beta_k
        posterior_var = betas * (1.0 - alpha_bars_prev) / (1.0 - alpha_bars)
        posterior_var[0] = betas[0]

        # [Formula Ref: Eq. (8)] Original VLB weights w_k^VLB with sigma_k^2 = beta_k
        # Normalized to unit mean so the same learning rate is fair across simple vs. VLB.
        vlb_raw = betas / (2.0 * alphas * (1.0 - alpha_bars))
        vlb_weights = vlb_raw / vlb_raw.mean()

        # Store precomputed schedule buffers in float32 on target device
        self.betas = betas.float().to(device)
        self.alphas = alphas.float().to(device)
        self.alpha_bars = alpha_bars.float().to(device)
        self.alpha_bars_prev = alpha_bars_prev.float().to(device)
        self.sqrt_alpha_bars = torch.sqrt(alpha_bars).float().to(device)
        self.sqrt_one_minus_alpha_bars = torch.sqrt(1.0 - alpha_bars).float().to(device)
        self.posterior_var = posterior_var.float().to(device)
        self.posterior_std = torch.sqrt(posterior_var).float().to(device)
        self.posterior_mean_coef1 = (
            torch.sqrt(alpha_bars_prev) * betas / (1.0 - alpha_bars)
        ).float().to(device)
        self.posterior_mean_coef2 = (
            torch.sqrt(alphas) * (1.0 - alpha_bars_prev) / (1.0 - alpha_bars)
        ).float().to(device)
        self.vlb_weights = vlb_weights.float().to(device)

    @staticmethod
    def _broadcast(values: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        shape = (values.shape[0],) + (1,) * (target.ndim - 1)
        return values.reshape(shape)

    def q_sample(
        self,
        x0: torch.Tensor,
        step_idx: torch.Tensor,
        noise: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """[Formula Ref: Eq. (3)] Closed-form forward noising x^(k) = sqrt(ab_k) x^(0) + sqrt(1-ab_k) eps."""
        if noise is None:
            noise = torch.randn_like(x0)
        s1 = self._broadcast(self.sqrt_alpha_bars[step_idx], x0)
        s2 = self._broadcast(self.sqrt_one_minus_alpha_bars[step_idx], x0)
        return s1 * x0 + s2 * noise, noise

    def compute_loss(
        self,
        model: nn.Module,
        x_data: torch.Tensor,
        return_metrics: bool = False,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """[Formula Ref: Eq. (8), Eq. (9)] Compute DDPM noise-prediction MSE loss."""
        batch_size = x_data.shape[0]
        step_idx = torch.randint(0, self.num_steps, (batch_size,), device=x_data.device)
        x_k, noise = self.q_sample(x_data, step_idx)

        # Normalized continuous diffusion time tau = k / T in (0, 1]
        tau = (step_idx.float() + 1.0) / float(self.num_steps)
        eps_pred = model(x_k, tau)

        # Per-sample mean squared error over feature/spatial dimensions
        per_sample_mse = (eps_pred - noise).pow(2).flatten(1).mean(dim=1)
        if self.loss_type == "vlb_weighted":
            weights = self.vlb_weights[step_idx]
            loss = (weights * per_sample_mse).mean()
        else:
            loss = per_sample_mse.mean()

        metrics: Dict[str, float] = {}
        if return_metrics:
            metrics["raw_mse"] = float(per_sample_mse.mean().detach().item())
        return loss, metrics

    @torch.no_grad()
    def sample(
        self,
        model: nn.Module,
        shape: Tuple[int, ...],
        sampler: str = "ddim",
        nfe: int = 50,
        eta: Optional[float] = None,
        clip_range: Optional[Tuple[float, float]] = None,
        x_init: Optional[torch.Tensor] = None,
        record_traj_n: int = 0,
        use_amp_bf16: bool = False,
    ) -> Tuple[torch.Tensor, Dict[str, object]]:
        """Generate samples using standard DDPM reverse chain or DDIM accelerated solver.

        Args:
            sampler: 'ddpm' (stochastic, default eta=1.0) or 'ddim' (deterministic, default eta=0.0).
            nfe: Exact number of neural network forward evaluations (1 <= nfe <= num_steps).
            eta: Stochasticity parameter in [0, 1]; overrides sampler default if given.
            clip_range: Optional (min, max) clamp for predicted x^(0) (e.g. (-1, 1) for images).
            x_init: Optional fixed initial noise x^(T) ~ N(0, I) for paired trajectory comparison.
            record_traj_n: If > 0, record full trajectory for the first record_traj_n samples.
        """
        if sampler not in ("ddpm", "ddim"):
            raise ValueError(f"Unsupported DDPM sampler '{sampler}'. Use 'ddpm' or 'ddim'.")
        if not (1 <= nfe <= self.num_steps):
            raise ValueError(f"nfe must be in [1, {self.num_steps}], got {nfe}.")
        if eta is None:
            eta = 1.0 if sampler == "ddpm" else 0.0

        model.eval()
        x = (
            x_init.to(self.device).clone()
            if x_init is not None
            else torch.randn(shape, device=self.device)
        )

        # Build descending step index schedule of exact length nfe
        if nfe == 1:
            step_schedule = np.array([self.num_steps - 1], dtype=np.int64)
        elif nfe == self.num_steps:
            step_schedule = np.arange(self.num_steps - 1, -1, -1, dtype=np.int64)
        else:
            step_schedule = np.linspace(0, self.num_steps - 1, nfe, dtype=np.int64)[::-1]

        traj = []
        if record_traj_n > 0:
            traj.append(x[:record_traj_n].detach().cpu().clone())

        if self.device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()

        nfe_used = 0
        amp_enabled = use_amp_bf16 and self.device.type == "cuda"
        batch_size = x.shape[0]

        for i, idx in enumerate(step_schedule):
            idx_int = int(idx)
            prev_idx = int(step_schedule[i + 1]) if (i + 1 < len(step_schedule)) else -1
            tau = torch.full(
                (batch_size,), (idx_int + 1.0) / float(self.num_steps), device=self.device
            )

            amp_ctx = (
                torch.autocast(device_type="cuda", dtype=torch.bfloat16)
                if amp_enabled
                else nullcontext()
            )
            with amp_ctx:
                eps_pred = model(x, tau)
            eps_pred = eps_pred.float()
            nfe_used += 1

            ab_t = self.alpha_bars[idx_int]
            ab_prev = (
                self.alpha_bars[prev_idx]
                if prev_idx >= 0
                else torch.tensor(1.0, device=self.device)
            )

            # Reconstruct clean data estimate x0_hat from Eq. (3)
            x0_hat = (x - torch.sqrt(1.0 - ab_t) * eps_pred) / torch.sqrt(ab_t)
            if clip_range is not None:
                x0_hat = x0_hat.clamp(clip_range[0], clip_range[1])

            if prev_idx < 0:
                x = x0_hat
            elif sampler == "ddpm" and nfe == self.num_steps and eta == 1.0:
                # [Formula Ref: Eq. (6), Eq. (7)] Exact Ho et al. DDPM reverse step
                mean = (
                    self.posterior_mean_coef1[idx_int] * x0_hat
                    + self.posterior_mean_coef2[idx_int] * x
                )
                x = mean + self.posterior_std[idx_int] * torch.randn_like(x)
            else:
                # [Formula Ref: Eq. (10)] Unified DDIM (eta=0) / subsampled DDPM (eta=1)
                sigma = eta * torch.sqrt(
                    torch.clamp((1.0 - ab_prev) / (1.0 - ab_t), min=0.0)
                    * torch.clamp(1.0 - ab_t / ab_prev, min=0.0)
                )
                dir_coef = torch.sqrt(torch.clamp(1.0 - ab_prev - sigma.pow(2), min=0.0))
                x = torch.sqrt(ab_prev) * x0_hat + dir_coef * eps_pred
                if eta > 0.0:
                    x = x + sigma * torch.randn_like(x)

            if record_traj_n > 0:
                traj.append(x[:record_traj_n].detach().cpu().clone())

        if self.device.type == "cuda":
            torch.cuda.synchronize()
        wall_time = time.perf_counter() - t0

        info: Dict[str, object] = {
            "nfe_used": nfe_used,
            "wall_time_sec": wall_time,
            "sampler": sampler,
            "eta": eta,
        }
        if record_traj_n > 0:
            info["trajectory"] = torch.stack(traj, dim=0)  # (nfe+1, record_traj_n, ...)
        return x, info
