"""Hand-implemented Conditional Flow Matching (I-CFM), Optimal Transport CFM (OT-CFM),
Logit-Normal time importance sampling, and fixed-NFE ODE numerical integrators.

Time convention (see docs/math_derivations.md Section 1.1):
  - Continuous time t in [0, 1].
  - t = 0: prior noise x_0 ~ N(0, I_d).
  - t = 1: target data x_1 ~ q_data.
  - Linear interpolation path: x_t = (1 - t) x_0 + t x_1, target velocity u_t = x_1 - x_0.
"""

from __future__ import annotations

from contextlib import nullcontext
import math
import time
from typing import Dict, Optional, Tuple

import numpy as np
from scipy.optimize import linear_sum_assignment
import torch
import torch.nn as nn


def compute_ot_coupling(
    x0: torch.Tensor,
    x1: torch.Tensor,
    block_size: int = 256,
) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, float]]:
    """[Formula Ref: Eq. (19)] Exact mini-batch discrete Optimal Transport coupling.

    Solves the linear assignment program:
        min_{P in B_m} sum_{i,j} P_{ij} ||x0_i - x1_j||_2^2
    via SciPy's modified Jonker-Volgenant solver.
    When batch_size > block_size, partitions into blocks of size block_size to keep
    exact O(m^3) assignment overhead within a few milliseconds per gradient step.
    """
    batch_size = x0.shape[0]
    x0_flat = x0.detach().reshape(batch_size, -1).float()
    x1_flat = x1.detach().reshape(batch_size, -1).float()

    # Baseline squared transport cost under independent random pairing
    indep_cost = (x0_flat - x1_flat).pow(2).sum(dim=1).mean().item()

    perm_indices = []
    ot_cost_sum = 0.0
    for start in range(0, batch_size, block_size):
        end = min(start + block_size, batch_size)
        c0 = x0_flat[start:end]
        c1 = x1_flat[start:end]
        # Pairwise squared Euclidean distance matrix on GPU/CPU
        cost_mat = torch.cdist(c0, c1, p=2.0).pow(2).cpu().numpy()
        row_ind, col_ind = linear_sum_assignment(cost_mat)
        ot_cost_sum += float(cost_mat[row_ind, col_ind].sum())
        perm_indices.append(torch.from_numpy(col_ind + start))

    col_perm = torch.cat(perm_indices, dim=0).to(device=x1.device, dtype=torch.long)
    x1_matched = x1[col_perm]
    ot_cost = ot_cost_sum / float(batch_size)
    metrics = {
        "indep_transport_cost": indep_cost,
        "ot_transport_cost": ot_cost,
        "ot_cost_ratio": ot_cost / max(indep_cost, 1e-12),
    }
    return x0, x1_matched, metrics


def build_time_grid(
    num_steps: int,
    schedule: str = "uniform",
    power: float = 1.5,
    device: torch.device = torch.device("cpu"),
) -> torch.Tensor:
    """Construct monotone ODE time discretization 0 = t_0 < t_1 < ... < t_N = 1."""
    s = torch.linspace(0.0, 1.0, num_steps + 1, device=device, dtype=torch.float32)
    if schedule == "uniform":
        grid = s
    elif schedule == "cosine":
        # Denser near endpoints t=0 and t=1, coarser in the linear middle
        grid = 0.5 * (1.0 - torch.cos(math.pi * s))
    elif schedule == "power":
        # power > 1 concentrates steps near t=0; 0 < power < 1 concentrates near t=1
        grid = s.pow(power)
    else:
        raise ValueError(f"Unsupported time grid schedule: {schedule}")
    grid[0] = 0.0
    grid[-1] = 1.0
    return grid


class FlowMatching:
    """Conditional Flow Matching (I-CFM & OT-CFM) training and ODE sampling."""

    def __init__(
        self,
        coupling: str = "independent",
        time_sampling: str = "uniform",
        logit_normal_mean: float = 0.0,
        logit_normal_std: float = 1.0,
        ot_block_size: int = 256,
        t_eps: float = 1e-5,
        device: torch.device = torch.device("cpu"),
    ) -> None:
        if coupling not in ("independent", "ot"):
            raise ValueError(f"Unsupported coupling '{coupling}'. Use 'independent' or 'ot'.")
        if time_sampling not in ("uniform", "logit_normal"):
            raise ValueError(
                f"Unsupported time_sampling '{time_sampling}'. Use 'uniform' or 'logit_normal'."
            )
        self.coupling = coupling
        self.time_sampling = time_sampling
        self.logit_normal_mean = logit_normal_mean
        self.logit_normal_std = logit_normal_std
        self.ot_block_size = ot_block_size
        self.t_eps = t_eps
        self.device = device

    def sample_time(self, batch_size: int, device: torch.device) -> torch.Tensor:
        """[Formula Ref: Eq. (20), Eq. (21)] Sample training time t in [t_eps, 1 - t_eps]."""
        if self.time_sampling == "uniform":
            t = torch.rand(batch_size, device=device)
        else:
            z = torch.randn(batch_size, device=device) * self.logit_normal_std + self.logit_normal_mean
            t = torch.sigmoid(z)
        return t.clamp(self.t_eps, 1.0 - self.t_eps)

    @staticmethod
    def _broadcast_t(t: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        shape = (t.shape[0],) + (1,) * (target.ndim - 1)
        return t.reshape(shape)

    def compute_loss(
        self,
        model: nn.Module,
        x_data: torch.Tensor,
        return_metrics: bool = False,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """[Formula Ref: Eq. (15), Eq. (16), Eq. (17), Eq. (19)] Compute linear CFM/OT-CFM loss."""
        batch_size = x_data.shape[0]
        x0 = torch.randn_like(x_data)
        x1 = x_data

        metrics: Dict[str, float] = {}
        if self.coupling == "ot":
            x0, x1, ot_metrics = compute_ot_coupling(x0, x1, block_size=self.ot_block_size)
            if return_metrics:
                metrics.update(ot_metrics)

        t = self.sample_time(batch_size, device=x_data.device)
        t_b = self._broadcast_t(t, x_data)

        # [Formula Ref: Eq. (15), Eq. (16)] Linear interpolation state and target velocity
        x_t = (1.0 - t_b) * x0 + t_b * x1
        u_t = x1 - x0

        # [Formula Ref: Eq. (17)] Velocity field regression MSE loss
        v_pred = model(x_t, t)
        loss = (v_pred - u_t).pow(2).flatten(1).mean()
        return loss, metrics

    @torch.no_grad()
    def sample(
        self,
        model: nn.Module,
        shape: Tuple[int, ...],
        solver: str = "euler",
        nfe: int = 50,
        time_schedule: str = "uniform",
        schedule_power: float = 1.5,
        clip_range: Optional[Tuple[float, float]] = None,
        x_init: Optional[torch.Tensor] = None,
        record_traj_n: int = 0,
        compute_dynamics: bool = False,
        use_amp_bf16: bool = False,
    ) -> Tuple[torch.Tensor, Dict[str, object]]:
        """[Formula Ref: Eq. (22)] Integrate dx/dt = v_theta(x, t) from t=0 to t=1 under exact NFE budget.

        Args:
            solver: 'euler' (1 NFE/step), 'heun' (2 NFE/step), or 'rk4' (4 NFE/step).
            nfe: Target number of network function evaluations.
            time_schedule: 'uniform', 'cosine', or 'power'.
            clip_range: Optional final output clamp (e.g. (-1, 1) for images).
            x_init: Optional fixed initial noise x_0 ~ N(0, I).
            record_traj_n: Record intermediate trajectory for the first record_traj_n samples.
            compute_dynamics: If True, compute kinetic energy and straightness error along the ODE.
        """
        if solver not in ("euler", "heun", "rk4"):
            raise ValueError(f"Unsupported ODE solver '{solver}'. Use 'euler', 'heun', or 'rk4'.")

        evals_per_step = {"euler": 1, "heun": 2, "rk4": 4}[solver]
        num_steps = max(1, nfe // evals_per_step)
        t_grid = build_time_grid(
            num_steps=num_steps,
            schedule=time_schedule,
            power=schedule_power,
            device=self.device,
        )

        model.eval()
        x = (
            x_init.to(self.device).clone()
            if x_init is not None
            else torch.randn(shape, device=self.device)
        )
        x0_ref = x.clone() if compute_dynamics else None

        traj = []
        if record_traj_n > 0:
            traj.append(x[:record_traj_n].detach().cpu().clone())

        if self.device.type == "cuda":
            torch.cuda.synchronize()
        t0_wall = time.perf_counter()

        nfe_used = 0
        amp_enabled = use_amp_bf16 and self.device.type == "cuda"
        batch_size = x.shape[0]
        step_velocities = [] if compute_dynamics else None
        step_dts = [] if compute_dynamics else None
        path_length = (
            torch.zeros(batch_size, device=self.device) if compute_dynamics else None
        )

        def eval_v(x_in: torch.Tensor, t_scalar: torch.Tensor) -> torch.Tensor:
            nonlocal nfe_used
            t_vec = torch.full((batch_size,), float(t_scalar.item()), device=self.device)
            amp_ctx = (
                torch.autocast(device_type="cuda", dtype=torch.bfloat16)
                if amp_enabled
                else nullcontext()
            )
            with amp_ctx:
                out = model(x_in, t_vec)
            nfe_used += 1
            return out.float()

        for i in range(num_steps):
            t_cur = t_grid[i]
            t_next = t_grid[i + 1]
            dt = float((t_next - t_cur).item())
            x_prev = x

            if solver == "euler":
                v1 = eval_v(x, t_cur)
                x = x + dt * v1
                v_eff = v1
            elif solver == "heun":
                k1 = eval_v(x, t_cur)
                x_pred = x + dt * k1
                k2 = eval_v(x_pred, t_next)
                v_eff = 0.5 * (k1 + k2)
                x = x + dt * v_eff
            else:  # rk4
                t_mid = 0.5 * (t_cur + t_next)
                k1 = eval_v(x, t_cur)
                k2 = eval_v(x + 0.5 * dt * k1, t_mid)
                k3 = eval_v(x + 0.5 * dt * k2, t_mid)
                k4 = eval_v(x + dt * k3, t_next)
                v_eff = (k1 + 2.0 * k2 + 2.0 * k3 + k4) / 6.0
                x = x + dt * v_eff

            if compute_dynamics:
                seg_len = (x - x_prev).flatten(1).norm(dim=1)
                path_length = path_length + seg_len
                step_velocities.append(v_eff.detach().flatten(1))
                step_dts.append(dt)

            if record_traj_n > 0:
                traj.append(x[:record_traj_n].detach().cpu().clone())

        if clip_range is not None:
            x = x.clamp(clip_range[0], clip_range[1])

        if self.device.type == "cuda":
            torch.cuda.synchronize()
        wall_time = time.perf_counter() - t0_wall

        info: Dict[str, object] = {
            "nfe_used": nfe_used,
            "num_steps": num_steps,
            "wall_time_sec": wall_time,
            "solver": solver,
            "time_schedule": time_schedule,
        }
        if record_traj_n > 0:
            info["trajectory"] = torch.stack(traj, dim=0)

        if compute_dynamics and x0_ref is not None and path_length is not None:
            # [Formula Ref: Eq. (18)] Dynamic OT kinetic energy & trajectory straightness
            displacement_vec = (x - x0_ref).flatten(1)
            displacement_norm = displacement_vec.norm(dim=1)
            straightness_ratio = (displacement_norm / path_length.clamp(min=1e-12)).mean().item()
            kinetic_energy = 0.0
            straightness_error = 0.0
            for v_step, dt_val in zip(step_velocities, step_dts):
                kinetic_energy += dt_val * v_step.pow(2).sum(dim=1).mean().item()
                straightness_error += dt_val * (displacement_vec - v_step).pow(2).sum(dim=1).mean().item()
            info["straightness_ratio"] = float(straightness_ratio)
            info["kinetic_energy"] = float(kinetic_energy)
            info["straightness_error"] = float(straightness_error)
            info["mean_path_length"] = float(path_length.mean().item())

        return x, info
