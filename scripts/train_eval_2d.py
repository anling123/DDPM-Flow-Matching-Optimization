"""Experiment 1: 2D Synthetic Distributions (DDPM vs. VLB vs. I-CFM vs. OT-CFM + Logit-Normal).

Saves:
  - Raw per-step training curves:   <out>/raw_logs/toy2d/<dataset>/<method>_seed<seed>_train.jsonl
  - Complete NFE evaluation JSON:   <out>/raw_logs/toy2d/<dataset>/<method>_seed<seed>_eval.json
  - Compact plotting artifact NPZ:  <out>/artifacts/toy2d/<dataset>/<method>_seed<seed>_vis.npz (first seed)
  - Model EMA checkpoint:           <out>/checkpoints/toy2d/<dataset>/<method>_seed<seed>.pt
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import time
from typing import Dict, List

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import torch
from tqdm import tqdm

from src.algorithms import DDPM, FlowMatching
from src.data import get_toy2d_splits
from src.metrics import compute_trajectory_geometry, evaluate_2d_samples
from src.models import EMA, TimeResidualMLP2D
from src.utils import (
    append_jsonl,
    ensure_dir,
    get_device,
    get_env_snapshot,
    load_json,
    save_json,
    set_seed,
)


def sample_in_batches_2d(
    algo,
    family: str,
    model: torch.nn.Module,
    x_init_all: torch.Tensor,
    eval_cfg: Dict,
    batch_size: int,
    record_traj_n: int = 0,
    compute_dynamics: bool = False,
):
    """Sample all evaluation points from fixed paired initial noise x_init_all."""
    n_total = x_init_all.shape[0]
    outs = []
    wall_time_total = 0.0
    nfe_used = None
    traj_out = None
    dyn_accum: Dict[str, List[float]] = {
        "straightness_ratio": [],
        "kinetic_energy": [],
        "straightness_error": [],
        "mean_path_length": [],
    }

    for start in range(0, n_total, batch_size):
        end = min(start + batch_size, n_total)
        x0_b = x_init_all[start:end]
        rec_n = min(record_traj_n, end - start) if start == 0 else 0

        if family == "ddpm":
            samples_b, info = algo.sample(
                model=model,
                shape=tuple(x0_b.shape),
                sampler=eval_cfg["sampler"],
                nfe=int(eval_cfg["nfe"]),
                clip_range=None,  # 2D data lives on [-2, 2]^2; never clip to [-1, 1]
                x_init=x0_b,
                record_traj_n=rec_n,
            )
        else:
            samples_b, info = algo.sample(
                model=model,
                shape=tuple(x0_b.shape),
                solver=eval_cfg["sampler"],
                nfe=int(eval_cfg["nfe"]),
                time_schedule=eval_cfg.get("time_schedule", "uniform"),
                schedule_power=float(eval_cfg.get("schedule_power", 1.5)),
                clip_range=None,
                x_init=x0_b,
                record_traj_n=rec_n,
                compute_dynamics=compute_dynamics,
            )

        outs.append(samples_b.cpu())
        wall_time_total += float(info["wall_time_sec"])
        nfe_used = int(info["nfe_used"])
        if rec_n > 0 and "trajectory" in info:
            traj_out = info["trajectory"]
        if compute_dynamics:
            for k in dyn_accum:
                if k in info:
                    dyn_accum[k].append(float(info[k]))

    all_samples = torch.cat(outs, dim=0)
    extra: Dict[str, object] = {
        "nfe_used": nfe_used,
        "wall_time_sec": wall_time_total,
    }
    if traj_out is not None:
        extra["trajectory"] = traj_out
        extra.update(compute_trajectory_geometry(traj_out))
    if compute_dynamics and dyn_accum["kinetic_energy"]:
        for k, vals in dyn_accum.items():
            extra[k] = float(np.mean(vals))
    return all_samples, extra


def run_single_2d(
    dataset_name: str,
    method_cfg: Dict,
    seed: int,
    cfg: Dict,
    splits: Dict[str, torch.Tensor],
    x_init_eval: torch.Tensor,
    out_dir: Path,
    device: torch.device,
    is_primary_seed: bool,
    overwrite: bool = False,
) -> None:
    method_name = method_cfg["name"]
    family = method_cfg["family"]

    log_dir = ensure_dir(out_dir / "raw_logs" / "toy2d" / dataset_name)
    ckpt_dir = ensure_dir(out_dir / "checkpoints" / "toy2d" / dataset_name)
    art_dir = ensure_dir(out_dir / "artifacts" / "toy2d" / dataset_name)

    train_log_path = log_dir / f"{method_name}_seed{seed}_train.jsonl"
    eval_log_path = log_dir / f"{method_name}_seed{seed}_eval.json"
    ckpt_path = ckpt_dir / f"{method_name}_seed{seed}.pt"
    vis_path = art_dir / f"{method_name}_seed{seed}_vis.npz"

    if eval_log_path.exists() and not overwrite:
        print(f"[SKIP] 2D {dataset_name} | {method_name} | seed={seed} (already done)")
        return

    if train_log_path.exists():
        train_log_path.unlink()

    set_seed(seed)
    m_cfg = cfg["model"]
    t_cfg = cfg["training"]
    e_cfg = cfg["evaluation"]

    model = TimeResidualMLP2D(
        data_dim=2,
        hidden_dim=int(m_cfg["hidden_dim"]),
        time_dim=int(m_cfg["time_dim"]),
        num_blocks=int(m_cfg["num_blocks"]),
    ).to(device)
    param_count = model.count_parameters()
    ema = EMA(model, decay=float(t_cfg["ema_decay"]))

    if family == "ddpm":
        algo = DDPM(
            num_steps=int(t_cfg["ddpm_num_steps"]),
            beta_start=float(t_cfg["ddpm_beta_start"]),
            beta_end=float(t_cfg["ddpm_beta_end"]),
            loss_type=method_cfg["loss_type"],
            device=device,
        )
    else:
        algo = FlowMatching(
            coupling=method_cfg["coupling"],
            time_sampling=method_cfg["time_sampling"],
            ot_block_size=int(t_cfg["ot_block_size"]),
            device=device,
        )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(t_cfg["lr"]),
        weight_decay=float(t_cfg["weight_decay"]),
    )
    num_steps = int(t_cfg["num_steps"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=num_steps, eta_min=float(t_cfg["lr"]) * 0.05
    )

    train_tensor = splits["train"].to(device)
    val_tensor = splits["val"].to(device)
    test_tensor = splits["test"]
    n_train = train_tensor.shape[0]
    batch_size = int(t_cfg["batch_size"])
    log_every = int(t_cfg["log_every"])
    grad_clip = float(t_cfg["grad_clip"])

    print(
        f"[TRAIN] 2D {dataset_name} | {method_name} | seed={seed} | "
        f"params={param_count:,} | steps={num_steps}"
    )

    if device.type == "cuda":
        torch.cuda.synchronize()
    t_train_start = time.perf_counter()

    model.train()
    running_loss = 0.0
    running_ot_ratio: List[float] = []
    pbar = tqdm(range(1, num_steps + 1), desc=f"{dataset_name}/{method_name}/s{seed}", leave=False)

    for step in pbar:
        idx = torch.randint(0, n_train, (batch_size,), device=device)
        batch_x = train_tensor[idx]

        optimizer.zero_grad(set_to_none=True)
        loss, extra_m = algo.compute_loss(model, batch_x, return_metrics=(step % log_every == 0))
        loss.backward()
        if grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()
        scheduler.step()
        ema.update(model)

        running_loss += float(loss.item())
        if "ot_cost_ratio" in extra_m:
            running_ot_ratio.append(float(extra_m["ot_cost_ratio"]))

        if step % log_every == 0 or step == num_steps:
            avg_loss = running_loss / (log_every if step % log_every == 0 else (step % log_every))
            running_loss = 0.0

            # Quick validation loss on fixed subset for overfitting / stability check
            model.eval()
            with torch.no_grad():
                v_loss, _ = algo.compute_loss(model, val_tensor[: min(2048, len(val_tensor))])
            model.train()

            rec = {
                "step": step,
                "train_loss": avg_loss,
                "val_loss": float(v_loss.item()),
                "lr": float(scheduler.get_last_lr()[0]),
                "elapsed_sec": time.perf_counter() - t_train_start,
            }
            if running_ot_ratio:
                rec["ot_cost_ratio"] = float(np.mean(running_ot_ratio))
                running_ot_ratio.clear()
            append_jsonl(rec, train_log_path)
            pbar.set_postfix(loss=f"{avg_loss:.4f}", val=f"{v_loss.item():.4f}")

    if device.type == "cuda":
        torch.cuda.synchronize()
    train_time_sec = time.perf_counter() - t_train_start

    eval_model = ema.make_eval_model(model)
    torch.save(
        {
            "dataset": dataset_name,
            "method_cfg": method_cfg,
            "seed": seed,
            "model_cfg": m_cfg,
            "ema_state_dict": ema.state_dict(),
            "param_count": param_count,
            "train_time_sec": train_time_sec,
        },
        ckpt_path,
    )

    # --- Evaluation across all configured samplers and NFEs ---
    eval_list = e_cfg["ddpm_evals"] if family == "ddpm" else e_cfg["cfm_evals"]
    eval_batch_size = int(e_cfg["eval_batch_size"])
    traj_save_n = int(e_cfg["traj_save_n"])

    # For CFM models, first compute high-order near-exact ODE reference (RK4 at max NFE=100)
    # to decompose total error into training optimization error vs. discretization error (Eq. 24).
    ref_ode_samples = None
    ref_dynamics: Dict[str, float] = {}
    if family == "cfm":
        ref_nfe = max(int(x["nfe"]) for x in eval_list if x["sampler"] == "rk4") if any(
            x["sampler"] == "rk4" for x in eval_list
        ) else 100
        ref_ode_samples, ref_info = sample_in_batches_2d(
            algo=algo,
            family="cfm",
            model=eval_model,
            x_init_all=x_init_eval,
            eval_cfg={"sampler": "rk4", "nfe": ref_nfe, "time_schedule": "uniform"},
            batch_size=eval_batch_size,
            record_traj_n=0,
            compute_dynamics=True,
        )
        for k in ("straightness_ratio", "kinetic_energy", "straightness_error", "mean_path_length"):
            if k in ref_info:
                ref_dynamics[k] = float(ref_info[k])

    eval_records = []
    vis_payload: Dict[str, np.ndarray] = {}
    if is_primary_seed:
        vis_payload["real_test"] = test_tensor[:2000].cpu().numpy().astype(np.float32)

    for ev in eval_list:
        sampler_name = ev["sampler"]
        target_nfe = int(ev["nfe"])
        sched = ev.get("time_schedule", "uniform")
        sched_pow = float(ev.get("schedule_power", 1.5))

        want_traj = (
            (family == "ddpm" and sampler_name == "ddim" and target_nfe in (10, 50, 100))
            or (family == "ddpm" and sampler_name == "ddpm" and target_nfe == int(t_cfg["ddpm_num_steps"]))
            or (family == "cfm" and sampler_name == "euler" and sched == "uniform" and target_nfe in (10, 50, 100))
        )
        want_dyn = family == "cfm" and sched == "uniform" and target_nfe >= 10

        gen_samples, s_info = sample_in_batches_2d(
            algo=algo,
            family=family,
            model=eval_model,
            x_init_all=x_init_eval,
            eval_cfg=ev,
            batch_size=eval_batch_size,
            record_traj_n=traj_save_n if want_traj else 0,
            compute_dynamics=want_dyn,
        )
        dist_metrics = evaluate_2d_samples(
            x_gen=gen_samples,
            x_real=test_tensor,
            w2_samples=int(e_cfg["w2_samples"]),
            w2_repeats=int(e_cfg["w2_repeats"]),
            mmd_samples=int(e_cfg["mmd_samples"]),
            device=device,
        )

        rec: Dict[str, object] = {
            "dataset": dataset_name,
            "method": method_name,
            "family": family,
            "seed": seed,
            "sampler": sampler_name,
            "target_nfe": target_nfe,
            "nfe_used": int(s_info["nfe_used"]),
            "time_schedule": sched,
            "schedule_power": sched_pow if sched == "power" else None,
            "wall_time_sec": float(s_info["wall_time_sec"]),
            "ms_per_1k_samples": float(s_info["wall_time_sec"]) * 1000.0 / (len(gen_samples) / 1000.0),
            **dist_metrics,
        }
        for k in ("straightness_ratio", "kinetic_energy", "straightness_error", "mean_path_length"):
            if k in s_info:
                rec[k] = float(s_info[k])

        if ref_ode_samples is not None:
            # Paired trajectory endpoint discretization RMSE ||x_1^(K)(x0) - x_1^ODE(x0)||_2
            disc_rmse = float(
                (gen_samples - ref_ode_samples).pow(2).sum(dim=1).mean().sqrt().item()
            )
            rec["discretization_rmse"] = disc_rmse

        eval_records.append(rec)

        if is_primary_seed:
            tag = f"{sampler_name}_nfe{s_info['nfe_used']}_{sched}"
            if sched == "uniform" and sampler_name in ("ddpm", "ddim", "euler", "heun", "rk4"):
                if target_nfe in (2, 5, 6, 8, 10, 20, 50, 100, int(t_cfg["ddpm_num_steps"])):
                    vis_payload[f"samples_{tag}"] = gen_samples[:2000].numpy().astype(np.float32)
            if want_traj and "trajectory" in s_info:
                vis_payload[f"traj_{tag}"] = s_info["trajectory"].numpy().astype(np.float32)

    summary_payload = {
        "dataset": dataset_name,
        "method": method_name,
        "method_cfg": method_cfg,
        "seed": seed,
        "param_count": param_count,
        "train_time_sec": train_time_sec,
        "num_steps": num_steps,
        "batch_size": batch_size,
        "ref_ode_dynamics": ref_dynamics,
        "evaluations": eval_records,
    }
    save_json(summary_payload, eval_log_path)

    if is_primary_seed and vis_payload:
        np.savez_compressed(vis_path, **vis_payload)

    print(
        f"[DONE] 2D {dataset_name} | {method_name} | seed={seed} | "
        f"train={train_time_sec:.1f}s | evals={len(eval_records)}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and evaluate 2D DDPM vs. Flow Matching.")
    parser.add_argument("--config", type=str, default=str(PROJECT_ROOT / "configs" / "toy2d.json"))
    parser.add_argument("--out-dir", type=str, default=str(PROJECT_ROOT / "results"))
    parser.add_argument("--smoke", action="store_true", help="Run smoke_test.json['toy2d'] config.")
    parser.add_argument("--overwrite", action="store_true", help="Re-run even if eval JSON exists.")
    args = parser.parse_args()

    if args.smoke:
        cfg = load_json(PROJECT_ROOT / "configs" / "smoke_test.json")["toy2d"]
    else:
        cfg = load_json(args.config)

    out_dir = ensure_dir(args.out_dir)
    device = get_device(prefer_cuda=True)
    save_json(get_env_snapshot(), out_dir / "env_snapshot_2d.json")
    save_json(cfg, out_dir / "used_config_2d.json")

    seeds = [int(s) for s in cfg["seeds"]]
    n_eval = int(cfg["evaluation"]["n_eval_samples"])

    for dataset_name in cfg["datasets"]:
        splits = get_toy2d_splits(
            name=dataset_name,
            n_train=int(cfg["n_train"]),
            n_val=int(cfg["n_val"]),
            n_test=int(cfg["n_test"]),
            data_seed=int(cfg["data_seed"]),
        )
        # Fixed paired initial noise shared across all methods for apples-to-apples trajectories
        g_eval = torch.Generator().manual_seed(int(cfg["data_seed"]) + 999)
        x_init_eval = torch.randn((n_eval, 2), generator=g_eval)

        for method_cfg in cfg["methods"]:
            for idx_s, seed in enumerate(seeds):
                run_single_2d(
                    dataset_name=dataset_name,
                    method_cfg=method_cfg,
                    seed=seed,
                    cfg=cfg,
                    splits=splits,
                    x_init_eval=x_init_eval,
                    out_dir=out_dir,
                    device=device,
                    is_primary_seed=(idx_s == 0),
                    overwrite=args.overwrite,
                )


if __name__ == "__main__":
    main()
