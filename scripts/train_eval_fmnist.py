"""Experiment 2: Fashion-MNIST Image Generation (DDPM vs. I-CFM vs. OT-CFM vs. OT-CFM+LogitNorm).

Supports resume (skips finished (method, seed) pairs unless --overwrite is passed),
VRAM caching, BF16 mixed precision on RTX 5090, exact NFE tracking, paired discretization
error evaluation, and lightweight visual grid exports.
"""

from __future__ import annotations

import argparse
from contextlib import nullcontext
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
from src.data import FashionMNISTDataModule
from src.metrics import FashionMNISTFeatureNet, evaluate_image_samples
from src.models import EMA, UNet28
from src.utils import (
    append_jsonl,
    ensure_dir,
    get_device,
    get_env_snapshot,
    load_json,
    save_json,
    set_seed,
)


def sample_in_batches_image(
    algo,
    family: str,
    model: torch.nn.Module,
    x_init_all: torch.Tensor,
    eval_cfg: Dict,
    batch_size: int,
    use_amp_bf16: bool,
    compute_dynamics: bool = False,
):
    """Generate all evaluation images from paired initial noise x_init_all."""
    n_total = x_init_all.shape[0]
    outs = []
    wall_time_total = 0.0
    nfe_used = None
    dyn_accum: Dict[str, List[float]] = {
        "straightness_ratio": [],
        "kinetic_energy": [],
        "straightness_error": [],
        "mean_path_length": [],
    }

    for start in range(0, n_total, batch_size):
        end = min(start + batch_size, n_total)
        x0_b = x_init_all[start:end]

        if family == "ddpm":
            samples_b, info = algo.sample(
                model=model,
                shape=tuple(x0_b.shape),
                sampler=eval_cfg["sampler"],
                nfe=int(eval_cfg["nfe"]),
                clip_range=(-1.0, 1.0),
                x_init=x0_b,
                use_amp_bf16=use_amp_bf16,
            )
        else:
            samples_b, info = algo.sample(
                model=model,
                shape=tuple(x0_b.shape),
                solver=eval_cfg["sampler"],
                nfe=int(eval_cfg["nfe"]),
                time_schedule=eval_cfg.get("time_schedule", "uniform"),
                schedule_power=float(eval_cfg.get("schedule_power", 1.5)),
                clip_range=(-1.0, 1.0),
                x_init=x0_b,
                compute_dynamics=compute_dynamics,
                use_amp_bf16=use_amp_bf16,
            )

        outs.append(samples_b.cpu())
        wall_time_total += float(info["wall_time_sec"])
        nfe_used = int(info["nfe_used"])
        if compute_dynamics:
            for k in dyn_accum:
                if k in info:
                    dyn_accum[k].append(float(info[k]))

    all_imgs = torch.cat(outs, dim=0)
    extra: Dict[str, object] = {
        "nfe_used": nfe_used,
        "wall_time_sec": wall_time_total,
    }
    if compute_dynamics and dyn_accum["kinetic_energy"]:
        for k, vals in dyn_accum.items():
            extra[k] = float(np.mean(vals))
    return all_imgs, extra


def to_uint8_grid_array(imgs: torch.Tensor) -> np.ndarray:
    """Convert [-1, 1] float tensor (N, 1, 28, 28) -> uint8 (N, 28, 28) for tiny storage."""
    arr = ((imgs.clamp(-1.0, 1.0) + 1.0) * 127.5).round().to(torch.uint8)
    return arr.squeeze(1).cpu().numpy()


def run_single_fmnist(
    method_cfg: Dict,
    seed: int,
    cfg: Dict,
    dm: FashionMNISTDataModule,
    feature_net: FashionMNISTFeatureNet,
    real_feats: np.ndarray,
    x_init_eval: torch.Tensor,
    out_dir: Path,
    device: torch.device,
    is_primary_seed: bool,
    overwrite: bool = False,
) -> None:
    method_name = method_cfg["name"]
    family = method_cfg["family"]

    log_dir = ensure_dir(out_dir / "raw_logs" / "fmnist")
    ckpt_dir = ensure_dir(out_dir / "checkpoints" / "fmnist")
    art_dir = ensure_dir(out_dir / "artifacts" / "fmnist")

    train_log_path = log_dir / f"{method_name}_seed{seed}_train.jsonl"
    eval_log_path = log_dir / f"{method_name}_seed{seed}_eval.json"
    ckpt_path = ckpt_dir / f"{method_name}_seed{seed}.pt"
    vis_path = art_dir / f"{method_name}_seed{seed}_grids.npz"

    if eval_log_path.exists() and not overwrite:
        print(f"[SKIP] FMNIST | {method_name} | seed={seed} (already done)")
        return

    set_seed(seed)
    m_cfg = cfg["model"]
    t_cfg = cfg["training"]
    e_cfg = cfg["evaluation"]

    model = UNet28(
        in_ch=int(m_cfg["in_ch"]),
        base_ch=int(m_cfg["base_ch"]),
        ch_mult=tuple(int(c) for c in m_cfg["ch_mult"]),
        time_dim=int(m_cfg["time_dim"]),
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

    epochs = int(t_cfg["epochs"])
    batch_size = int(t_cfg["batch_size"])
    steps_per_epoch = dm.num_train // batch_size
    total_updates = epochs * steps_per_epoch
    use_amp = bool(t_cfg.get("use_amp_bf16", True)) and device.type == "cuda"
    grad_clip = float(t_cfg["grad_clip"])

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(t_cfg["lr"]),
        weight_decay=float(t_cfg["weight_decay"]),
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=total_updates, eta_min=float(t_cfg["lr"]) * 0.05
    )

    if ckpt_path.exists() and not overwrite:
        print(f"[RESUME-EVAL] FMNIST | {method_name} | seed={seed} | loading saved checkpoint {ckpt_path}")
        saved_ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
        ema.load_state_dict(saved_ckpt["ema_state_dict"], device=device)
        train_time_sec = float(saved_ckpt["train_time_sec"])
        global_step = int(saved_ckpt.get("total_updates", total_updates))
    else:
        if train_log_path.exists():
            train_log_path.unlink()

        print(
            f"[TRAIN] FMNIST | {method_name} | seed={seed} | params={param_count:,} | "
            f"epochs={epochs} ({total_updates:,} updates) | bf16={use_amp}"
        )

        gen = torch.Generator().manual_seed(seed)
        if device.type == "cuda":
            torch.cuda.synchronize()
        t_train_start = time.perf_counter()

        global_step = 0
        for epoch in tqdm(range(1, epochs + 1), desc=f"FMNIST/{method_name}/s{seed}", leave=False):
            model.train()
            ep_losses = []
            ep_ot_ratios = []
            for imgs, _ in dm.iter_train_batches(batch_size=batch_size, generator=gen, drop_last=True):
                global_step += 1
                optimizer.zero_grad(set_to_none=True)
                amp_ctx = (
                    torch.autocast(device_type="cuda", dtype=torch.bfloat16)
                    if use_amp
                    else nullcontext()
                )
                with amp_ctx:
                    loss, extra_m = algo.compute_loss(
                        model, imgs, return_metrics=(global_step % 50 == 0)
                    )
                loss.backward()
                if grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                optimizer.step()
                scheduler.step()
                ema.update(model)

                ep_losses.append(float(loss.item()))
                if "ot_cost_ratio" in extra_m:
                    ep_ot_ratios.append(float(extra_m["ot_cost_ratio"]))

            rec = {
                "epoch": epoch,
                "global_step": global_step,
                "train_loss": float(np.mean(ep_losses)),
                "lr": float(scheduler.get_last_lr()[0]),
                "elapsed_sec": time.perf_counter() - t_train_start,
            }
            if ep_ot_ratios:
                rec["ot_cost_ratio"] = float(np.mean(ep_ot_ratios))
            append_jsonl(rec, train_log_path)

        if device.type == "cuda":
            torch.cuda.synchronize()
        train_time_sec = time.perf_counter() - t_train_start

        torch.save(
            {
                "method_cfg": method_cfg,
                "seed": seed,
                "model_cfg": m_cfg,
                "ema_state_dict": ema.state_dict(),
                "param_count": param_count,
                "train_time_sec": train_time_sec,
                "total_updates": global_step,
            },
            ckpt_path,
        )

    eval_model = ema.make_eval_model(model)

    # --- Evaluation across configured samplers and NFEs ---
    eval_list = e_cfg["ddpm_evals"] if family == "ddpm" else e_cfg["cfm_evals"]
    eval_batch_size = int(e_cfg["eval_batch_size"])
    grid_save_n = int(e_cfg["grid_save_n"])

    # Compute paired RK4-100 reference on first 2000 samples for discretization RMSE analysis
    ref_ode_subset = None
    ref_dynamics: Dict[str, float] = {}
    if family == "cfm":
        ref_n = min(2000, x_init_eval.shape[0])
        ref_ode_subset, ref_info = sample_in_batches_image(
            algo=algo,
            family="cfm",
            model=eval_model,
            x_init_all=x_init_eval[:ref_n],
            eval_cfg={"sampler": "rk4", "nfe": 100, "time_schedule": "uniform"},
            batch_size=eval_batch_size,
            use_amp_bf16=use_amp,
            compute_dynamics=True,
        )
        for k in ("straightness_ratio", "kinetic_energy", "straightness_error", "mean_path_length"):
            if k in ref_info:
                ref_dynamics[k] = float(ref_info[k])

    eval_records = []
    vis_grids: Dict[str, np.ndarray] = {}

    for ev in eval_list:
        sampler_name = ev["sampler"]
        target_nfe = int(ev["nfe"])
        sched = ev.get("time_schedule", "uniform")
        sched_pow = float(ev.get("schedule_power", 1.5))

        gen_imgs, s_info = sample_in_batches_image(
            algo=algo,
            family=family,
            model=eval_model,
            x_init_all=x_init_eval,
            eval_cfg=ev,
            batch_size=eval_batch_size,
            use_amp_bf16=use_amp,
            compute_dynamics=False,
        )
        img_metrics = evaluate_image_samples(
            feature_net=feature_net,
            real_feats=real_feats,
            gen_images=gen_imgs,
            device=device,
        )

        rec: Dict[str, object] = {
            "method": method_name,
            "family": family,
            "seed": seed,
            "sampler": sampler_name,
            "target_nfe": target_nfe,
            "nfe_used": int(s_info["nfe_used"]),
            "time_schedule": sched,
            "schedule_power": sched_pow if sched == "power" else None,
            "n_samples": int(gen_imgs.shape[0]),
            "wall_time_sec": float(s_info["wall_time_sec"]),
            "ms_per_sample": float(s_info["wall_time_sec"]) * 1000.0 / float(gen_imgs.shape[0]),
            **img_metrics,
        }
        if ref_ode_subset is not None:
            ref_n = ref_ode_subset.shape[0]
            disc_rmse = float(
                (gen_imgs[:ref_n] - ref_ode_subset).pow(2).flatten(1).mean(dim=1).sqrt().mean().item()
            )
            rec["discretization_rmse"] = disc_rmse

        eval_records.append(rec)

        if is_primary_seed and sched == "uniform":
            if target_nfe in (2, 5, 6, 8, 10, 20, 50, 100, 1000):
                tag = f"{sampler_name}_nfe{s_info['nfe_used']}"
                vis_grids[tag] = to_uint8_grid_array(gen_imgs[:grid_save_n])

        print(
            f"  [EVAL] {method_name} s{seed} | {sampler_name} NFE={s_info['nfe_used']} ({sched}) | "
            f"FID={img_metrics['fid']:.2f} | KID*1e3={img_metrics['kid_x1000']:.2f} | "
            f"time={s_info['wall_time_sec']:.2f}s"
        )

    save_json(
        {
            "method": method_name,
            "method_cfg": method_cfg,
            "seed": seed,
            "param_count": param_count,
            "train_time_sec": train_time_sec,
            "epochs": epochs,
            "total_updates": global_step,
            "batch_size": batch_size,
            "use_amp_bf16": use_amp,
            "ref_ode_dynamics": ref_dynamics,
            "evaluations": eval_records,
        },
        eval_log_path,
    )

    if is_primary_seed and vis_grids:
        np.savez_compressed(vis_path, **vis_grids)

    print(
        f"[DONE] FMNIST | {method_name} | seed={seed} | "
        f"train={train_time_sec:.1f}s | evals={len(eval_records)}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and evaluate Fashion-MNIST DDPM vs. Flow Matching.")
    parser.add_argument("--config", type=str, default=str(PROJECT_ROOT / "configs" / "fashion_mnist.json"))
    parser.add_argument("--data-dir", type=str, default=str(PROJECT_ROOT / "data"))
    parser.add_argument("--out-dir", type=str, default=str(PROJECT_ROOT / "results"))
    parser.add_argument("--methods", nargs="*", default=None, help="Optional subset of method names to run.")
    parser.add_argument("--seeds", nargs="*", type=int, default=None, help="Optional subset of seeds.")
    parser.add_argument("--epochs", type=int, default=None, help="Override training epochs.")
    parser.add_argument("--n-eval", type=int, default=None, help="Override n_eval_samples.")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    cfg = load_json(args.config)
    if args.epochs is not None:
        cfg["training"]["epochs"] = int(args.epochs)
    if args.n_eval is not None:
        cfg["evaluation"]["n_eval_samples"] = int(args.n_eval)

    out_dir = ensure_dir(args.out_dir)
    device = get_device(prefer_cuda=True)
    save_json(get_env_snapshot(), out_dir / "env_snapshot_fmnist.json")
    save_json(cfg, out_dir / "used_config_fmnist.json")

    ckpt_path = out_dir / "checkpoints" / "fmnist_feature_net.pt"
    real_feats_path = out_dir / "artifacts" / "fmnist" / "real_test_features.npy"
    if not ckpt_path.exists() or not real_feats_path.exists():
        raise FileNotFoundError(
            "Frozen Fashion-MNIST FeatureNet not found. Run scripts/train_classifier_fmnist.py first."
        )

    dm = FashionMNISTDataModule(
        data_dir=args.data_dir,
        device=device,
        gpu_cache=bool(cfg["training"].get("gpu_cache", True)),
        download=True,
    )

    # Save 64 real test images once for visual grid side-by-side comparison
    real_grid_path = ensure_dir(out_dir / "artifacts" / "fmnist") / "real_test_grid.npz"
    if not real_grid_path.exists():
        test_imgs, _ = dm.get_test_tensors()
        np.savez_compressed(real_grid_path, real=to_uint8_grid_array(test_imgs[:64]))

    ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
    feature_net = FashionMNISTFeatureNet(feature_dim=int(ckpt["feature_dim"])).to(device)
    feature_net.load_state_dict(ckpt["state_dict"])
    feature_net.eval()
    real_feats = np.load(real_feats_path)

    seeds = args.seeds if args.seeds else [int(s) for s in cfg["seeds"]]
    all_methods = cfg["methods"]
    if args.methods:
        all_methods = [m for m in all_methods if m["name"] in set(args.methods)]

    n_eval = int(cfg["evaluation"]["n_eval_samples"])
    g_eval = torch.Generator().manual_seed(202699)
    x_init_eval = torch.randn((n_eval, 1, 28, 28), generator=g_eval)

    for method_cfg in all_methods:
        for idx_s, seed in enumerate(seeds):
            run_single_fmnist(
                method_cfg=method_cfg,
                seed=seed,
                cfg=cfg,
                dm=dm,
                feature_net=feature_net,
                real_feats=real_feats,
                x_init_eval=x_init_eval,
                out_dir=out_dir,
                device=device,
                is_primary_seed=(idx_s == 0),
                overwrite=args.overwrite,
            )


if __name__ == "__main__":
    main()
