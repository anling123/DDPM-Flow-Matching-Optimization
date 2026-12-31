"""Preflight hardware, dependency, OT-solver, and dataset self-check for RTX 5090 server."""

from __future__ import annotations

import argparse
from contextlib import nullcontext
from pathlib import Path
import sys
import time

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import torch

from src.algorithms import DDPM, FlowMatching, compute_ot_coupling
from src.data import FashionMNISTDataModule, get_toy2d_splits
from src.models import TimeResidualMLP2D, UNet28
from src.utils import get_device, get_env_snapshot, save_json


def main() -> None:
    parser = argparse.ArgumentParser(description="Preflight check before full 5090 run.")
    parser.add_argument("--data-dir", type=str, default=str(PROJECT_ROOT / "data"))
    parser.add_argument("--out-dir", type=str, default=str(PROJECT_ROOT / "results"))
    parser.add_argument("--skip-fmnist", action="store_true", help="Skip Fashion-MNIST download check.")
    args = parser.parse_args()

    print("=== [1/5] Environment & Hardware Snapshot ===")
    env = get_env_snapshot()
    for k, v in env.items():
        print(f"  {k}: {v}")
    device = get_device(prefer_cuda=True)
    print(f"  selected_device: {device}")

    print("\n=== [2/5] Verify 2D Model + DDPM/CFM/OT-CFM Forward & Backward ===")
    splits = get_toy2d_splits("checkerboard", n_train=512, n_val=128, n_test=128)
    mlp = TimeResidualMLP2D(hidden_dim=256, time_dim=128, num_blocks=4).to(device)
    print(f"  TimeResidualMLP2D trainable params: {mlp.count_parameters():,}")
    x2d = splits["train"][:256].to(device)
    ddpm = DDPM(num_steps=1000, device=device)
    loss_ddpm, _ = ddpm.compute_loss(mlp, x2d)
    loss_ddpm.backward()
    mlp.zero_grad()

    fm_ot = FlowMatching(coupling="ot", time_sampling="logit_normal", ot_block_size=256, device=device)
    t0 = time.perf_counter()
    loss_ot, ot_info = fm_ot.compute_loss(mlp, x2d, return_metrics=True)
    loss_ot.backward()
    if device.type == "cuda":
        torch.cuda.synchronize()
    ot_step_ms = (time.perf_counter() - t0) * 1000.0
    print(
        f"  2D OT-CFM step OK | loss={loss_ot.item():.4f} | "
        f"ot_cost_ratio={ot_info['ot_cost_ratio']:.3f} | step_time={ot_step_ms:.2f} ms"
    )

    print("\n=== [3/5] Verify UNet28 (28x28) + BF16 Autocast + Image OT Speed ===")
    unet = UNet28(in_ch=1, base_ch=64, ch_mult=(1, 2, 2), time_dim=256).to(device)
    print(f"  UNet28 trainable params: {unet.count_parameters():,}")
    x_img = torch.randn(256, 1, 28, 28, device=device)
    t_ot0 = time.perf_counter()
    _, _, img_ot_m = compute_ot_coupling(torch.randn_like(x_img), x_img, block_size=256)
    img_ot_ms = (time.perf_counter() - t_ot0) * 1000.0
    print(
        f"  Image OT (B=256, D=784) OK | ot_cost_ratio={img_ot_m['ot_cost_ratio']:.3f} | "
        f"time={img_ot_ms:.2f} ms"
    )

    amp_enabled = device.type == "cuda"
    t_fwd0 = time.perf_counter()
    amp_ctx = (
        torch.autocast(device_type="cuda", dtype=torch.bfloat16)
        if amp_enabled
        else nullcontext()
    )
    with amp_ctx:
        loss_img, _ = fm_ot.compute_loss(unet, x_img)
    loss_img.backward()
    if device.type == "cuda":
        torch.cuda.synchronize()
    img_step_ms = (time.perf_counter() - t_fwd0) * 1000.0
    print(f"  UNet28 step (B=256, BF16={amp_enabled}) OK | loss={loss_img.item():.4f} | {img_step_ms:.2f} ms")

    print("\n=== [4/5] Verify Exact NFE Sampling Counters ===")
    _, info_ddim = ddpm.sample(mlp, (64, 2), sampler="ddim", nfe=10)
    _, info_euler = fm_ot.sample(mlp, (64, 2), solver="euler", nfe=10)
    _, info_heun = fm_ot.sample(mlp, (64, 2), solver="heun", nfe=10)
    _, info_rk4 = fm_ot.sample(mlp, (64, 2), solver="rk4", nfe=8)
    assert info_ddim["nfe_used"] == 10
    assert info_euler["nfe_used"] == 10
    assert info_heun["nfe_used"] == 10
    assert info_rk4["nfe_used"] == 8
    print("  Exact NFE assertions passed (DDIM=10, Euler=10, Heun=10, RK4=8).")

    print("\n=== [5/5] Check Fashion-MNIST Dataset Availability ===")
    if args.skip_fmnist:
        print("  Skipped Fashion-MNIST check (--skip-fmnist).")
    else:
        dm = FashionMNISTDataModule(data_dir=args.data_dir, device=device, gpu_cache=True, download=True)
        print(
            f"  Fashion-MNIST ready: train={dm.num_train}, test={dm.num_test}, "
            f"gpu_cache={dm.gpu_cache}, tensor_device={dm.train_images.device}"
        )

    save_json(env, Path(args.out_dir) / "env_snapshot.json")
    print(f"\nPreflight PASSED. Environment snapshot saved to {Path(args.out_dir) / 'env_snapshot.json'}")


if __name__ == "__main__":
    main()
