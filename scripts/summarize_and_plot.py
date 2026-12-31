"""Aggregate raw experimental logs into mean +- std tables (CSV/MD/LaTeX) and publication figures.

Every reported table entry and every figure is computed strictly from raw logs under
`results/raw_logs/` and saved sample artifacts under `results/artifacts/`.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
import sys
from typing import Any, Dict, List, Tuple

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.utils import ensure_dir, load_json

# Clean publication styling
plt.rcParams.update(
    {
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "legend.fontsize": 8.5,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
        "lines.linewidth": 2.0,
        "lines.markersize": 5.5,
        "savefig.bbox": "tight",
        "savefig.dpi": 300,
    }
)

METHOD_LABELS = {
    "ddpm": "DDPM (Simple)",
    "ddpm_vlb": "DDPM (VLB-Weighted)",
    "cfm_indep_uniform": "I-CFM (Uniform)",
    "cfm_ot_uniform": "OT-CFM (Uniform)",
    "cfm_ot_logitnorm": "OT-CFM + LogitNorm",
}

METHOD_COLORS = {
    "ddpm": "#d62728",
    "ddpm_vlb": "#ff7f0e",
    "cfm_indep_uniform": "#1f77b4",
    "cfm_ot_uniform": "#2ca02c",
    "cfm_ot_logitnorm": "#9467bd",
}


def mean_std(vals: List[float]) -> Tuple[float, float]:
    arr = np.asarray(vals, dtype=np.float64)
    if arr.size == 0:
        return float("nan"), float("nan")
    if arr.size == 1:
        return float(arr[0]), 0.0
    return float(np.mean(arr)), float(np.std(arr, ddof=1))


def fmt_ms(mean_v: float, std_v: float, digits: int = 4) -> str:
    if np.isnan(mean_v):
        return "-"
    return f"{mean_v:.{digits}f} ± {std_v:.{digits}f}"


def save_fig(fig: plt.Figure, out_base: Path) -> None:
    ensure_dir(out_base.parent)
    fig.savefig(out_base.with_suffix(".pdf"))
    fig.savefig(out_base.with_suffix(".png"), dpi=300)
    plt.close(fig)


def write_csv(rows: List[Dict[str, Any]], path: Path) -> None:
    if not rows:
        return
    ensure_dir(path.parent)
    keys = list(rows[0].keys())
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def read_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


# ---------------------------------------------------------------------------
# Experiment 1: 2D Synthetic Distributions
# ---------------------------------------------------------------------------
def process_toy2d(out_dir: Path) -> None:
    raw_root = out_dir / "raw_logs" / "toy2d"
    if not raw_root.exists():
        print("[INFO] No toy2d raw logs found; skipping 2D summary.")
        return

    tables_dir = ensure_dir(out_dir / "tables")
    figs_dir = ensure_dir(out_dir / "figures")

    eval_files = sorted(raw_root.glob("*/*_eval.json"))
    if not eval_files:
        print("[INFO] No toy2d eval JSON files found.")
        return

    grouped: Dict[Tuple, List[Dict[str, Any]]] = defaultdict(list)
    train_meta: Dict[Tuple[str, str], List[Dict[str, Any]]] = defaultdict(list)
    datasets_seen = set()

    for ef in eval_files:
        payload = load_json(ef)
        ds = payload["dataset"]
        method = payload["method"]
        datasets_seen.add(ds)
        train_meta[(ds, method)].append(
            {
                "seed": payload["seed"],
                "param_count": payload["param_count"],
                "train_time_sec": payload["train_time_sec"],
                **payload.get("ref_ode_dynamics", {}),
            }
        )
        for rec in payload["evaluations"]:
            key = (
                ds,
                method,
                rec["sampler"],
                int(rec["nfe_used"]),
                rec.get("time_schedule", "uniform"),
            )
            grouped[key].append(rec)

    summary_rows = []
    for (ds, method, sampler, nfe, sched), recs in sorted(grouped.items()):
        w2_m, w2_s = mean_std([r["w2"] for r in recs])
        mmd_m, mmd_s = mean_std([r["mmd_rbf"] for r in recs])
        t_m, t_s = mean_std([r["wall_time_sec"] for r in recs])
        disc_vals = [r["discretization_rmse"] for r in recs if "discretization_rmse" in r]
        disc_m, disc_s = mean_std(disc_vals) if disc_vals else (float("nan"), float("nan"))
        str_vals = [r["straightness_ratio"] for r in recs if "straightness_ratio" in r]
        str_m, str_s = mean_std(str_vals) if str_vals else (float("nan"), float("nan"))
        summary_rows.append(
            {
                "dataset": ds,
                "method": method,
                "sampler": sampler,
                "nfe": nfe,
                "time_schedule": sched,
                "n_seeds": len(recs),
                "w2_mean": round(w2_m, 5),
                "w2_std": round(w2_s, 5),
                "mmd_mean": round(mmd_m, 6),
                "mmd_std": round(mmd_s, 6),
                "disc_rmse_mean": None if np.isnan(disc_m) else round(disc_m, 5),
                "disc_rmse_std": None if np.isnan(disc_s) else round(disc_s, 5),
                "straightness_mean": None if np.isnan(str_m) else round(str_m, 5),
                "wall_time_mean": round(t_m, 4),
                "wall_time_std": round(t_s, 4),
            }
        )

    write_csv(summary_rows, tables_dir / "toy2d_summary.csv")

    # Dynamics & training time summary
    dyn_rows = []
    for (ds, method), metas in sorted(train_meta.items()):
        tt_m, tt_s = mean_std([m["train_time_sec"] for m in metas])
        ke_vals = [m["kinetic_energy"] for m in metas if "kinetic_energy" in m]
        sr_vals = [m["straightness_ratio"] for m in metas if "straightness_ratio" in m]
        se_vals = [m["straightness_error"] for m in metas if "straightness_error" in m]
        ke_m, ke_s = mean_std(ke_vals) if ke_vals else (float("nan"), float("nan"))
        sr_m, sr_s = mean_std(sr_vals) if sr_vals else (float("nan"), float("nan"))
        se_m, se_s = mean_std(se_vals) if se_vals else (float("nan"), float("nan"))
        dyn_rows.append(
            {
                "dataset": ds,
                "method": method,
                "n_seeds": len(metas),
                "params": metas[0]["param_count"],
                "train_time_mean_s": round(tt_m, 2),
                "train_time_std_s": round(tt_s, 2),
                "straightness_ratio_mean": None if np.isnan(sr_m) else round(sr_m, 4),
                "straightness_ratio_std": None if np.isnan(sr_s) else round(sr_s, 4),
                "kinetic_energy_mean": None if np.isnan(ke_m) else round(ke_m, 4),
                "kinetic_energy_std": None if np.isnan(ke_s) else round(ke_s, 4),
                "straightness_error_mean": None if np.isnan(se_m) else round(se_m, 4),
                "straightness_error_std": None if np.isnan(se_s) else round(se_s, 4),
            }
        )
    write_csv(dyn_rows, tables_dir / "toy2d_dynamics_summary.csv")

    # Markdown quick-read summary
    md_lines = ["# Experiment 1: 2D Synthetic Distributions Summary (mean ± std)\n"]
    for ds in sorted(datasets_seen):
        md_lines.append(f"\n## Dataset: `{ds}`\n")
        md_lines.append("| Method | Sampler | NFE | Schedule | W2 ↓ | MMD-RBF ↓ | Disc. RMSE ↓ | Time (s) |")
        md_lines.append("| :--- | :--- | :---: | :--- | :---: | :---: | :---: | :---: |")
        for row in summary_rows:
            if row["dataset"] != ds:
                continue
            disc_str = (
                "-"
                if row["disc_rmse_mean"] is None
                else fmt_ms(row["disc_rmse_mean"], row["disc_rmse_std"], 4)
            )
            md_lines.append(
                f"| {row['method']} | {row['sampler']} | {row['nfe']} | {row['time_schedule']} | "
                f"{fmt_ms(row['w2_mean'], row['w2_std'], 4)} | "
                f"{fmt_ms(row['mmd_mean'], row['mmd_std'], 5)} | "
                f"{disc_str} | {fmt_ms(row['wall_time_mean'], row['wall_time_std'], 3)} |"
            )
    (tables_dir / "toy2d_summary.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    # --- Plot 2D figures per dataset ---
    for ds in sorted(datasets_seen):
        _plot_toy2d_nfe_and_order(ds, summary_rows, figs_dir)
        _plot_toy2d_trajectories_and_scatter(ds, out_dir, figs_dir)
        _plot_toy2d_ablations(ds, summary_rows, dyn_rows, figs_dir)

    print(f"[DONE] Processed toy2d logs for datasets={sorted(datasets_seen)}")


def _plot_toy2d_nfe_and_order(ds: str, rows: List[Dict[str, Any]], figs_dir: Path) -> None:
    ds_rows = [r for r in rows if r["dataset"] == ds and r["time_schedule"] == "uniform"]
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.2))

    # Panel A & B: W2 and MMD vs NFE for main samplers (DDPM->DDIM, CFM->Euler & Heun)
    series_specs = [
        ("ddpm", "ddim", "DDPM (DDIM)", "-o"),
        ("ddpm_vlb", "ddim", "DDPM-VLB (DDIM)", "--s"),
        ("cfm_indep_uniform", "euler", "I-CFM (Euler)", "-^"),
        ("cfm_ot_uniform", "euler", "OT-CFM (Euler)", "-d"),
        ("cfm_ot_logitnorm", "euler", "OT-CFM+LN (Euler)", "-P"),
        ("cfm_ot_logitnorm", "heun", "OT-CFM+LN (Heun)", ":*"),
    ]
    for method, sampler, label, fmt in series_specs:
        sub = sorted(
            [r for r in ds_rows if r["method"] == method and r["sampler"] == sampler],
            key=lambda x: x["nfe"],
        )
        if not sub:
            continue
        nfes = np.array([r["nfe"] for r in sub])
        w2_m = np.array([r["w2_mean"] for r in sub])
        w2_s = np.array([r["w2_std"] for r in sub])
        mmd_m = np.array([r["mmd_mean"] for r in sub])
        mmd_s = np.array([r["mmd_std"] for r in sub])
        c = METHOD_COLORS.get(method, "#333333")

        axes[0].plot(nfes, w2_m, fmt, color=c, label=label)
        axes[0].fill_between(nfes, np.maximum(w2_m - w2_s, 0), w2_m + w2_s, color=c, alpha=0.12)
        axes[1].plot(nfes, mmd_m, fmt, color=c, label=label)
        axes[1].fill_between(nfes, np.maximum(mmd_m - mmd_s, 0), mmd_m + mmd_s, color=c, alpha=0.12)

    for ax, ylabel, title in [
        (axes[0], "Wasserstein-2 Distance ↓", f"{ds}: W2 vs. NFE"),
        (axes[1], "Multi-Scale RBF MMD ↓", f"{ds}: MMD vs. NFE"),
    ]:
        ax.set_xscale("log")
        ax.set_xlabel("NFE (Function Evaluations)")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.legend(frameon=True)

    # Panel C: Log-log paired ODE discretization error (verifies solver convergence order!)
    disc_specs = [
        ("cfm_indep_uniform", "euler", "I-CFM Euler (1st)", "-^", "#1f77b4"),
        ("cfm_ot_logitnorm", "euler", "OT-CFM+LN Euler (1st)", "-o", "#9467bd"),
        ("cfm_ot_logitnorm", "heun", "OT-CFM+LN Heun (2nd)", "--s", "#2ca02c"),
        ("cfm_ot_logitnorm", "rk4", "OT-CFM+LN RK4 (4th)", ":d", "#d62728"),
    ]
    for method, sampler, label, fmt, color in disc_specs:
        sub = sorted(
            [
                r
                for r in ds_rows
                if r["method"] == method
                and r["sampler"] == sampler
                and r["disc_rmse_mean"] is not None
                and r["disc_rmse_mean"] > 1e-6
            ],
            key=lambda x: x["nfe"],
        )
        if not sub:
            continue
        nfes = np.array([r["nfe"] for r in sub])
        dm = np.array([r["disc_rmse_mean"] for r in sub])
        axes[2].loglog(nfes, dm, fmt, color=color, label=label)

    axes[2].set_xlabel("NFE (log scale)")
    axes[2].set_ylabel("Paired ODE Discretization RMSE ↓")
    axes[2].set_title(f"{ds}: ODE Discretization Error Order")
    axes[2].legend(frameon=True)

    fig.tight_layout()
    save_fig(fig, figs_dir / f"fig_2d_{ds}_nfe_and_order")


def _plot_toy2d_trajectories_and_scatter(ds: str, out_dir: Path, figs_dir: Path) -> None:
    art_dir = out_dir / "artifacts" / "toy2d" / ds
    if not art_dir.exists():
        return
    vis_files = sorted(art_dir.glob("*_vis.npz"))
    if not vis_files:
        return
    vis_by_method = {}
    for vf in vis_files:
        method = vf.name.split("_seed")[0]
        vis_by_method[method] = np.load(vf)

    # 1. Trajectory comparison plot (DDIM vs I-CFM vs OT-CFM vs OT-CFM+LN)
    traj_candidates = [
        ("ddpm", "DDPM (DDIM)", ["traj_ddim_nfe50_uniform", "traj_ddim_nfe10_uniform"]),
        ("cfm_indep_uniform", "I-CFM (Independent)", ["traj_euler_nfe50_uniform", "traj_euler_nfe10_uniform"]),
        ("cfm_ot_uniform", "OT-CFM (Linear LP)", ["traj_euler_nfe50_uniform", "traj_euler_nfe10_uniform"]),
        ("cfm_ot_logitnorm", "OT-CFM + LogitNorm", ["traj_euler_nfe50_uniform", "traj_euler_nfe10_uniform"]),
    ]
    available_traj = []
    for method, title, keys in traj_candidates:
        if method not in vis_by_method:
            continue
        data = vis_by_method[method]
        found_key = next((k for k in keys if k in data), None)
        if found_key is not None:
            real_pts = data["real_test"] if "real_test" in data else None
            available_traj.append((method, title, data[found_key], real_pts))

    if available_traj:
        fig, axes = plt.subplots(1, len(available_traj), figsize=(3.9 * len(available_traj), 3.8))
        if len(available_traj) == 1:
            axes = [axes]
        for ax, (method, title, traj, real_pts) in zip(axes, available_traj):
            if real_pts is not None:
                ax.scatter(real_pts[:1000, 0], real_pts[:1000, 1], s=3, c="#cccccc", alpha=0.35, label="Target")
            n_show = min(28, traj.shape[1])
            for j in range(n_show):
                ax.plot(traj[:, j, 0], traj[:, j, 1], color=METHOD_COLORS.get(method, "#1f77b4"), alpha=0.55, lw=1.0)
            ax.scatter(traj[0, :n_show, 0], traj[0, :n_show, 1], s=14, c="#111111", marker="x", label="Start (Noise)")
            ax.scatter(traj[-1, :n_show, 0], traj[-1, :n_show, 1], s=14, c=METHOD_COLORS.get(method, "#d62728"), label="End (Data)")

            # Compute straightness right from plotted trajectories
            segs = np.linalg.norm(traj[1:] - traj[:-1], axis=-1).sum(axis=0)
            disp = np.linalg.norm(traj[-1] - traj[0], axis=-1)
            sr = float(np.mean(disp / np.maximum(segs, 1e-12)))
            ax.set_title(f"{title}\nStraightness = {sr:.3f}")
            ax.set_xlim(-3.0, 3.0)
            ax.set_ylim(-3.0, 3.0)
            ax.set_aspect("equal")
        axes[0].legend(loc="upper right", fontsize=7.5)
        fig.tight_layout()
        save_fig(fig, figs_dir / f"fig_2d_{ds}_trajectories")

    # 2. Scatter grid across NFEs (including NFE=2 failure showcase)
    methods_order = [m for m in ("ddpm", "cfm_indep_uniform", "cfm_ot_uniform", "cfm_ot_logitnorm") if m in vis_by_method]
    nfe_cols = [2, 5, 20, 100]
    if methods_order:
        fig, axes = plt.subplots(len(methods_order), len(nfe_cols) + 1, figsize=(3.0 * (len(nfe_cols) + 1), 2.8 * len(methods_order)))
        if len(methods_order) == 1:
            axes = np.expand_dims(axes, axis=0)
        for r_idx, method in enumerate(methods_order):
            data = vis_by_method[method]
            real_pts = data["real_test"]
            ax0 = axes[r_idx, 0]
            ax0.scatter(real_pts[:, 0], real_pts[:, 1], s=2.5, alpha=0.45, c="#444444")
            ax0.set_xlim(-2.8, 2.8)
            ax0.set_ylim(-2.8, 2.8)
            ax0.set_aspect("equal")
            ax0.set_ylabel(METHOD_LABELS.get(method, method), fontsize=9)
            if r_idx == 0:
                ax0.set_title("Ground Truth")

            sampler_prefix = "ddim" if method.startswith("ddpm") else "euler"
            for c_idx, nfe in enumerate(nfe_cols):
                ax = axes[r_idx, c_idx + 1]
                key = f"samples_{sampler_prefix}_nfe{nfe}_uniform"
                if key in data:
                    pts = data[key]
                    ax.scatter(pts[:, 0], pts[:, 1], s=2.5, alpha=0.45, c=METHOD_COLORS.get(method, "#1f77b4"))
                else:
                    ax.text(0, 0, "N/A", ha="center", va="center")
                ax.set_xlim(-2.8, 2.8)
                ax.set_ylim(-2.8, 2.8)
                ax.set_aspect("equal")
                if r_idx == 0:
                    ax.set_title(f"NFE = {nfe}" + (" (Failure)" if nfe == 2 else ""))
        fig.tight_layout()
        save_fig(fig, figs_dir / f"fig_2d_{ds}_scatter_grid")


def _plot_toy2d_ablations(
    ds: str,
    summary_rows: List[Dict[str, Any]],
    dyn_rows: List[Dict[str, Any]],
    figs_dir: Path,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0))

    # Left: Time grid schedule ablation on OT-CFM+LogitNorm (Euler NFE=5, 10, 20)
    scheds = ["uniform", "cosine", "power"]
    nfes_ab = [5, 10]
    x = np.arange(len(nfes_ab))
    width = 0.25
    plotted_any = False
    for i, sc in enumerate(scheds):
        vals = []
        errs = []
        for nfe in nfes_ab:
            match = [
                r
                for r in summary_rows
                if r["dataset"] == ds
                and r["method"] == "cfm_ot_logitnorm"
                and r["sampler"] == "euler"
                and r["nfe"] == nfe
                and r["time_schedule"] == sc
            ]
            if match:
                vals.append(match[0]["w2_mean"])
                errs.append(match[0]["w2_std"])
            else:
                vals.append(0.0)
                errs.append(0.0)
        if any(v > 0 for v in vals):
            plotted_any = True
            axes[0].bar(x + (i - 1) * width, vals, width, yerr=errs, capsize=3, label=f"grid={sc}")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([f"NFE={n}" for n in nfes_ab])
    axes[0].set_ylabel("Wasserstein-2 Distance ↓")
    axes[0].set_title(f"{ds}: Time Grid Schedule Ablation (OT-CFM+LN)")
    if plotted_any:
        axes[0].legend()

    # Right: Kinetic energy & straightness error comparison across CFM variants
    cfm_dyn = [r for r in dyn_rows if r["dataset"] == ds and r["kinetic_energy_mean"] is not None]
    if cfm_dyn:
        labels = [METHOD_LABELS.get(r["method"], r["method"]) for r in cfm_dyn]
        ke = [r["kinetic_energy_mean"] for r in cfm_dyn]
        ke_s = [r["kinetic_energy_std"] for r in cfm_dyn]
        se = [r["straightness_error_mean"] for r in cfm_dyn]
        se_s = [r["straightness_error_std"] for r in cfm_dyn]
        xi = np.arange(len(labels))
        w = 0.35
        axes[1].bar(xi - w / 2, ke, w, yerr=ke_s, capsize=3, label="Kinetic Energy ↓", color="#1f77b4")
        axes[1].bar(xi + w / 2, se, w, yerr=se_s, capsize=3, label="Straightness Error ↓", color="#2ca02c")
        axes[1].set_xticks(xi)
        axes[1].set_xticklabels(labels, rotation=15, ha="right")
        axes[1].set_title(f"{ds}: Dynamic OT Path Geometry (RK4-100)")
        axes[1].legend()

    fig.tight_layout()
    save_fig(fig, figs_dir / f"fig_2d_{ds}_ablations")


# ---------------------------------------------------------------------------
# Experiment 2: Fashion-MNIST
# ---------------------------------------------------------------------------
def process_fmnist(out_dir: Path) -> None:
    raw_root = out_dir / "raw_logs" / "fmnist"
    if not raw_root.exists():
        print("[INFO] No fmnist raw logs found; skipping Fashion-MNIST summary.")
        return

    eval_files = sorted(raw_root.glob("*_eval.json"))
    if not eval_files:
        print("[INFO] No fmnist eval JSON files found.")
        return

    tables_dir = ensure_dir(out_dir / "tables")
    figs_dir = ensure_dir(out_dir / "figures")

    grouped: Dict[Tuple, List[Dict[str, Any]]] = defaultdict(list)
    train_meta: Dict[str, List[Dict[str, Any]]] = defaultdict(list)

    for ef in eval_files:
        payload = load_json(ef)
        method = payload["method"]
        train_meta[method].append(
            {
                "seed": payload["seed"],
                "param_count": payload["param_count"],
                "train_time_sec": payload["train_time_sec"],
                "total_updates": payload["total_updates"],
                **payload.get("ref_ode_dynamics", {}),
            }
        )
        for rec in payload["evaluations"]:
            key = (
                method,
                rec["sampler"],
                int(rec["nfe_used"]),
                rec.get("time_schedule", "uniform"),
            )
            grouped[key].append(rec)

    summary_rows = []
    for (method, sampler, nfe, sched), recs in sorted(grouped.items()):
        fid_m, fid_s = mean_std([r["fid"] for r in recs])
        kid_m, kid_s = mean_std([r["kid_x1000"] for r in recs])
        ent_m, ent_s = mean_std([r["class_entropy_norm"] for r in recs])
        t_m, t_s = mean_std([r["wall_time_sec"] for r in recs])
        ms_m, ms_s = mean_std([r["ms_per_sample"] for r in recs])
        disc_vals = [r["discretization_rmse"] for r in recs if "discretization_rmse" in r]
        disc_m, disc_s = mean_std(disc_vals) if disc_vals else (float("nan"), float("nan"))
        summary_rows.append(
            {
                "method": method,
                "sampler": sampler,
                "nfe": nfe,
                "time_schedule": sched,
                "n_seeds": len(recs),
                "fid_mean": round(fid_m, 3),
                "fid_std": round(fid_s, 3),
                "kid_x1000_mean": round(kid_m, 3),
                "kid_x1000_std": round(kid_s, 3),
                "class_entropy_mean": round(ent_m, 4),
                "class_entropy_std": round(ent_s, 4),
                "disc_rmse_mean": None if np.isnan(disc_m) else round(disc_m, 4),
                "wall_time_s_mean": round(t_m, 3),
                "wall_time_s_std": round(t_s, 3),
                "ms_per_sample_mean": round(ms_m, 4),
            }
        )

    write_csv(summary_rows, tables_dir / "fmnist_summary.csv")

    # Training summary CSV
    t_rows = []
    for method, metas in sorted(train_meta.items()):
        tt_m, tt_s = mean_std([m["train_time_sec"] for m in metas])
        sr_vals = [m["straightness_ratio"] for m in metas if "straightness_ratio" in m]
        ke_vals = [m["kinetic_energy"] for m in metas if "kinetic_energy" in m]
        sr_m, sr_s = mean_std(sr_vals) if sr_vals else (float("nan"), float("nan"))
        ke_m, ke_s = mean_std(ke_vals) if ke_vals else (float("nan"), float("nan"))
        t_rows.append(
            {
                "method": method,
                "n_seeds": len(metas),
                "params": metas[0]["param_count"],
                "total_updates": metas[0]["total_updates"],
                "train_time_mean_s": round(tt_m, 2),
                "train_time_std_s": round(tt_s, 2),
                "straightness_ratio_mean": None if np.isnan(sr_m) else round(sr_m, 4),
                "straightness_ratio_std": None if np.isnan(sr_s) else round(sr_s, 4),
                "kinetic_energy_mean": None if np.isnan(ke_m) else round(ke_m, 2),
                "kinetic_energy_std": None if np.isnan(ke_s) else round(ke_s, 2),
            }
        )
    write_csv(t_rows, tables_dir / "fmnist_train_summary.csv")

    # Markdown table
    md_lines = [
        "# Experiment 2: Fashion-MNIST Summary (mean ± std across seeds)\n",
        "| Method | Sampler | NFE | Schedule | FID ↓ | KID×10³ ↓ | Entropy ↑ | Time/10k (s) |",
        "| :--- | :--- | :---: | :--- | :---: | :---: | :---: | :---: |",
    ]
    for r in summary_rows:
        md_lines.append(
            f"| {r['method']} | {r['sampler']} | {r['nfe']} | {r['time_schedule']} | "
            f"{fmt_ms(r['fid_mean'], r['fid_std'], 2)} | "
            f"{fmt_ms(r['kid_x1000_mean'], r['kid_x1000_std'], 2)} | "
            f"{fmt_ms(r['class_entropy_mean'], r['class_entropy_std'], 3)} | "
            f"{fmt_ms(r['wall_time_s_mean'], r['wall_time_s_std'], 2)} |"
        )
    (tables_dir / "fmnist_summary.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    # LaTeX-ready main comparison table
    tex_lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\caption{Fashion-MNIST 上 DDPM、I-CFM 与 OT-CFM 在不同 NFE 预算下的生成质量与采样耗时对比（3 种子均值 $\pm$ 标准差）}",
        r"\label{tab:fmnist_main}",
        r"\begin{tabular}{llccccc}",
        r"\hline",
        r"方法 & 采样器 & NFE & FID $\downarrow$ & KID$\times 10^3$ $\downarrow$ & 类别熵 $\uparrow$ & 10k 采样耗时 (s) \\",
        r"\hline",
    ]
    for r in summary_rows:
        if r["time_schedule"] != "uniform":
            continue
        if r["nfe"] not in (5, 10, 20, 50, 100, 1000):
            continue
        if r["sampler"] not in ("ddpm", "ddim", "euler", "heun"):
            continue
        m_lbl = METHOD_LABELS.get(r["method"], r["method"]).replace("_", r"\_")
        tex_lines.append(
            f"{m_lbl} & {r['sampler'].upper()} & {r['nfe']} & "
            f"${r['fid_mean']:.2f} \\pm {r['fid_std']:.2f}$ & "
            f"${r['kid_x1000_mean']:.2f} \\pm {r['kid_x1000_std']:.2f}$ & "
            f"${r['class_entropy_mean']:.3f} \\pm {r['class_entropy_std']:.3f}$ & "
            f"${r['wall_time_s_mean']:.2f} \\pm {r['wall_time_s_std']:.2f}$ \\\\"
        )
    tex_lines += [r"\hline", r"\end{tabular}", r"\end{table}"]
    (tables_dir / "fmnist_main_table.tex").write_text("\n".join(tex_lines) + "\n", encoding="utf-8")

    _plot_fmnist_pareto(summary_rows, figs_dir)
    _plot_fmnist_training(raw_root, figs_dir)
    _plot_fmnist_grids(out_dir, figs_dir)
    print("[DONE] Processed Fashion-MNIST logs and generated figures/tables.")


def _plot_fmnist_pareto(rows: List[Dict[str, Any]], figs_dir: Path) -> None:
    u_rows = [r for r in rows if r["time_schedule"] == "uniform"]
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.2))

    specs = [
        ("ddpm", "ddim", "DDPM (DDIM)", "-o"),
        ("cfm_indep_uniform", "euler", "I-CFM (Euler)", "-^"),
        ("cfm_ot_uniform", "euler", "OT-CFM (Euler)", "-d"),
        ("cfm_ot_logitnorm", "euler", "OT-CFM+LN (Euler)", "-P"),
        ("cfm_ot_logitnorm", "heun", "OT-CFM+LN (Heun)", "--*"),
        ("cfm_ot_logitnorm", "rk4", "OT-CFM+LN (RK4)", ":s"),
    ]
    for method, sampler, label, fmt in specs:
        sub = sorted(
            [r for r in u_rows if r["method"] == method and r["sampler"] == sampler],
            key=lambda x: x["nfe"],
        )
        if not sub:
            continue
        nfes = np.array([r["nfe"] for r in sub])
        fid_m = np.array([r["fid_mean"] for r in sub])
        fid_s = np.array([r["fid_std"] for r in sub])
        kid_m = np.array([r["kid_x1000_mean"] for r in sub])
        kid_s = np.array([r["kid_x1000_std"] for r in sub])
        tm = np.array([r["wall_time_s_mean"] for r in sub])
        c = METHOD_COLORS.get(method, "#333333")

        axes[0].plot(nfes, fid_m, fmt, color=c, label=label)
        axes[0].fill_between(nfes, np.maximum(fid_m - fid_s, 0), fid_m + fid_s, color=c, alpha=0.12)
        axes[1].plot(nfes, kid_m, fmt, color=c, label=label)
        axes[1].fill_between(nfes, np.maximum(kid_m - kid_s, 0), kid_m + kid_s, color=c, alpha=0.12)
        axes[2].plot(tm, fid_m, fmt, color=c, label=label)

    # Mark DDPM-1000 reference horizontal line if present
    ddpm_1k = [r for r in u_rows if r["method"] == "ddpm" and r["sampler"] == "ddpm" and r["nfe"] == 1000]
    if ddpm_1k:
        ref_fid = ddpm_1k[0]["fid_mean"]
        axes[0].axhline(ref_fid, color="#d62728", linestyle=":", alpha=0.7, label=f"DDPM-1000 ({ref_fid:.1f})")
        axes[2].scatter([ddpm_1k[0]["wall_time_s_mean"]], [ref_fid], color="#d62728", marker="X", s=80, label="DDPM-1000")

    axes[0].set_xscale("log")
    axes[0].set_xlabel("NFE (Function Evaluations)")
    axes[0].set_ylabel("Domain FID ↓")
    axes[0].set_title("Fashion-MNIST: FID vs. NFE")
    axes[0].legend(fontsize=7.5)

    axes[1].set_xscale("log")
    axes[1].set_xlabel("NFE (Function Evaluations)")
    axes[1].set_ylabel("Domain KID × 10³ ↓")
    axes[1].set_title("Fashion-MNIST: KID vs. NFE")
    axes[1].legend(fontsize=7.5)

    axes[2].set_xscale("log")
    axes[2].set_xlabel("Sampling Wall-Clock Time for 10k Images (s)")
    axes[2].set_ylabel("Domain FID ↓")
    axes[2].set_title("Quality vs. Compute Pareto Frontier")
    axes[2].legend(fontsize=7.5)

    fig.tight_layout()
    save_fig(fig, figs_dir / "fig_fmnist_nfe_pareto")


def _plot_fmnist_training(raw_root: Path, figs_dir: Path) -> None:
    train_files = sorted(raw_root.glob("*_train.jsonl"))
    if not train_files:
        return
    by_method: Dict[str, List[List[Dict[str, Any]]]] = defaultdict(list)
    for tf in train_files:
        method = tf.name.split("_seed")[0]
        by_method[method].append(read_jsonl(tf))

    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.0))
    for method, runs in sorted(by_method.items()):
        min_len = min(len(r) for r in runs)
        epochs = np.array([runs[0][i]["epoch"] for i in range(min_len)])
        losses = np.array([[r[i]["train_loss"] for i in range(min_len)] for r in runs])
        lm = losses.mean(axis=0)
        ls = losses.std(axis=0, ddof=1) if losses.shape[0] > 1 else np.zeros_like(lm)
        c = METHOD_COLORS.get(method, "#333333")
        axes[0].plot(epochs, lm, color=c, label=METHOD_LABELS.get(method, method))
        axes[0].fill_between(epochs, lm - ls, lm + ls, color=c, alpha=0.14)

        if runs[0] and "ot_cost_ratio" in runs[0][0]:
            ratios = np.array([[r.get("ot_cost_ratio", np.nan) for r in run[:min_len]] for run in runs])
            rm = np.nanmean(ratios, axis=0)
            axes[1].plot(epochs, rm, color=c, label=METHOD_LABELS.get(method, method))

    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Training MSE Loss")
    axes[0].set_title("Fashion-MNIST Training Loss (3-Seed Mean ± Std)")
    axes[0].legend()

    axes[1].axhline(1.0, color="#666666", linestyle="--", label="Independent Coupling (1.0)")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("OT Cost / Independent Cost ↓")
    axes[1].set_title("Mini-batch Linear LP Transport Cost Reduction")
    axes[1].legend()

    fig.tight_layout()
    save_fig(fig, figs_dir / "fig_fmnist_training_and_ot")


def _plot_fmnist_grids(out_dir: Path, figs_dir: Path) -> None:
    art_dir = out_dir / "artifacts" / "fmnist"
    if not art_dir.exists():
        return
    grid_files = sorted(art_dir.glob("*_grids.npz"))
    if not grid_files:
        return

    grids_by_method = {}
    for gf in grid_files:
        method = gf.name.split("_seed")[0]
        grids_by_method[method] = np.load(gf)

    # Strip comparison: rows = (method, sampler, nfe), cols = 10 paired images from identical noise
    rows_to_show = []
    real_path = art_dir / "real_test_grid.npz"
    if real_path.exists():
        rows_to_show.append(("Real Test", np.load(real_path)["real"][:10]))

    desired = [
        ("ddpm", "ddpm_nfe1000", "DDPM (1000)"),
        ("ddpm", "ddim_nfe5", "DDIM (NFE=5)"),
        ("ddpm", "ddim_nfe20", "DDIM (NFE=20)"),
        ("cfm_indep_uniform", "euler_nfe5", "I-CFM Euler (5)"),
        ("cfm_indep_uniform", "euler_nfe20", "I-CFM Euler (20)"),
        ("cfm_ot_logitnorm", "euler_nfe2", "OT-CFM+LN (NFE=2 Fail)"),
        ("cfm_ot_logitnorm", "euler_nfe5", "OT-CFM+LN Euler (5)"),
        ("cfm_ot_logitnorm", "heun_nfe10", "OT-CFM+LN Heun (10)"),
        ("cfm_ot_logitnorm", "euler_nfe20", "OT-CFM+LN Euler (20)"),
        ("cfm_ot_logitnorm", "euler_nfe100", "OT-CFM+LN Euler (100)"),
    ]
    for method, key, label in desired:
        if method in grids_by_method and key in grids_by_method[method]:
            rows_to_show.append((label, grids_by_method[method][key][:10]))

    if not rows_to_show:
        return

    n_rows = len(rows_to_show)
    n_cols = 10
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(n_cols * 1.05, n_rows * 1.05))
    if n_rows == 1:
        axes = np.expand_dims(axes, axis=0)

    for r_idx, (label, imgs) in enumerate(rows_to_show):
        for c_idx in range(n_cols):
            ax = axes[r_idx, c_idx]
            ax.imshow(imgs[c_idx], cmap="gray", vmin=0, vmax=255)
            ax.set_xticks([])
            ax.set_yticks([])
            if c_idx == 0:
                ax.set_ylabel(label, rotation=0, ha="right", va="center", fontsize=8.5, labelpad=6)

    fig.subplots_adjust(wspace=0.05, hspace=0.08)
    save_fig(fig, figs_dir / "fig_fmnist_visual_comparison")


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize raw logs and generate paper figures.")
    parser.add_argument("--out-dir", type=str, default=str(PROJECT_ROOT / "results"))
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    process_toy2d(out_dir)
    process_fmnist(out_dir)


if __name__ == "__main__":
    main()
