"""Domain-specific feature extractor and FID / KID / class-balance evaluation for Fashion-MNIST."""

from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
from scipy import linalg
import torch
import torch.nn as nn
import torch.nn.functional as F


class FashionMNISTFeatureNet(nn.Module):
    """Compact CNN classifier trained once on Fashion-MNIST to provide frozen 256-D features.

    Using a domain-specific 28x28 grayscale feature extractor avoids the upsampling distortion
    of ImageNet Inception-v3 on 28x28 grayscale clothing images and yields reliable FID/KID.
    """

    def __init__(self, feature_dim: int = 256, num_classes: int = 10) -> None:
        super().__init__()
        self.feature_dim = feature_dim
        self.backbone = nn.Sequential(
            # 28x28 -> 28x28
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.SiLU(),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.SiLU(),
            nn.MaxPool2d(2),  # 14x14
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.SiLU(),
            nn.Conv2d(128, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.SiLU(),
            nn.MaxPool2d(2),  # 7x7
            nn.Conv2d(128, feature_dim, kernel_size=3, padding=1),
            nn.BatchNorm2d(feature_dim),
            nn.SiLU(),
            nn.AdaptiveAvgPool2d(1),
        )
        self.classifier = nn.Linear(feature_dim, num_classes)

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        h = self.backbone(x)
        return h.flatten(1)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        feats = self.extract_features(x)
        logits = self.classifier(feats)
        return logits, feats


@torch.no_grad()
def extract_features_and_probs(
    feature_net: FashionMNISTFeatureNet,
    images: torch.Tensor,
    device: torch.device,
    batch_size: int = 512,
) -> Tuple[np.ndarray, np.ndarray]:
    """Extract (features [N, D], softmax_probs [N, 10]) in batches."""
    feature_net.eval()
    all_feats = []
    all_probs = []
    n = images.shape[0]
    for start in range(0, n, batch_size):
        batch = images[start : start + batch_size].to(device, dtype=torch.float32)
        logits, feats = feature_net(batch)
        probs = F.softmax(logits, dim=-1)
        all_feats.append(feats.cpu().numpy())
        all_probs.append(probs.cpu().numpy())
    return np.concatenate(all_feats, axis=0), np.concatenate(all_probs, axis=0)


def compute_fid(real_feats: np.ndarray, gen_feats: np.ndarray, eps: float = 1e-6) -> float:
    """Compute Frechet Inception Distance (FID) in float64."""
    mu1 = np.mean(real_feats, axis=0, dtype=np.float64)
    mu2 = np.mean(gen_feats, axis=0, dtype=np.float64)
    sigma1 = np.cov(real_feats, rowvar=False, dtype=np.float64)
    sigma2 = np.cov(gen_feats, rowvar=False, dtype=np.float64)

    diff = mu1 - mu2
    covmean, _ = linalg.sqrtm(sigma1 @ sigma2, disp=False)
    if not np.isfinite(covmean).all():
        offset = np.eye(sigma1.shape[0], dtype=np.float64) * eps
        covmean = linalg.sqrtm((sigma1 + offset) @ (sigma2 + offset))

    if np.iscomplexobj(covmean):
        covmean = covmean.real

    fid = float(diff @ diff + np.trace(sigma1) + np.trace(sigma2) - 2.0 * np.trace(covmean))
    return max(fid, 0.0)


def compute_kid(
    real_feats: np.ndarray,
    gen_feats: np.ndarray,
    num_subsets: int = 20,
    subset_size: int = 1000,
    seed: int = 0,
) -> Tuple[float, float]:
    """Compute unbiased Kernel Inception Distance (KID, polynomial degree-3 MMD^2)."""
    rng = np.random.default_rng(seed)
    n_real, dim = real_feats.shape
    n_gen = gen_feats.shape[0]
    m = min(subset_size, n_real, n_gen)

    vals = []
    for _ in range(num_subsets):
        x = real_feats[rng.choice(n_real, size=m, replace=False)].astype(np.float64)
        y = gen_feats[rng.choice(n_gen, size=m, replace=False)].astype(np.float64)

        k_xx = ((x @ x.T) / dim + 1.0) ** 3
        k_yy = ((y @ y.T) / dim + 1.0) ** 3
        k_xy = ((x @ y.T) / dim + 1.0) ** 3

        sum_xx = (k_xx.sum() - np.trace(k_xx)) / (m * (m - 1))
        sum_yy = (k_yy.sum() - np.trace(k_yy)) / (m * (m - 1))
        sum_xy = k_xy.mean()
        vals.append(float(sum_xx + sum_yy - 2.0 * sum_xy))
    return float(np.mean(vals)), float(np.std(vals))


def evaluate_image_samples(
    feature_net: FashionMNISTFeatureNet,
    real_feats: np.ndarray,
    gen_images: torch.Tensor,
    device: torch.device,
) -> Dict[str, float]:
    """Evaluate generated Fashion-MNIST images using domain FID, KID, and class balance."""
    gen_feats, gen_probs = extract_features_and_probs(feature_net, gen_images, device=device)
    fid = compute_fid(real_feats, gen_feats)
    kid_mean, kid_std = compute_kid(real_feats, gen_feats)

    # Mode-collapse diagnostic: normalized Shannon entropy of predicted class marginal
    pred_classes = np.argmax(gen_probs, axis=1)
    hist = np.bincount(pred_classes, minlength=10).astype(np.float64)
    p_cls = hist / max(hist.sum(), 1.0)
    nz = p_cls[p_cls > 0]
    norm_entropy = float(-(nz * np.log(nz)).sum() / np.log(10.0))

    # Average classifier confidence on generated images (higher => sharper recognizable garments)
    mean_conf = float(np.max(gen_probs, axis=1).mean())

    return {
        "fid": fid,
        "kid_x1000": kid_mean * 1000.0,
        "kid_std_x1000": kid_std * 1000.0,
        "class_entropy_norm": norm_entropy,
        "mean_pred_conf": mean_conf,
    }
