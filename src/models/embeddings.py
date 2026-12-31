"""Sinusoidal time embedding shared identically across DDPM and Flow Matching models."""

from __future__ import annotations

import math

import torch
import torch.nn as nn


class SinusoidalTimeEmbedding(nn.Module):
    """Map continuous scalar time t in [0, 1] to a sinusoidal vector + MLP projection.

    Scaling t by 1000.0 ensures high-frequency sensitivity for small dt, making the
    representation identical in spectral resolution to discrete DDPM step embeddings.
    """

    def __init__(
        self,
        embed_dim: int,
        hidden_dim: int | None = None,
        time_scale: float = 1000.0,
        max_period: float = 10000.0,
    ) -> None:
        super().__init__()
        self.embed_dim = embed_dim
        self.time_scale = time_scale
        self.max_period = max_period
        out_dim = hidden_dim or embed_dim
        self.proj = nn.Sequential(
            nn.Linear(embed_dim, out_dim),
            nn.SiLU(),
            nn.Linear(out_dim, out_dim),
        )

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        """Encode 1D time tensor t of shape (B,) in [0, 1] -> (B, out_dim)."""
        if t.ndim != 1:
            t = t.reshape(-1)
        half = self.embed_dim // 2
        freqs = torch.exp(
            -math.log(self.max_period)
            * torch.arange(half, device=t.device, dtype=torch.float32)
            / max(half - 1, 1)
        )
        args = (t.float() * self.time_scale).unsqueeze(-1) * freqs.unsqueeze(0)
        emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
        if self.embed_dim % 2 == 1:
            emb = torch.cat([emb, torch.zeros_like(emb[:, :1])], dim=-1)
        return self.proj(emb)
