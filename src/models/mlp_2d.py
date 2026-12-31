"""Unified 2D time-conditioned residual MLP shared by DDPM and Flow Matching."""

from __future__ import annotations

import torch
import torch.nn as nn

from .embeddings import SinusoidalTimeEmbedding


class ResidualTimeBlock(nn.Module):
    """Residual block with AdaGN/FiLM-style additive time conditioning."""

    def __init__(self, hidden_dim: int, time_dim: int) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.fc1 = nn.Linear(hidden_dim, hidden_dim)
        self.time_proj = nn.Linear(time_dim, hidden_dim * 2)
        self.norm2 = nn.LayerNorm(hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.act = nn.SiLU()

    def forward(self, h: torch.Tensor, t_emb: torch.Tensor) -> torch.Tensor:
        out = self.fc1(self.act(self.norm1(h)))
        scale, shift = self.time_proj(self.act(t_emb)).chunk(2, dim=-1)
        out = out * (1.0 + scale) + shift
        out = self.fc2(self.act(self.norm2(out)))
        return h + out


class TimeResidualMLP2D(nn.Module):
    """Smooth time-conditioned MLP mapping (x in R^2, t in [0,1]) -> R^2.

    Identical architecture and parameter count are used for DDPM (noise prediction)
    and Flow Matching (velocity field prediction) to ensure strictly fair comparison.
    """

    def __init__(
        self,
        data_dim: int = 2,
        hidden_dim: int = 256,
        time_dim: int = 128,
        num_blocks: int = 4,
    ) -> None:
        super().__init__()
        self.time_embed = SinusoidalTimeEmbedding(embed_dim=time_dim, hidden_dim=time_dim)
        self.in_proj = nn.Linear(data_dim, hidden_dim)
        self.blocks = nn.ModuleList(
            [ResidualTimeBlock(hidden_dim, time_dim) for _ in range(num_blocks)]
        )
        self.out_norm = nn.LayerNorm(hidden_dim)
        self.out_act = nn.SiLU()
        self.out_proj = nn.Linear(hidden_dim, data_dim)

    def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        t_emb = self.time_embed(t)
        h = self.in_proj(x)
        for block in self.blocks:
            h = block(h, t_emb)
        return self.out_proj(self.out_act(self.out_norm(h)))

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
