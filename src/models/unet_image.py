"""Lightweight 28x28 U-Net shared identically by DDPM and Flow Matching on Fashion-MNIST."""

from __future__ import annotations

from typing import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from .embeddings import SinusoidalTimeEmbedding


class ResBlock2D(nn.Module):
    """GroupNorm-SiLU-Conv residual block with scale-shift time modulation."""

    def __init__(self, in_ch: int, out_ch: int, time_dim: int, groups: int = 8) -> None:
        super().__init__()
        self.norm1 = nn.GroupNorm(groups, in_ch)
        self.conv1 = nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1)
        self.time_proj = nn.Linear(time_dim, out_ch * 2)
        self.norm2 = nn.GroupNorm(groups, out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1)
        self.skip = nn.Conv2d(in_ch, out_ch, kernel_size=1) if in_ch != out_ch else nn.Identity()

    def forward(self, x: torch.Tensor, t_emb: torch.Tensor) -> torch.Tensor:
        h = self.conv1(F.silu(self.norm1(x)))
        scale, shift = self.time_proj(F.silu(t_emb)).chunk(2, dim=-1)
        h = self.norm2(h) * (1.0 + scale[:, :, None, None]) + shift[:, :, None, None]
        h = self.conv2(F.silu(h))
        return h + self.skip(x)


class SelfAttention2D(nn.Module):
    """Multi-head self-attention at low spatial resolution (7x7 = 49 tokens)."""

    def __init__(self, channels: int, num_heads: int = 4, groups: int = 8) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.norm = nn.GroupNorm(groups, channels)
        self.qkv = nn.Conv2d(channels, channels * 3, kernel_size=1)
        self.proj = nn.Conv2d(channels, channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        head_dim = c // self.num_heads
        qkv = self.qkv(self.norm(x)).reshape(b, 3, self.num_heads, head_dim, h * w)
        q, k, v = qkv[:, 0], qkv[:, 1], qkv[:, 2]  # (B, heads, head_dim, N)
        q = q.transpose(-2, -1)  # (B, heads, N, head_dim)
        k = k.transpose(-2, -1)
        v = v.transpose(-2, -1)
        attn = F.scaled_dot_product_attention(q, k, v)  # Flash/efficient SDPA on CUDA
        out = attn.transpose(-2, -1).reshape(b, c, h, w)
        return x + self.proj(out)


class Downsample2D(nn.Module):
    def __init__(self, ch: int) -> None:
        super().__init__()
        self.conv = nn.Conv2d(ch, ch, kernel_size=3, stride=2, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


class Upsample2D(nn.Module):
    def __init__(self, ch: int) -> None:
        super().__init__()
        self.conv = nn.Conv2d(ch, ch, kernel_size=3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.interpolate(x, scale_factor=2.0, mode="nearest")
        return self.conv(x)


class UNet28(nn.Module):
    """Clean 3-level U-Net tailored for 28x28 grayscale images (28 -> 14 -> 7 -> 14 -> 28).

    Both DDPM and Flow Matching instantiate this exact class with identical hyper-parameters.
    """

    def __init__(
        self,
        in_ch: int = 1,
        base_ch: int = 64,
        ch_mult: Sequence[int] = (1, 2, 2),
        time_dim: int = 256,
    ) -> None:
        super().__init__()
        assert len(ch_mult) == 3, "UNet28 expects 3 resolution levels (28, 14, 7)."
        c0, c1, c2 = [base_ch * m for m in ch_mult]

        self.time_embed = SinusoidalTimeEmbedding(embed_dim=base_ch, hidden_dim=time_dim)
        self.in_conv = nn.Conv2d(in_ch, c0, kernel_size=3, padding=1)

        # Encoder: 28x28 -> 14x14 -> 7x7
        self.enc0_b1 = ResBlock2D(c0, c0, time_dim)
        self.enc0_b2 = ResBlock2D(c0, c0, time_dim)
        self.down0 = Downsample2D(c0)

        self.enc1_b1 = ResBlock2D(c0, c1, time_dim)
        self.enc1_b2 = ResBlock2D(c1, c1, time_dim)
        self.down1 = Downsample2D(c1)

        self.enc2_b1 = ResBlock2D(c1, c2, time_dim)
        self.enc2_b2 = ResBlock2D(c2, c2, time_dim)
        self.enc2_attn = SelfAttention2D(c2)

        # Bottleneck at 7x7
        self.mid_b1 = ResBlock2D(c2, c2, time_dim)
        self.mid_attn = SelfAttention2D(c2)
        self.mid_b2 = ResBlock2D(c2, c2, time_dim)

        # Decoder: 7x7 -> 14x14 -> 28x28
        self.dec2_b1 = ResBlock2D(c2 + c2, c2, time_dim)
        self.dec2_b2 = ResBlock2D(c2, c2, time_dim)
        self.dec2_attn = SelfAttention2D(c2)
        self.up2 = Upsample2D(c2)

        self.dec1_b1 = ResBlock2D(c2 + c1, c1, time_dim)
        self.dec1_b2 = ResBlock2D(c1, c1, time_dim)
        self.up1 = Upsample2D(c1)

        self.dec0_b1 = ResBlock2D(c1 + c0, c0, time_dim)
        self.dec0_b2 = ResBlock2D(c0, c0, time_dim)

        self.out_norm = nn.GroupNorm(8, c0)
        self.out_conv = nn.Conv2d(c0, in_ch, kernel_size=3, padding=1)
        nn.init.zeros_(self.out_conv.weight)
        nn.init.zeros_(self.out_conv.bias)

    def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        t_emb = self.time_embed(t)

        # Encoder
        h0 = self.enc0_b2(self.enc0_b1(self.in_conv(x), t_emb), t_emb)
        h1 = self.enc1_b2(self.enc1_b1(self.down0(h0), t_emb), t_emb)
        h2 = self.enc2_attn(self.enc2_b2(self.enc2_b1(self.down1(h1), t_emb), t_emb))

        # Bottleneck
        h = self.mid_b2(self.mid_attn(self.mid_b1(h2, t_emb)), t_emb)

        # Decoder
        h = self.dec2_attn(self.dec2_b2(self.dec2_b1(torch.cat([h, h2], dim=1), t_emb), t_emb))
        h = self.up2(h)
        h = self.dec1_b2(self.dec1_b1(torch.cat([h, h1], dim=1), t_emb), t_emb)
        h = self.up1(h)
        h = self.dec0_b2(self.dec0_b1(torch.cat([h, h0], dim=1), t_emb), t_emb)

        return self.out_conv(F.silu(self.out_norm(h)))

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
