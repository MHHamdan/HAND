"""Sinusoidal positional encodings of arXiv v1 Eq. 7 (2D, x first) and Eq. 8 (1D)."""
import math

import torch
from torch import nn


def _freqs(n, device):
    # 10000^{-2i/n} for i = 0 .. n/2-1
    return torch.exp(torch.arange(0, n, 2, device=device, dtype=torch.float32) * (-math.log(10000.0) / n))


def sinusoid_1d(positions, dim):
    """positions (...,) float -> (..., dim) with sin on even, cos on odd channels."""
    f = _freqs(dim, positions.device)
    ang = positions.float().unsqueeze(-1) * f
    out = torch.zeros(*positions.shape, dim, device=positions.device)
    out[..., 0::2] = torch.sin(ang)
    out[..., 1::2] = torch.cos(ang)
    return out


class HANDPositionalEncoding2D(nn.Module):
    """Eq. 7: channels [0, d/2) encode x (horizontal), [d/2, d) encode y; d_m in the frequency is the
    model width d (PAPER). Fixed, no parameters."""

    def __init__(self, dim):
        super().__init__()
        assert dim % 4 == 0
        self.dim = dim

    def forward(self, h, w, device):
        half = self.dim // 2
        f = torch.exp(torch.arange(0, half, 2, device=device, dtype=torch.float32) * (-math.log(10000.0) / self.dim))
        x = torch.arange(w, device=device, dtype=torch.float32)[:, None] * f   # (w, half/2)
        y = torch.arange(h, device=device, dtype=torch.float32)[:, None] * f
        pe = torch.zeros(self.dim, h, w, device=device)
        pe[0:half:2] = torch.sin(x).t()[:, None, :].expand(-1, h, -1)
        pe[1:half:2] = torch.cos(x).t()[:, None, :].expand(-1, h, -1)
        pe[half::2] = torch.sin(y).t()[:, :, None].expand(-1, -1, w)
        pe[half + 1::2] = torch.cos(y).t()[:, :, None].expand(-1, -1, w)
        return pe  # (d, h, w)


class HANDPositionalEncoding1D(nn.Module):
    """Eq. 8: PE^1D(t), Vaswani sinusoid. Fixed, no parameters."""

    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, length, device):
        return sinusoid_1d(torch.arange(length, device=device), self.dim)  # (T, d)
