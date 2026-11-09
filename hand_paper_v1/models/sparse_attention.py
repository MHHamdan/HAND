"""Sparse attention, arXiv v1 Eq. 12:  A_S(Q,K,V) = softmax(QK^T / sqrt(d_k) (.) W) V,  W a sparse mask.

PAPER_EQUATION_CORRECTED_FOR_INTENDED_SEMANTICS: multiplying logits by a 0/1 mask sets excluded logits
to 0, not to -inf, so every key keeps weight exp(0) and nothing is masked. The intended semantics
("focusing on critical local regions") is implemented: allowed positions keep their score, excluded
positions get -inf.

Pattern (validation-selected among the two below). Cross-attention queries are output tokens with
no spatial position, so the window is anchored at the key with the highest (head-averaged, detached)
score for that query:
  * "local"          keys whose flattened index j satisfies |j - j*| <= window
  * "local_strided"  "local" plus every `stride`-th key (strided global keys, Child et al. 2019 style)
"""
import torch
from torch import nn


def sparse_mask(logits, key_pad, pattern, window, stride, grid_w=None, canvas_w=None):
    """logits (B,h,T,L), key_pad (B,L) -> allowed (B,1,T,L) bool. With grid_w (padded feature width)
    flattened indices are taken in valid-width coordinates, so the window does not depend on padding; with
    canvas_w (B,1,1) in the image's own canvas-width coordinates instead."""
    with torch.no_grad():
        s = logits.mean(1).masked_fill(key_pad[:, None, :], float("-inf"))   # (B,T,L)
        anchor = s.argmax(-1, keepdim=True)                                   # (B,T,1)
        j = torch.arange(logits.shape[-1], device=logits.device).view(1, 1, -1)
        if grid_w is not None:
            wv = canvas_w if canvas_w is not None else \
                (~key_pad.view(key_pad.shape[0], -1, grid_w)[:, 0, :]).sum(-1).view(-1, 1, 1)
            j, anchor = (j // grid_w) * wv + j % grid_w, (anchor // grid_w) * wv + anchor % grid_w
        allowed = (j - anchor).abs() <= window
        if pattern == "local_strided":
            allowed = allowed | (j % stride == 0)
        elif pattern != "local":
            raise ValueError(pattern)
        allowed = allowed & ~key_pad[:, None, :]
    return allowed.unsqueeze(1)


class HANDSparseAttention(nn.Module):
    def __init__(self, pattern="local", window=64, stride=16):
        super().__init__()
        self.pattern, self.window, self.stride = pattern, window, stride

    def forward(self, q, k, v, logits, key_pad, omega):
        allowed = sparse_mask(logits, key_pad, self.pattern, self.window, self.stride, getattr(self, "grid_w", None),
                              getattr(self, "canvas_w", None))
        scaled = logits * omega.view(-1, 1, 1, 1)          # omega before masking: d/d omega of -inf is NaN
        attn = torch.softmax(scaled.masked_fill(~allowed, float("-inf")), dim=-1)
        return attn @ v
