"""Memory-augmented attention, arXiv v1 Eq. 11 [Sukhbaatar et al. 2015, cited]:

    A_M(Q, K, V, M) = softmax(Q [K; M]^T / sqrt(d_k)) [V; M]

M is a learnable k x d matrix, split across heads like K and V, and concatenated to the projected keys
AND values (literal Eq. 11). Fig. 1 places it in the cross-attention block. k is not given by v1.
Memory slots are never padding. Eq. 29's complexity scaling omega multiplies the logits.
"""
import math

import torch
from torch import nn


class HANDMemoryAttention(nn.Module):
    def __init__(self, d_model, num_heads, slots):
        super().__init__()
        self.h, self.dk = num_heads, d_model // num_heads
        self.memory = nn.Parameter(torch.randn(slots, d_model) / math.sqrt(d_model))

    def forward(self, q, k, v, logits, key_pad, omega):
        """q (B,h,T,dk), k/v (B,h,L,dk), logits = qk^T/sqrt(dk) (B,h,T,L), key_pad (B,L) True = pad,
        omega (B,) -> (B,h,T,dk)."""
        B = q.shape[0]
        m = self.memory.view(-1, self.h, self.dk).transpose(0, 1)            # (h, k, dk)
        mem_logits = torch.einsum("bhtd,hkd->bhtk", q, m) / math.sqrt(self.dk)
        om = omega.view(B, 1, 1, 1)
        full = torch.cat([(logits * om).masked_fill(key_pad[:, None, None, :], float("-inf")), mem_logits * om], -1)
        attn = torch.softmax(full, dim=-1)
        values = torch.cat([v, m.unsqueeze(0).expand(B, -1, -1, -1)], dim=2)  # [V; M]
        return attn @ values
