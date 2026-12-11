"""Combined memory + sparse cross-attention (arXiv v1 Eq. 13, Alg. 3) and adaptive feature fusion (Eq. 14).

Eq. 13 / Alg. 3:  Head_i = A_i(Q_i, K_i, V_i), A_i = lambda_mem * A_M + lambda_sparse * A_S with
lambda_mem = lambda_sparse = 0.5 (PAPER, Alg. 3 "Initialize"); this reads Alg. 3's [A_M; A_S] as this
weighted combination per head. "Initialize" makes the two lambdas learned weights with those initial values
(`attention.lambda_learnable`; false = fixed constants, an earlier reading). Both
branches use Eq. 29's complexity-scaled logits (omega).

Eq. 14:  C = sum_l lambda_l * MultiHeadAttn_l(Q, K_l, V_l), lambda_l learnable, l over hierarchy levels of
f^1D (encoder block outputs, configurable). Projection weights are shared across levels by default
(`fusion.share_attention_weights`, a parameter-budget choice recorded in the config); lambda_l start at 1/L.
"""
import math

import torch
from torch import nn

from .memory_attention import HANDMemoryAttention
from .sparse_attention import HANDSparseAttention


class HANDCombinedCrossAttention(nn.Module):
    def __init__(self, d_model, num_heads, memory_slots, sparse_cfg, lambda_mem=0.5, lambda_sparse=0.5,
                 use_memory=True, use_sparse=True, dropout=0.1, lambda_learnable=False):
        super().__init__()
        assert d_model % num_heads == 0
        self.h, self.dk = num_heads, d_model // num_heads
        self.q_proj, self.k_proj = nn.Linear(d_model, d_model), nn.Linear(d_model, d_model)
        self.v_proj, self.out_proj = nn.Linear(d_model, d_model), nn.Linear(d_model, d_model)
        self.use_memory, self.use_sparse = use_memory, use_sparse
        self.memory = HANDMemoryAttention(d_model, num_heads, memory_slots) if use_memory else None
        self.sparse = HANDSparseAttention(**sparse_cfg) if use_sparse else None
        init = (lambda_mem, lambda_sparse) if (use_memory and use_sparse) else (1.0, 1.0)
        if lambda_learnable and use_memory and use_sparse:
            # Alg. 3 "Initialize: lambda_mem = 0.5, lambda_sparse = 0.5": initial values of learned weights
            self.lambda_params = nn.Parameter(torch.tensor(init, dtype=torch.float32))
        else:
            self.lambda_params = None
            self.lambdas = init
        self.dropout = nn.Dropout(dropout)

    def _lambdas(self):
        return (self.lambda_params[0], self.lambda_params[1]) if self.lambda_params is not None else self.lambdas

    def _split(self, x):
        B, N, _ = x.shape
        return x.view(B, N, self.h, self.dk).transpose(1, 2)

    def forward(self, query, kv, key_pad, omega, level_index=0):
        """query (B,T,d), kv (B,L,d), key_pad (B,L) True = pad, omega (B,) -> (B,T,d)."""
        q = self._split(self.q_proj(query))
        memo = getattr(self, "kv_memo", None)
        if memo is not None and level_index in memo:            # incremental decoding: encoder K/V fixed
            k, v = memo[level_index]
        else:
            k, v = self._split(self.k_proj(kv)), self._split(self.v_proj(kv))
            if memo is not None:
                memo[level_index] = (k, v)
        logits = q @ k.transpose(-1, -2) / math.sqrt(self.dk)
        out = 0
        lam = self._lambdas()
        if self.memory is not None:
            out = out + lam[0] * self.memory(q, k, v, logits, key_pad, omega)
        if self.sparse is not None:
            out = out + lam[1] * self.sparse(q, k, v, logits, key_pad, omega)
        if self.memory is None and self.sparse is None:   # plain cross-attention (both ablated)
            attn = torch.softmax((logits * omega.view(-1, 1, 1, 1)).masked_fill(key_pad[:, None, None, :],
                                                                                float("-inf")), -1)
            if getattr(self, "keep_attn", None) is not None:   # line-box supervision (training only)
                self.keep_attn.append(attn.mean(1))           # (B, T, L), mean over heads
            out = attn @ v
        B, _, T, _ = out.shape
        return self.out_proj(self.dropout(out.transpose(1, 2).reshape(B, T, -1)))


class HANDHierarchicalFusion(nn.Module):
    def __init__(self, num_levels, make_attention, share_weights=True):
        super().__init__()
        self.num_levels = num_levels
        n = 1 if share_weights else num_levels
        self.attn = nn.ModuleList([make_attention() for _ in range(n)])
        self.level_weights = nn.Parameter(torch.full((num_levels,), 1.0 / num_levels))

    def forward(self, query, levels, key_pad, omega):
        """levels: list of (B,L,d), all on the same grid (shared key_pad)."""
        out = 0
        for i, kv in enumerate(levels):
            a = self.attn[0 if len(self.attn) == 1 else i]
            out = out + self.level_weights[i] * a(query, kv, key_pad, omega, i)
        return out
