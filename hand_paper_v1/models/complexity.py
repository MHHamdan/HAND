"""Complexity assessment (arXiv v1 Eq. 23/42-43), complexity gate (Eq. 24/44), scaling factors (Eq. 28/46).

Eq. 43:  f_pool = AdaptivePool(f, [H_l, W_l]);  h1 = LN(ReLU(W1 f_pool + b1));
         h2 = Dropout(p_d) ReLU(W2 h1 + b2);       C(x) = sigmoid(W3 h2 + b3),  p_d = 0.2 (PAPER)
with [H_l, W_l] = [4,16] line, [8,16] paragraph, [16,16r] page and W1 in R^{d_h x (H_l W_l d_f)}.

Read literally, W1's input size changes per level (4,096 ... 196,608 inputs), so a single phi cannot be
initialised once and transferred across levels as Alg. 1 requires, and at the triple level W1 alone would
exceed the whole 5.60 M model (spec Sec. 11.2). Three interpretations are implemented:

  "C" (selected, RECONSTRUCTED_WITH_ASSUMPTION): 1x1 projection of the encoder channels to d_phi, then
      AdaptivePool to ONE canonical grid (v1's line grid [4,16]) and the Eq. 43 MLP. Keeps pooling ->
      flatten -> W1 -> LN -> W2 -> W3 literally, keeps phi shared and transferable, and is small.
  "B": per-level W1 with v1's literal pooling grids on the d_f channels, shared W2/W3.
  "A": global average pool -> Eq. 43 MLP (drops the spatial pooling grid).

Pooling is computed per sample on its valid (unpadded) region.
"""
import torch
import torch.nn.functional as F
from torch import nn

LITERAL_POOL = {"line": (4, 16), "paragraph": (8, 16), "single_page": (16, 16), "double_page": (16, 32),
                "triple_page": (16, 48)}


def _valid_crops(x, valid_hw):
    return [x[i:i + 1, :, :h, :w] for i, (h, w) in enumerate(valid_hw)]


class HANDComplexityEstimator(nn.Module):
    def __init__(self, c_in, mode="C", d_phi=32, d_h=64, canonical_pool=(4, 16), p_drop=0.2):
        super().__init__()
        self.mode = mode
        if mode == "C":
            self.reduce = nn.Conv2d(c_in, d_phi, 1)
            self.pool = canonical_pool
            self.w1 = nn.Linear(canonical_pool[0] * canonical_pool[1] * d_phi, d_h)
        elif mode == "B":
            self.w1 = nn.ModuleDict({lvl: nn.Linear(p[0] * p[1] * c_in, d_h) for lvl, p in LITERAL_POOL.items()})
        elif mode == "A":
            self.w1 = nn.Linear(c_in, d_h)
        else:
            raise ValueError(mode)
        self.norm = nn.LayerNorm(d_h)
        self.w2 = nn.Linear(d_h, d_h)
        self.drop = nn.Dropout(p_drop)
        self.w3 = nn.Linear(d_h, 1)

    def pooled(self, f, valid_hw, level):
        rows = []
        for crop in _valid_crops(f, valid_hw):
            if self.mode == "C":
                rows.append(F.adaptive_avg_pool2d(self.reduce(crop), self.pool).flatten(1))
            elif self.mode == "B":
                rows.append(F.adaptive_avg_pool2d(crop, LITERAL_POOL[level]).flatten(1))
            else:
                rows.append(crop.mean(dim=(2, 3)))
        return torch.cat(rows, 0)

    def forward(self, f, valid_hw, level):
        p = self.pooled(f, valid_hw, level)
        w1 = self.w1[level] if self.mode == "B" else self.w1
        h1 = self.norm(F.relu(w1(p)))
        h2 = self.drop(F.relu(self.w2(h1)))
        return torch.sigmoid(self.w3(h2)).squeeze(-1)          # (B,) in [0, 1]


class HANDComplexityGate(nn.Module):
    """Eq. 24:  F_s(x) = F(x) (.) sigmoid(W_g [C(x); Pool(F(x))] + b_g), channel-wise (global avg pool)."""

    def __init__(self, channels):
        super().__init__()
        self.w_g = nn.Linear(channels + 1, channels)

    def forward(self, f, complexity, valid_hw):
        pooled = torch.cat([c.mean(dim=(2, 3)) for c in _valid_crops(f, valid_hw)], 0)
        g = torch.sigmoid(self.w_g(torch.cat([complexity[:, None], pooled], -1)))
        return f * g[:, :, None, None]


class HANDComplexityScaling(nn.Module):
    """Eq. 28:  s(C) = s_0 (1 + gamma C) / (1 + exp(delta (C - theta))); gamma, delta, theta learned (v1:1020).
    s_0 is a fixed constant."""

    def __init__(self, s0, gamma, delta, theta):
        super().__init__()
        self.s0 = s0
        self.gamma = nn.Parameter(torch.tensor(float(gamma)))
        self.delta = nn.Parameter(torch.tensor(float(delta)))
        self.theta = nn.Parameter(torch.tensor(float(theta)))

    def forward(self, c):
        return self.s0 * (1 + self.gamma * c) / (1 + torch.exp(self.delta * (c - self.theta)))
