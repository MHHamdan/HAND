"""Multi-Scale Adaptive Processing (arXiv v1 Sec. IV-C, Eq. 23-31, Alg. 1-3).

Runtime path (HANDModel.forward):
  encoder trunk -> C(x) (Eq. 23/43) -> complexity gate (Eq. 24) -> scale head + fusion levels
  -> first pass f1 = f_base + alpha_e PE(f_base) (Eq. 25-26, Alg. 2)
  -> P_doc = DocumentContextEncoding(f1), R = RelativePositionEncoding (Alg. 3 l.2-3)
  -> adaptive query q = E(y) + alpha(C) P_doc + beta(C) R (Eq. 27, done in HANDDecoder)
  -> memory + sparse attention with logits x omega(C) (Eq. 11-13, 29-31), output x alpha(C) (Alg. 3 l.9)

Reconstruction choices: C per sample at train and test; P_doc = linear map of the mean of the
final-level f1 over valid positions; R_t = PE^1D(t) (so with alpha = 0 and beta = 1 the query reduces to
Eq. 8); alpha_0 = 1, beta_0 = omega_0 = 2 with gamma = 0, delta = 1, theta = 0.5 initially, so beta and omega
are ~1 at mid complexity; MSAP attention replaces the cross-attention of every decoder layer; Faster-DAN's
parallel line decoding is not used. When MSAP is disabled: no complexity network, alpha_e = 1 (plain
Eq. 6), q = E(y) + PE^1D(t), omega = 1, no output scaling.
"""
import torch
from torch import nn

from .complexity import HANDComplexityEstimator, HANDComplexityGate, HANDComplexityScaling
from .positional_encoding import HANDPositionalEncoding2D


class HANDMSAP(nn.Module):
    def __init__(self, cfg, trunk_channels):
        super().__init__()
        m, d = cfg["msap"], cfg["decoder"]["d_model"]
        self.enabled = m["enabled"]
        self.use_gating = m["enabled"] and m["complexity_gating"]
        self.scale_output_by_alpha = m["scale_cross_output_by_alpha"]
        fp = m["first_pass"]
        self.alpha0_pe, self.gamma_pe, self.e_warmup = fp["alpha_0"], fp["gamma"], fp["e_warmup"]
        self.pe2d = HANDPositionalEncoding2D(d)
        if self.enabled:
            c = m["complexity"]
            self.estimator = HANDComplexityEstimator(trunk_channels, c["mode"], c["d_phi"], c["d_h"],
                                                     tuple(c["canonical_pool"]), c["dropout"])
            self.gate = HANDComplexityGate(trunk_channels) if self.use_gating else None
            s = m["scaling"]
            self.alpha = HANDComplexityScaling(s["alpha_0"], s["gamma"], s["delta"], s["theta"])
            self.beta = HANDComplexityScaling(s["beta_0"], s["gamma"], s["delta"], s["theta"])
            self.omega = HANDComplexityScaling(s["omega_0"], s["gamma"], s["delta"], s["theta"])
            self.doc_context = nn.Linear(d, d)

    def alpha_e(self, epoch):
        """Eq. 26: alpha_e = alpha_0 (1 + gamma min(1, e / E_warmup)); 0.10 -> 0.15 (PAPER)."""
        if not self.enabled:
            return 1.0
        return self.alpha0_pe * (1 + self.gamma_pe * min(1.0, epoch / self.e_warmup))

    def complexity(self, trunk, valid_hw, level):
        return self.estimator(trunk, valid_hw, level) if self.enabled else None

    def gated(self, trunk, c, valid_hw):
        return self.gate(trunk, c, valid_hw) if self.use_gating else trunk

    def first_pass(self, level_map, epoch):
        """Eq. 25 on one (B,d,H,W) level map."""
        pe = self.pe2d(level_map.shape[-2], level_map.shape[-1], level_map.device)
        return level_map + self.alpha_e(epoch) * pe.unsqueeze(0)

    def state(self, c, f1_final_flat, key_pad):
        """Per-sample alpha, beta, omega (B,) and P_doc (B,d)."""
        B, device = f1_final_flat.shape[0], f1_final_flat.device
        if not self.enabled:
            one = torch.ones(B, device=device)
            return {"alpha": torch.zeros(B, device=device), "beta": one, "omega": one, "p_doc": None,
                    "output_scale": None}
        valid = (~key_pad).float().unsqueeze(-1)
        p_doc = self.doc_context((f1_final_flat * valid).sum(1) / valid.sum(1).clamp(min=1))
        alpha = self.alpha(c)
        return {"alpha": alpha, "beta": self.beta(c), "omega": self.omega(c), "p_doc": p_doc,
                "output_scale": alpha if self.scale_output_by_alpha else None}
