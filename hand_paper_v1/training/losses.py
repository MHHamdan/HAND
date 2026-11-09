"""HAND objective, arXiv v1 Sec. IV-D, Eq. 32-36.

  L_total  = lambda_layout(C) L_layout + lambda_text(C) L_text + lambda_c L_c                    (Eq. 32)
  L_layout = CE on layout-token target positions, per-sequence mean then batch mean               (Eq. 33)       
  L_text   = CE on every other target position (characters, newline, <eot>), same normalisation  (Eq. 34)
  L_c      = ||C(x) - C_target(x)||^2 + lambda_reg ||grad_x C(x)||_1                              (Eq. 35)       
  lambda_k(C) = lambda_k^0 (1 + gamma_k C) / (1 + exp(delta_k (C - theta_k)))                     (Eq. 36)       

lambda_k(C) is evaluated per sample with the detached complexity (the weights steer the CE terms; C is
supervised only by L_c). The gradient penalty is the mean absolute input gradient of C (double
back-propagation; the trainer passes images with requires_grad). C_target (undefined in v1):
"level_prior" maps the curriculum level to {0, .25, .5, .75, 1}; "measured" is a normalised mean of
region, line, length and page counts (train-split references).
"""
import torch
import torch.nn.functional as F


def dynamic_weight(c, lambda_0, gamma, delta, theta):
    return lambda_0 * (1 + gamma * c) / (1 + torch.exp(delta * (c - theta)))


def _per_sequence_ce(logits, targets, select):
    """mean over selected positions of each sequence, then mean over sequences that have any."""
    ce = F.cross_entropy(logits.transpose(1, 2), targets, reduction="none")    # (B, T)
    sel = select.float()
    n = sel.sum(1)
    per_seq = (ce * sel).sum(1) / n.clamp(min=1)
    has = n > 0
    return per_seq, has


def measured_complexity(n_regions, n_lines, n_chars, n_pages, ref):
    """Normalised structural complexity in [0, 1]; ref = train-split maxima per quantity."""
    parts = [min(1.0, n_regions / ref["regions"]), min(1.0, n_lines / ref["lines"]),
             min(1.0, n_chars / ref["chars"]), min(1.0, (n_pages - 1) / 2.0)]
    return sum(parts) / len(parts)


class HANDLoss:
    def __init__(self, cfg, layout_token_ids, pad_id):
        self.c = cfg["loss"]
        self.msap_enabled = cfg["msap"]["enabled"]
        self.layout_ids = torch.tensor(sorted(layout_token_ids))
        self.pad = pad_id

    def __call__(self, logits, targets, complexity, c_target, images=None):
        """logits (B,T,V), targets (B,T) with pad, complexity (B,) or None, c_target (B,)."""
        lc = self.c
        valid = targets != self.pad
        is_layout = torch.isin(targets, self.layout_ids.to(targets.device)) & valid
        tgt = targets.masked_fill(~valid, 0)
        text_ps, text_has = _per_sequence_ce(logits, tgt, valid & ~is_layout)
        lay_ps, lay_has = _per_sequence_ce(logits, tgt, is_layout)
        out = {}
        if complexity is not None:
            cd = complexity.detach()
            w_text = dynamic_weight(cd, lc["lambda_0"], lc["gamma"], lc["delta_text"], lc["theta"])
            w_lay = dynamic_weight(cd, lc["lambda_0"], lc["gamma"], lc["delta_layout"], lc["theta"])
        else:
            w_text = w_lay = torch.ones(logits.shape[0], device=logits.device)
        l_text = (w_text * text_ps)[text_has].mean() if text_has.any() else logits.sum() * 0
        l_layout = (w_lay * lay_ps)[lay_has].mean() if lay_has.any() else logits.sum() * 0
        total = l_text + l_layout
        out["text"], out["layout"] = text_ps[text_has].mean().detach() if text_has.any() else None, \
            lay_ps[lay_has].mean().detach() if lay_has.any() else None
        if complexity is not None and self.msap_enabled:
            mse = ((complexity - c_target) ** 2).mean()
            l_c = mse
            if images is not None and images.requires_grad and lc["lambda_reg"] > 0:
                g, = torch.autograd.grad(complexity.sum(), images, create_graph=True)
                gp = g.abs().mean()
                l_c = l_c + lc["lambda_reg"] * gp
                out["grad_penalty"] = gp.detach()
            total = total + lc["lambda_c"] * l_c
            out["complexity_mse"] = mse.detach()
        out["total"] = total
        return out
