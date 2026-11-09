"""Five-level curriculum (arXiv v1 Sec. IV-B, Eq. 19-21, Alg. 1) and curriculum dropout."""
import math

LEVELS = ["line", "paragraph", "single_page", "double_page", "triple_page"]


def batch_size(level, b0, gamma, b_min):
    """Eq. 21: B_l = max(floor(B_0 * gamma^l), B_min), l = 0 for the first level."""
    return max(int(math.floor(b0 * gamma ** LEVELS.index(level))), b_min)


def curriculum_dropout_scale(samples_seen, T):
    """Morerio et al. 2017 exponential curriculum dropout: p(s) = p * (1 - exp(-10 s / T)) (CITATION_DEFAULT)."""
    return 1.0 - math.exp(-10.0 * samples_seen / T)


def set_dropout_scale(model, scale):
    from hand_paper_v1.models.encoder import HANDMixDropout
    import torch.nn as nn
    for m in model.modules():
        if isinstance(m, HANDMixDropout):
            m.scale = scale
        elif isinstance(m, (nn.Dropout, nn.Dropout2d)):
            if not hasattr(m, "_p_full"):
                m._p_full = m.p
            m.p = m._p_full * scale
        elif isinstance(m, nn.MultiheadAttention):
            if not hasattr(m, "_p_full"):
                m._p_full = m.dropout
            m.dropout = m._p_full * scale


def transfer(model, state_dict):
    """Eq. 20 W_l = W_{l-1} + dW_l: load the previous level's best weights; report keys."""
    own = model.state_dict()
    loadable = {k: v for k, v in state_dict.items() if k in own and own[k].shape == v.shape}
    shape_changed = sorted(k for k, v in state_dict.items() if k in own and own[k].shape != v.shape)
    missing = sorted(set(own) - set(loadable))
    unexpected = sorted(set(state_dict) - set(own))
    model.load_state_dict(loadable, strict=False)
    return {"loaded": len(loadable), "missing": missing, "unexpected": unexpected, "shape_changed": shape_changed}
