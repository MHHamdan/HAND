"""Gradient accumulation over chunks of the padded batch reproduces the full-batch gradient (float64, dropout
off, no input corruption or scheduled sampling), with and without the Eq. 35 gradient penalty."""
import torch

from hand_paper_v1.config import load_config
from hand_paper_v1.training.trainer import LAYOUT_BEGIN, LAYOUT_END
from hand_paper_v1.training.trainer import HANDTrainer


def _batch(n_sym, B=4, H=64, W=128, T=9):
    g = torch.Generator().manual_seed(0)
    sot, pad = n_sym + 1, n_sym + 2
    tokens = torch.randint(0, n_sym, (B, T), generator=g)
    tokens_in = torch.cat([torch.full((B, 1), sot), tokens[:, :-1]], 1)
    return {"images": torch.randn(B, 3, H, W, generator=g, dtype=torch.float64), "image_hw": [(H, W - 8 * i) for i in range(B)],
            "tokens_in": tokens_in, "targets": tokens, "level": "paragraph", "names": [f"s{i}" for i in range(B)],
            "stats": [{"pages": 1, "regions": 1, "lines": 2, "chars": T}] * B, "texts": [""] * B}


def _grad(micro, step):
    cfg, _ = load_config(overrides={"teacher_forcing.token_corruption_p": 0.0, "teacher_forcing.scheduled_sampling": False,
                                    "optimisation.amp": False, "optimisation.grad_clip": 1e9})
    charset = [chr(97 + i) for i in range(20)] + list(LAYOUT_BEGIN + LAYOUT_END)
    torch.manual_seed(0)
    tr = HANDTrainer(cfg, charset, torch.device("cpu"))
    tr.model.double()
    for mod in tr.model.modules():
        if hasattr(mod, "p2d"):
            mod.scale = 0.0
        if isinstance(mod, torch.nn.Dropout):
            mod.p = 0.0
        if isinstance(mod, torch.nn.MultiheadAttention):
            mod.dropout = 0.0
    tr.step, tr.optimizer.step = step, (lambda: None)
    orig = tr.loss
    tr.loss = lambda lg, *a, **k: orig(lg.double(), *[x.double() if torch.is_tensor(x) and x.is_floating_point() else x
                                                     for x in a], **k)
    tr.train_step(_batch(len(charset)), 0, micro=micro)
    return torch.cat([p.grad.flatten() for p in tr.model.parameters() if p.grad is not None])


def test_micro_batch_matches_full_batch():
    for step in (1, 0):                                  # step 0: gradient penalty active
        full, micro = _grad(None, step), _grad(2, step)
        assert float((full - micro).norm() / full.norm()) < 1e-10
