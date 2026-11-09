"""Line-box attention supervision: masks on the grid, token-to-line mapping, loss behaviour, gradient flow, and
that inference is unchanged (boxes are never used outside training)."""
import torch

from hand_paper_v1.config import load_config
from hand_paper_v1.datasets.read2016 import LAYOUT_BEGIN, LAYOUT_END, fractional_boxes, line_window
from hand_paper_v1.models.hand import HANDModel
from hand_paper_v1.training.box_supervision import box_loss, line_masks, token_lines

CS = [chr(97 + i) for i in range(20)] + list(LAYOUT_BEGIN + LAYOUT_END) + ["\n"]


def test_masks_inside_valid_grid_and_ordered():
    boxes = [(0.0, 0.33, 0.0, 1.0), (0.33, 0.66, 0.0, 0.5), (0.66, 1.0, 0.0, 1.0)]
    m = line_masks([boxes], [(192, 256)], (256, 512), 8)[0]          # padded beyond the image
    Hp, Wp = 8, 64
    g = m.view(3, Hp, Wp)
    assert not g[:, 6:, :].any() and not g[:, :, 32:].any()          # padding rows / cols excluded (valid 6 x 32)
    rows = [g[k].any(1).nonzero().flatten().tolist() for k in range(3)]
    assert rows[0][0] == 0 and rows[2][-1] == 5 and rows[0][0] < rows[1][0] < rows[2][0]
    assert not g[1, :, 18:].any()                                     # right edge 0.5*32=16, +1 margin col


def test_token_lines_change_at_newlines():
    nl, eot, pad = CS.index("\n"), len(CS), len(CS) + 2
    t = torch.tensor([[0, 1, nl, 2, nl, 3, 4, eot, pad]])
    assert token_lines(t, nl, eot, pad, len(CS)).tolist() == [[0, 0, -1, 1, -1, 2, 2, -1, -1]]


def test_loss_low_inside_high_outside():
    m = [torch.tensor([[1, 1, 0, 0], [0, 0, 1, 1]], dtype=torch.bool)]
    tl = torch.tensor([[0, 1]])
    inside = torch.tensor([[[0.5, 0.5, 0, 0], [0, 0, 0.5, 0.5]]])
    outside = torch.tensor([[[0, 0, 0.5, 0.5], [0.5, 0.5, 0, 0]]])
    assert box_loss(inside, m, tl)[0] < 1e-4 and box_loss(outside, m, tl)[0] > 10


def test_window_boxes_follow_crop():
    import numpy as np
    lines = [{"text": "a", "top": 0, "bottom": 50, "left": 0, "right": 100},
             {"text": "b", "top": 45, "bottom": 100, "left": 0, "right": 100},
             {"text": "c", "top": 95, "bottom": 150, "left": 0, "right": 100}]
    import random
    img, text, top, sub = line_window(np.zeros((150, 100, 3), np.uint8), lines, 2, rng=random.Random(1), with_top=True)
    fb = fractional_boxes(sub, top, img.shape[0], img.shape[1])
    assert len(fb) == text.count("\n") + 1 == 2 and all(0 <= v <= 1 for b in fb for v in b)


def test_gradients_reach_cross_attention_and_inference_unchanged():
    cfg, _ = load_config(overrides={"msap.enabled": False, "attention.use_memory": False, "attention.use_sparse": False})
    torch.manual_seed(0)
    m = HANDModel(cfg, len(CS))
    img, hw = torch.randn(1, 3, 96, 256), [(96, 256)]
    tok = torch.randint(0, 20, (1, 6))
    m.eval()
    with torch.no_grad():
        ref, _ = m(img, hw, tok, "paragraph")
    a = m.decoder.layers[-1].cross.attn
    for x in a:
        x.keep_attn = []
    m.train()
    for mod in m.modules():
        if isinstance(mod, torch.nn.Dropout):
            mod.p = 0.0
    m(img, hw, tok, "paragraph")
    attn = torch.stack([t for x in a for t in x.keep_attn]).mean(0)
    masks = line_masks([[(0.0, 0.5, 0.0, 1.0), (0.5, 1.0, 0.0, 1.0)]], hw, (96, 256), 8)
    loss, n, _ = box_loss(attn, masks, torch.tensor([[0, 0, 0, 1, 1, 1]]))
    loss.backward()
    assert torch.isfinite(loss) and n == 6
    assert a[0].q_proj.weight.grad is not None and a[0].q_proj.weight.grad.abs().sum() > 0
    for x in a:
        x.keep_attn = None
    m.eval()
    with torch.no_grad():
        again, _ = m(img, hw, tok, "paragraph")
    assert torch.equal(ref, again)
