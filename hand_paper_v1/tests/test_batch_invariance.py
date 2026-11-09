"""With `encoder.padding_invariant` and a per-image canvas rule, a sample's prediction does not depend on
the other images in its batch (float64)."""
import torch

from hand_paper_v1.config import load_config
from hand_paper_v1.datasets.read2016 import LAYOUT_BEGIN, LAYOUT_END, pad_images, set_canvas
from hand_paper_v1.models.hand import HANDModel


def _model():
    cfg, _ = load_config(overrides={"encoder.padding_invariant": True,
                                    "data.canvas": {"line": [192, 768],
                                                    "paragraph": {"h_multiple": 192, "h_min": 192, "w_multiple": 128,
                                                                  "w_min": 768}}})
    set_canvas(cfg)
    torch.manual_seed(0)
    charset = [chr(97 + i) for i in range(20)] + list(LAYOUT_BEGIN + LAYOUT_END) + ["\n"]
    return HANDModel(cfg, len(charset)).double().eval(), len(charset)


def test_paragraph_prediction_is_batch_invariant():
    model, n = _model()
    g = torch.Generator().manual_seed(1)
    small = torch.randn(3, 70, 130, generator=g, dtype=torch.float64)
    big = torch.randn(3, 420, 900, generator=g, dtype=torch.float64)
    tokens = torch.randint(0, n, (1, 12), generator=g)
    with torch.no_grad():
        x1, hw1 = pad_images([small], "paragraph")
        xb, hwb = pad_images([small, big], "paragraph")
        assert x1.shape[-2:] != xb.shape[-2:]              # the batch really adds padding
        l1, _ = model(x1.double(), hw1, tokens, "paragraph")
        lb, _ = model(xb.double(), hwb, tokens.expand(2, -1), "paragraph")
    assert float((l1[0] - lb[0]).abs().max()) < 1e-8


def test_line_canvas_unchanged_by_padding_invariance():
    model, n = _model()
    g = torch.Generator().manual_seed(2)
    line = torch.randn(3, 48, 300, generator=g, dtype=torch.float64)
    tokens = torch.randint(0, n, (1, 8), generator=g)
    x, hw = pad_images([line], "line")
    with torch.no_grad():
        a, _ = model(x.double(), hw, tokens, "line")
        model.encoder.padding_invariant = False
        b, _ = model(x.double(), [tuple(h) for h in hw], tokens, "line")
    assert float((a - b).abs().max()) < 1e-8
