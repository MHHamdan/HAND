"""Faster-DAN document positional encoding: index semantics, identical state from the training
path (whole prefix) and the inference path (token by token), and forward == incremental step."""
import torch

from hand_paper_v1.config import load_config
from hand_paper_v1.datasets.read2016 import LAYOUT_BEGIN, LAYOUT_END
from hand_paper_v1.models.decoder import doc_indices
from hand_paper_v1.models.hand import HANDModel

CS = [chr(97 + i) for i in range(20)] + list(LAYOUT_BEGIN + LAYOUT_END) + ["\n"]
N, NL = len(CS), CS.index("\n")
EOT, SOT, PAD = N, N + 1, N + 2


def test_indices_semantics():
    toks = torch.tensor([[SOT, 0, 1, 2, NL, 3, 4, NL, 5, PAD]])
    line, idx = doc_indices(toks, NL, N, PAD)
    assert line.tolist() == [[-1, 0, 0, 0, 0, 1, 1, 1, 2, 2]]
    assert idx.tolist() == [[1, 0, 1, 2, 3, 0, 1, 2, 0, 0]]


def test_training_and_inference_state_identical():
    toks = torch.tensor([[SOT, 0, 1, NL, 2, 3, 4, NL, 5, 6]])
    full = doc_indices(toks, NL, N, PAD)
    for t in range(1, toks.shape[1] + 1):              # inference: state recomputed from the growing prefix
        pre = doc_indices(toks[:, :t], NL, N, PAD)
        assert pre[0][0, -1] == full[0][0, t - 1] and pre[1][0, -1] == full[1][0, t - 1]


def test_forward_equals_incremental_step():
    cfg, _ = load_config(overrides={"msap.enabled": False, "attention.use_memory": False, "attention.use_sparse": False,
                                    "decoder.doc_pe": True})
    torch.manual_seed(0)
    m = HANDModel(cfg, N).eval()
    m.decoder.newline_id = NL
    img, hw = torch.randn(1, 3, 96, 256), [(96, 256)]
    toks = torch.tensor([[SOT, 0, 1, NL, 2, 3, NL, 4]])
    with torch.no_grad():
        levels, kp, c, st = m.encode(img, hw, "paragraph")
        full = m.decoder(toks, levels, kp, st)
        cache, steps = [], []
        for t in range(toks.shape[1]):
            steps.append(m.decoder.step(toks[:, t:t + 1], cache, levels, kp, st))
    assert torch.allclose(full[0], torch.stack(steps, 1)[0], atol=1e-4)
