"""CTC pre-training model, encoder transfer into HAND, synthetic line generator (CPU)."""
import os

import torch
import torch.nn.functional as F

from hand_paper_v1.config import load_config
from hand_paper_v1.datasets.synthetic import SyntheticLineGenerator, clusters
from hand_paper_v1.models.hand import HANDModel
from hand_paper_v1.training.ctc_pretrain import HANDCTCLineModel, ctc_greedy, init_hand_encoder_from_ctc
from hand_paper_v1.training.provenance import ROOT

MANIFEST = os.path.join(ROOT, "experiments", "arxiv_v1_reconstruction", "fonts", "font_manifest_local.json")


def test_ctc_model_shapes_and_loss_backprop():
    cfg, _ = load_config()
    torch.manual_seed(0)
    m = HANDCTCLineModel(cfg, 99)
    x = torch.randn(2, 3, 48, 400)
    logits, lens = m(x, [(48, 400), (48, 240)])
    assert logits.shape == (2, 50, 100) and lens.tolist() == [50, 30]
    logp = F.log_softmax(logits, -1).transpose(0, 1)
    loss = F.ctc_loss(logp, torch.randint(0, 99, (12,)), lens, torch.tensor([7, 5]), blank=99)
    loss.backward()
    assert m.encoder.blocks[0].gated_dsconv.w_global.weight.grad.abs().sum() > 0


def test_ctc_greedy_collapses_repeats_and_blanks():
    lg = torch.full((1, 6, 4), -10.0)
    for t, k in enumerate([1, 1, 3, 2, 2, 3]):
        lg[0, t, k] = 0
    assert ctc_greedy(lg, torch.tensor([6]), blank=3) == [[1, 2]]


def test_encoder_transfer_from_ctc_into_hand(tmp_path):
    cfg, _ = load_config()
    torch.manual_seed(0)
    ctc = HANDCTCLineModel(cfg, 99)
    p = tmp_path / "ctc.pt"
    torch.save({"model": ctc.state_dict()}, p)
    torch.manual_seed(1)
    hand = HANDModel(cfg, 99)
    dec_before = hand.decoder.output.weight.clone()
    rep = init_hand_encoder_from_ctc(hand, str(p))
    assert rep["loaded"] == rep["encoder_tensors"] and not rep["not_loaded"]
    assert torch.equal(hand.encoder.blocks[2].octave.low.weight, ctc.encoder.blocks[2].octave.low.weight)
    assert torch.equal(hand.decoder.output.weight, dec_before)          # decoder stays random (Alg. 1 l.2)


def test_synthetic_generator_is_deterministic_and_keeps_combining_marks():
    assert clusters("Aūch") == ["A", "ū", "c", "h"]
    assert clusters("ūx") == ["ū", "x"]
    a = SyntheticLineGenerator(MANIFEST, ["Hat der herr", "mit den herrn"], seed=3)
    b = SyntheticLineGenerator(MANIFEST, ["Hat der herr", "mit den herrn"], seed=3)
    (ia, ta), (ib, tb) = a.sample(), b.sample()
    assert ta == tb and (ia == ib).all() and ia.ndim == 3 and ia.shape[2] == 3
