"""Two-pass decoding: sequence construction, line-independent attention mask, and that
pass-2 logits of one line do not depend on another line's tokens."""
import torch

from hand_paper_v1.config import load_config
from hand_paper_v1.datasets.read2016 import LAYOUT_BEGIN, LAYOUT_END
from hand_paper_v1.models.hand import HANDModel
from hand_paper_v1.models.two_pass import attention_mask, batch_from_texts, build_sequence, two_pass_decode

CS = [chr(97 + i) for i in range(20)] + list(LAYOUT_BEGIN + LAYOUT_END) + ["\n"]


def test_build_sequence():
    nl, sot, eot = CS.index("\n"), 100, 101
    inp, tgt, pos, li = build_sequence([0, 1, nl, 2, 3, 4], nl, sot, eot)
    assert inp == [sot, 0, 2, 0, 1, 2, 3, 4]
    assert tgt == [0, 2, eot, 1, eot, 3, 4, eot]
    assert li == [0, 0, 0, 1, 1, 2, 2, 2] and pos == [0, 1, 2, 0, 1, 0, 1, 2]


def test_mask_is_line_independent():
    li = [0, 0, 0, 1, 1, 2, 2, 2]
    m = attention_mask(li, len(li))
    assert not m[5, 0] and not m[5, 2]          # line 2 sees pass 1
    assert m[5, 3] and m[6, 4]                   # line 2 never sees line 1
    assert not m[6, 5] and m[5, 6]               # causal inside a line
    assert m[1, 2] and not m[2, 1]               # pass 1 causal


def test_line_logits_do_not_depend_on_other_lines():
    cfg, _ = load_config(overrides={"msap.enabled": False, "attention.use_memory": False, "attention.use_sparse": False})
    torch.manual_seed(0)
    m = HANDModel(cfg, len(CS)).eval()
    m.decoder.newline_id = CS.index("\n")
    img = torch.randn(1, 3, 96, 256)
    with torch.no_grad():
        tb1 = batch_from_texts(["abc\ndef"], CS, m.decoder.sot, m.decoder.eot, m.decoder.pad, "cpu")
        tb2 = batch_from_texts(["abc\ndst"], CS, m.decoder.sot, m.decoder.eot, m.decoder.pad, "cpu")
        tb2["tokens_in"][0, 3:6] = tb1["tokens_in"][0, 3:6]     # same pass 1 and same line 1
        l1, _ = m.forward_two_pass(img, [(96, 256)], tb1, "paragraph")
        l2, _ = m.forward_two_pass(img, [(96, 256)], tb2, "paragraph")
    assert torch.allclose(l1[0, :6], l2[0, :6], atol=1e-5)      # pass 1 + line 1 unaffected by line 2
    out = two_pass_decode(m, img, [(96, 256)], "paragraph", caps=[40], max_lines=4)
    assert isinstance(out[0], list)
