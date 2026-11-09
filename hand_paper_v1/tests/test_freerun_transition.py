"""Free-running transition training: example construction from a generated prefix and the transition loss."""
import torch

from hand_paper_v1.training.freerun_transition import WEIGHTS, build_example, transition_loss

CS = list("abcdefgh") + ["\n"]
NL, SOT, EOT, PAD = CS.index("\n"), 100, 101, 102


def ids(s):
    return [CS.index(c) for c in s]


def test_example_continues_after_the_aligned_line():
    ref = "abc\ndef\ngha"
    ti, tg, n = build_example(ids("abc\ndeh"), ref, CS, SOT, EOT, PAD, NL)   # model is on line 1 ("def", 1 error)
    assert n == 7 and ti[0] == SOT and ti[1:8] == ids("abc\ndeh")
    assert tg[n:] == [NL] + ids("gha") + [EOT]


def test_example_rejected_when_unaligned_or_at_last_line():
    assert build_example(ids("hhhhh"), "abc\ndef", CS, SOT, EOT, PAD, NL) is None
    assert build_example(ids("abc\ndef"), "abc\ndef", CS, SOT, EOT, PAD, NL) is None


def test_transition_loss_weights():
    V = 10
    logits = torch.zeros(1, 8, V)
    targets = torch.zeros(1, 8, dtype=torch.long)
    logits[0, 3, 0] = 50.0                         # first post-newline target (start 2 + 1) predicted well
    good = transition_loss(logits, targets, [2])
    logits2 = torch.zeros(1, 8, V)
    bad = transition_loss(logits2, targets, [2])
    assert good < bad and len(WEIGHTS) == 5
