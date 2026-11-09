"""Two separate mechanisms behind v1:388 "scheduled teacher forcing [Bengio 2015] with 20% random token errors".

A. Token corruption (PAPER, p = 0.20): each decoder-input position except <sot> and padding is replaced,
   with probability p, by a token drawn uniformly from the charset (layout tokens included). Targets are
   never touched. Constant rate.
B. Scheduled sampling (Bengio et al. 2015): with probability eps(step) a decoder input is replaced by
   the model's own argmax prediction for that position from a teacher-forced pass (two-pass
   approximation standard for Transformers). eps grows over training:
     inverse_sigmoid  eps = max_p * (1 - k / (k + exp(step / k)))    (Bengio's form; midpoint at k ln k)
     linear           eps = max_p * min(1, step / k)
"""
import math

import torch


def corrupt_inputs(tokens_in, p, num_symbols, pad_id, generator=None):
    """tokens_in (B,T) starting with <sot>; returns a new tensor."""
    if p <= 0:
        return tokens_in.clone()
    hit = torch.rand(tokens_in.shape, generator=generator, device=tokens_in.device) < p
    hit[:, 0] = False                                     # keep <sot>
    hit &= tokens_in != pad_id
    rnd = torch.randint(0, num_symbols, tokens_in.shape, generator=generator, device=tokens_in.device)
    return torch.where(hit, rnd, tokens_in)


def sampling_probability(step, schedule, k, max_p):
    if schedule == "linear":
        return max_p * min(1.0, step / k)
    if schedule == "inverse_sigmoid":
        return max_p * (1.0 - k / (k + math.exp(min(step / k, 700.0))))
    raise ValueError(schedule)


def mix_predictions(tokens_in, predictions, eps, pad_id, generator=None):
    """Replace decoder inputs at positions 1..T-1 by the prediction made at the previous position."""
    if eps <= 0:
        return tokens_in
    prev_pred = torch.cat([tokens_in[:, :1], predictions[:, :-1]], dim=1)
    use = torch.rand(tokens_in.shape, generator=generator, device=tokens_in.device) < eps
    use[:, 0] = False
    use &= tokens_in != pad_id
    return torch.where(use, prev_pred, tokens_in)
