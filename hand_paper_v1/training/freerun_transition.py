"""Free-running-prefix transition training.

Details:
- In every micro-batch chunk, the second sample becomes a free-running example if its paragraph has >= 2 lines;
  the rest stay teacher-forced (50 % mix).
- Prefix: the current model (eval mode, no grad) greedily decodes the image until it has emitted r newlines,
  r ~ U{1 .. n_lines - 1}. The r-th generated newline is dropped.
- The generated lines are aligned to the reference lines (post hoc) to find the reference line q of the last
  generated line. If it does not match (normalised edit cost >= 0.5) the sample stays teacher-forced.
- Sequence: input = [SOT] + prefix + continuation, continuation = [newline] + reference lines q+1.. (newline-
  joined); targets = continuation + EOT. Prefix positions carry no loss. Token corruption only on continuation
  inputs.
- Loss: L = L_CE (continuation only) + lambda * L_transition, where L_transition = weighted CE over the first 5
  continuation targets with weights newline 1, first post-newline char 4, second 2, third 1, fourth 1 (K = 4),
  lambda = 1.0.
No line boxes and no positional-encoding change.
"""
import random

import Levenshtein
import torch

WEIGHTS = (1.0, 4.0, 2.0, 1.0, 1.0)


@torch.no_grad()
def generate_until_newlines(model, images, image_hw, level, targets_nl, cap, newline_id):
    """Batched greedy decoding; sample i stops right before emitting its targets_nl[i]-th newline."""
    from hand_paper_v1.models.hierarchical_fusion import HANDCombinedCrossAttention
    was = model.training
    model.eval()
    dec = model.decoder
    levels, key_pad, c, state = model.encode(images, image_hw, level)
    attns = [m for m in model.modules() if isinstance(m, HANDCombinedCrossAttention)]
    for a in attns:
        a.kv_memo = {}
    B = images.shape[0]
    last = torch.full((B, 1), dec.sot, dtype=torch.long, device=images.device)
    out, nls, done, cache = [[] for _ in range(B)], [0] * B, [False] * B, []
    for _ in range(cap):
        nxt = dec.step(last, cache, levels, key_pad, state).argmax(-1)
        last = nxt[:, None]
        for i in range(B):
            if done[i]:
                continue
            t = int(nxt[i])
            if t == dec.eot:
                done[i] = True
            elif t == newline_id:
                nls[i] += 1
                if nls[i] >= targets_nl[i]:
                    done[i] = True
                else:
                    out[i].append(t)
            else:
                out[i].append(t)
        if all(done):
            break
    for a in attns:
        a.kv_memo = None
    model.train(was)
    return out


def build_example(prefix_ids, ref_text, charset, sot, eot, pad, newline_id):
    """-> (tokens_in, targets, n_prefix) or None if the generated prefix cannot be aligned to the reference."""
    gen = "".join(charset[i] for i in prefix_ids if i < len(charset))
    ref_lines = ref_text.split("\n")
    last = gen.split("\n")[-1]
    costs = [Levenshtein.distance(last, r) / max(1, len(last), len(r)) for r in ref_lines]
    q = min(range(len(ref_lines)), key=costs.__getitem__)
    if costs[q] >= 0.5 or q >= len(ref_lines) - 1:
        return None
    cont = [newline_id] + [charset.index(ch) for ch in "\n".join(ref_lines[q + 1:])]
    seq = list(prefix_ids) + cont
    return [sot] + seq, seq + [eot], len(prefix_ids)


def transition_loss(logits, targets, starts):
    """Weighted CE over the first len(WEIGHTS) targets after each start index (padding / out-of-vocabulary targets
    skipped). logits (B, T, V)."""
    ce, w = [], []
    V = logits.shape[-1]
    for b, s in enumerate(starts):
        if s is None:
            continue
        for k, wk in enumerate(WEIGHTS):
            t = s + k
            if t >= targets.shape[1] or int(targets[b, t]) >= V:
                break
            ce.append(torch.nn.functional.cross_entropy(logits[b, t][None], targets[b, t][None]))
            w.append(wk)
    if not ce:
        return logits.sum() * 0
    w = torch.tensor(w, device=logits.device)
    return (torch.stack(ce) * w).sum() / w.sum()


def pick_transition(n_lines, rng=random):
    return rng.randint(1, n_lines - 1)
