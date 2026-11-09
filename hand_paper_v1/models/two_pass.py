"""Minimal Faster-DAN-style two-pass paragraph decoding (a proposed reading of v1's
"MSAP enhances FasterDAN's two-pass strategy").

Faster-DAN (Coquenet et al. 2023): pass 1 predicts the first token of every line (line anchors) autoregressively;
pass 2 decodes all lines in parallel, each starting from its anchor. Here, for paragraphs (lines separated by
"\\n", no layout tokens):

  sequence  = [SOT, a_1 .. a_n] (pass 1, targets a_1 .. a_n, EOT)
              + for each line l: [a_l, c_l1 .. c_l(m-1)] (targets c_l1 .. c_l(m-1), EOT)
  query     = E(token) + PE1D(index in segment) + PE1D(line index)   (line index 0 = pass 1, l = line l)
  self-attn = pass-1 tokens: causal within pass 1;
              line-l tokens: every pass-1 token + earlier tokens of line l only (lines are independent given the
              anchors, so one line's error cannot corrupt the next)
Cross-attention is unchanged. The decoder weights are the same as the single-pass decoder (no new parameters).
"""
import torch


def split_lines(ids, nl):
    lines, cur = [], []
    for t in ids:
        if t == nl:
            lines.append(cur)
            cur = []
        else:
            cur.append(t)
    lines.append(cur)
    return [l for l in lines if l] or [[]]


def build_sequence(ids, nl, sot, eot):
    """-> inputs, targets, index-in-segment, line index (lists) for one sample."""
    lines = split_lines(ids, nl)
    anchors = [l[0] for l in lines if l]
    inp, tgt, pos, li = [sot] + anchors, anchors + [eot], list(range(len(anchors) + 1)), [0] * (len(anchors) + 1)
    for k, l in enumerate(lines, start=1):
        if not l:
            continue
        inp += l
        tgt += l[1:] + [eot]
        pos += list(range(len(l)))
        li += [k] * len(l)
    return inp, tgt, pos, li


def attention_mask(li, T):
    """(T, T) bool, True = blocked, for one sample's line indices (padded positions get line index -1)."""
    li = torch.as_tensor(li)
    n1 = int((li == 0).sum())
    q, k = li[:, None], li[None, :]
    idx = torch.arange(T)
    causal = idx[None, :] <= idx[:, None]
    allowed = ((q == 0) & (k == 0) & causal) | ((q > 0) & (k == 0)) | ((q > 0) & (k == q) & causal)
    allowed |= torch.eye(T, dtype=torch.bool)             # padded rows keep one key (no all -inf softmax)
    return ~allowed


def batch_from_texts(texts, charset, sot, eot, pad, device):
    nl = charset.index("\n")
    seqs = [build_sequence([charset.index(c) for c in t], nl, sot, eot) for t in texts]
    T = max(len(s[0]) for s in seqs)
    B = len(seqs)
    tokens_in = torch.full((B, T), pad, dtype=torch.long)
    targets = torch.full((B, T), pad, dtype=torch.long)
    pos = torch.zeros(B, T, dtype=torch.long)
    li = torch.full((B, T), -1, dtype=torch.long)
    for b, (i, t, p, l) in enumerate(seqs):
        n = len(i)
        tokens_in[b, :n], targets[b, :n] = torch.tensor(i), torch.tensor(t)
        pos[b, :n], li[b, :n] = torch.tensor(p), torch.tensor(l)
    mask = torch.stack([attention_mask(li[b].tolist(), T) for b in range(B)])
    return {k: v.to(device) for k, v in dict(tokens_in=tokens_in, targets=targets, pos=pos, line_idx=li, mask=mask).items()}


@torch.no_grad()
def two_pass_decode(model, images, image_hw, level, caps, max_lines=80, epoch=10 ** 9):
    """Greedy two-pass decoding per image. caps: per-image total-token caps. Returns token lists with
    lines joined by "\\n" (same format as greedy_decode)."""
    model.eval()
    dec = model.decoder
    nl = dec.newline_id
    results = []
    for i in range(images.shape[0]):
        levels, key_pad, c, state = model.encode(images[i:i + 1], image_hw[i:i + 1], level, epoch)
        # pass 1: anchors
        inp, pos, li = [dec.sot], [0], [0]
        anchors = []
        for _ in range(max_lines):
            T = len(inp)
            logits = dec.forward_structured(torch.tensor([inp], device=images.device),
                                            torch.tensor([pos], device=images.device),
                                            torch.tensor([li], device=images.device),
                                            attention_mask(li, T)[None].to(images.device), levels, key_pad, state)
            nxt = int(logits[0, -1].argmax())
            if nxt == dec.eot or nxt == nl:
                break
            anchors.append(nxt)
            inp.append(nxt); pos.append(len(pos)); li.append(0)
        if not anchors:
            results.append([])
            continue
        # pass 2: all lines in parallel
        lines = [[a] for a in anchors]
        done = [False] * len(lines)
        budget = caps[i]
        while not all(done) and sum(map(len, lines)) < budget:
            seq_in, seq_pos, seq_li, last = list(inp), list(pos), list(li), []
            for k, l in enumerate(lines, start=1):
                seq_in += l
                seq_pos += list(range(len(l)))
                seq_li += [k] * len(l)
                last.append(len(seq_in) - 1)
            T = len(seq_in)
            logits = dec.forward_structured(torch.tensor([seq_in], device=images.device),
                                            torch.tensor([seq_pos], device=images.device),
                                            torch.tensor([seq_li], device=images.device),
                                            attention_mask(seq_li, T)[None].to(images.device), levels, key_pad, state)
            nxt = logits[0, last].argmax(-1).tolist()
            for k, t in enumerate(nxt):
                if done[k]:
                    continue
                if t == dec.eot or t == nl or len(lines[k]) >= 400:
                    done[k] = True
                else:
                    lines[k].append(t)
        out = []
        for k, l in enumerate(lines):
            out += l + ([nl] if k < len(lines) - 1 else [])
        results.append(out)
    return results
