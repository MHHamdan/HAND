"""Greedy autoregressive decoding (Fig. 1 argmax; stop at <eot> or max_tokens).

The image is encoded once (encoder, C(x), gate, first pass, MSAP state); the decoder then runs one position
per step with each layer's earlier inputs cached (HANDDecoder.step), which is exactly equivalent to
re-running the whole prefix.
"""
import torch


LENGTH_CAP = {"per_cell": None, "repeat_lines": None}   # runaway safeguards (set_length_cap); None = off


def set_length_cap(cfg, charset=None):
    inf = cfg.get("inference", {})
    LENGTH_CAP["per_cell"] = inf.get("length_cap_per_cell")
    LENGTH_CAP["repeat_lines"] = inf.get("stop_repeated_lines")
    LENGTH_CAP["newline"] = charset.index("\n") if charset and "\n" in charset else None


def _caps(model, image_hw, level, max_tokens):
    """Reference-free per-image cap = ceil(per_cell * H_f * W_f) + 10 from the image's own feature grid
    (train-split maximum chars per cell: 0.404 line, 0.389 paragraph; per_cell 0.5)."""
    if not LENGTH_CAP["per_cell"]:
        return [max_tokens] * len(image_hw)
    from hand_paper_v1.models.encoder import LEVEL_TO_SCALE, HANDEncoder
    extra = model.encoder.head_for(LEVEL_TO_SCALE[level]).extra_width_stride
    out = []
    for h, w in image_hw:
        hf, wf = HANDEncoder.feature_size(int(h), int(w), model.encoder.trunk_width_reduction, extra)
        out.append(min(max_tokens, int(LENGTH_CAP["per_cell"] * hf * wf + 0.999) + 10))
    return out


def _repeating(seq, nl, k):
    """True if the last k completed lines are identical and non-trivial (loop guard)."""
    if seq[-1:] != [nl]:
        return False
    lines, cur = [], []
    for t in seq[:-1]:
        if t == nl:
            lines.append(tuple(cur))
            cur = []
        else:
            cur.append(t)
    lines.append(tuple(cur))
    return len(lines) >= k and len(lines[-1]) >= 3 and len(set(lines[-k:])) == 1


@torch.no_grad()
def greedy_decode(model, images, image_hw, level, max_tokens=3000, epoch=10 ** 9, newline_id=None,
                  return_scores=False):
    """Returns (token lists, complexity); with return_scores also the per-token max softmax probability lists
    (confidence of each emitted symbol, used to order regions for mAP_CER as in DAN's harness)."""
    model.eval()
    dec = model.decoder
    from hand_paper_v1.models.hierarchical_fusion import HANDCombinedCrossAttention
    levels, key_pad, c, state = model.encode(images, image_hw, level, epoch)
    attns = [m for m in model.modules() if isinstance(m, HANDCombinedCrossAttention)]
    for a in attns:
        a.kv_memo = {}                                         # per image: encoder K/V projected once
    B = images.shape[0]
    tokens = torch.full((B, 1), dec.sot, dtype=torch.long, device=images.device)
    done = torch.zeros(B, dtype=torch.bool, device=images.device)
    out = [[] for _ in range(B)]
    scores = [[] for _ in range(B)]
    caps = _caps(model, image_hw, level, max_tokens)
    rep = LENGTH_CAP["repeat_lines"]
    newline_id = LENGTH_CAP.get("newline") if newline_id is None else newline_id
    cache = []
    last = tokens
    for _ in range(max(caps)):
        logits = dec.step(last, cache, levels, key_pad, state)
        nxt = logits.argmax(-1)
        conf = logits.float().softmax(-1).max(-1).values if return_scores else None
        last = nxt[:, None]
        for i in range(B):
            if not done[i]:
                if nxt[i].item() == dec.eot:
                    done[i] = True
                else:
                    out[i].append(nxt[i].item())
                    if conf is not None:
                        scores[i].append(conf[i].item())
                    if len(out[i]) >= caps[i] or (rep and newline_id is not None and _repeating(out[i], newline_id, rep)):
                        done[i] = True
        if done.all():
            break
    for a in attns:
        a.kv_memo = None
    return (out, c, scores) if return_scores else (out, c)


@torch.no_grad()
def beam_decode(model, images, image_hw, level, beam=5, max_tokens=3000, alpha=0.6, epoch=10 ** 9):
    """Beam search per image (diagnostic). Score = sum log p / lp(len) with the
    GNMT length penalty lp = ((5 + len) / 6) ** alpha. Same reference-free cap as greedy. Returns token
    lists like greedy_decode."""
    model.eval()
    dec = model.decoder
    from hand_paper_v1.models.hierarchical_fusion import HANDCombinedCrossAttention
    attns = [m for m in model.modules() if isinstance(m, HANDCombinedCrossAttention)]
    caps = _caps(model, image_hw, level, max_tokens)
    results = []
    for i in range(images.shape[0]):
        levels, key_pad, c, state = model.encode(images[i:i + 1], image_hw[i:i + 1], level, epoch)
        K = beam
        levels = [lv.expand(K, -1, -1) for lv in levels]
        key_pad = key_pad.expand(K, -1)
        st = {k: (v.expand(K, *v.shape[1:]) if torch.is_tensor(v) else v) for k, v in state.items()}
        for a in attns:
            a.kv_memo = {}
        dev = images.device
        last = torch.full((K, 1), dec.sot, dtype=torch.long, device=dev)
        scores = torch.zeros(K, device=dev)
        scores[1:] = float("-inf")                        # start from one live hypothesis
        seqs = [[] for _ in range(K)]
        cache, finished = [], []
        for t in range(caps[i]):
            logp = torch.log_softmax(dec.step(last, cache, levels, key_pad, st).float(), -1)   # (K, V)
            cand = (scores[:, None] + logp).view(-1)
            top = torch.topk(cand, 2 * K)
            new_seqs, new_scores, origins, tokens = [], [], [], []
            for sc, idx in zip(top.values.tolist(), top.indices.tolist()):
                b, tok = divmod(idx, logp.shape[1])
                if sc == float("-inf"):
                    continue
                if tok == dec.eot:
                    L = len(seqs[b]) + 1
                    finished.append((sc / (((5 + L) / 6) ** alpha), seqs[b]))
                    continue
                new_seqs.append(seqs[b] + [tok]); new_scores.append(sc); origins.append(b); tokens.append(tok)
                if len(new_seqs) == K:
                    break
            best_fin = max((f[0] for f in finished), default=float("-inf"))
            if not new_seqs:
                break
            # stop when no live hypothesis can beat the best finished one even with the most favourable penalty
            L_live = len(new_seqs[0])
            if finished and max(new_scores) / (((5 + caps[i]) / 6) ** alpha) < best_fin and \
                    max(new_scores) / (((5 + L_live) / 6) ** alpha) < best_fin:
                break
            while len(new_seqs) < K:                       # pad the beam with dead copies
                new_seqs.append(new_seqs[0]); new_scores.append(float("-inf")); origins.append(origins[0]); tokens.append(tokens[0])
            o = torch.tensor(origins, device=dev)
            cache[:] = [h.index_select(0, o) for h in cache]
            seqs, scores = new_seqs, torch.tensor(new_scores, device=dev)
            last = torch.tensor(tokens, device=dev)[:, None]
        if not finished:                                   # cap reached: best live hypothesis
            Lb = [len(s) for s in seqs]
            finished = [(scores[k].item() / (((5 + Lb[k]) / 6) ** alpha), seqs[k]) for k in range(K)]
        results.append(max(finished, key=lambda f: f[0])[1])
    for a in attns:
        a.kv_memo = None
    return results
