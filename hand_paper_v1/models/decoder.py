"""HAND decoder, arXiv v1 Sec. III-B, Eq. 8-17, Fig. 1 ("Decoder block (6x)").

Each of the 6 layers (PAPER):
    x = LN(x + MaskedSelfAttn(x)) Eq. 9, 15 (causal, no window)
    c = sum_l lambda_l CombinedCrossAttn_l(x, f^1D_l) Eq. 10-14, 29 (memory+sparse, omega(C))
    c = c * alpha(C) Alg. 3 l.9 (MSAP enabled)
    x = LN(x + c) Eq. 15
    x = LN(x + PFFN(x)) Eq. 15-16
Output: p_t = softmax(W_out h_t + b_out) (Eq. 17). Input: adaptive query (Eq. 27, MSAP) which reduces to
E(y_{t-1}) + PE^1D(t) (Eq. 8) when MSAP is disabled. d, heads, d_ff: A-13. Sub-layer dropout 0.1: A-13.
"""
import torch
import torch.nn.functional as F
from torch import nn

from .hierarchical_fusion import HANDCombinedCrossAttention, HANDHierarchicalFusion
from .positional_encoding import HANDPositionalEncoding1D


class HANDDecoderLayer(nn.Module):
    def __init__(self, cfg, num_levels):
        super().__init__()
        dc, at, fu = cfg["decoder"], cfg["attention"], cfg["fusion"]
        d, h, p = dc["d_model"], dc["num_heads"], dc["dropout"]
        self.self_attn = nn.MultiheadAttention(d, h, dropout=p, batch_first=True)

        def make():
            return HANDCombinedCrossAttention(
                d, h, at["memory_slots"], {"pattern": at["sparse_pattern"], "window": at["sparse_window"],
                                           "stride": at["sparse_stride"]},
                at["lambda_mem"], at["lambda_sparse"], at["use_memory"], at["use_sparse"], p,
                at.get("lambda_learnable", False))
        self.cross = HANDHierarchicalFusion(num_levels, make, fu["share_attention_weights"])
        self.ffn = nn.Sequential(nn.Linear(d, dc["d_ff"]), nn.ReLU(), nn.Dropout(p), nn.Linear(dc["d_ff"], d))
        self.norm1, self.norm2, self.norm3 = nn.LayerNorm(d), nn.LayerNorm(d), nn.LayerNorm(d)
        self.drop = nn.Dropout(p)

    def forward(self, x, levels, key_pad, causal, state, history=None):
        """history (B,t,d): this layer's inputs at earlier positions (incremental decoding; x is then the last
        position only and needs no mask)."""
        if history is None:
            sa, _ = self.self_attn(x, x, x, attn_mask=causal, need_weights=False)
        else:
            kv = torch.cat([history, x], 1)
            sa, _ = self.self_attn(x, kv, kv, need_weights=False)
        x = self.norm1(x + self.drop(sa))
        c = self.cross(x, levels, key_pad, state["omega"])
        if state["output_scale"] is not None:
            c = c * state["output_scale"].view(-1, 1, 1)
        x = self.norm2(x + self.drop(c))
        return self.norm3(x + self.drop(self.ffn(x)))


def doc_indices(tokens, newline_id, num_symbols, pad, layout_ids=()):
    """Faster-DAN document position (line index, index within line) of every decoder INPUT token, computed only from
    the token sequence itself (port of Faster_HAND get_line_indices_from_tokens): a character token that follows a
    non-character token (<sot>, newline, layout) opens a new line (line + 1, index 0); every other non-padding token
    advances the index by 1; padding repeats the state; before the first line the line index is -1."""
    b, t = tokens.shape
    nonpad = tokens != pad
    is_char = (tokens != newline_id) & (tokens < num_symbols) & nonpad
    if len(layout_ids):
        is_char &= ~torch.isin(tokens, torch.as_tensor(list(layout_ids), device=tokens.device))
    pos = torch.arange(t, device=tokens.device).unsqueeze(0).expand(b, t)
    last_np = torch.cummax(torch.where(nonpad, pos, torch.full_like(pos, -1)), dim=1).values
    prev_np = torch.cat([torch.full((b, 1), -1, device=tokens.device, dtype=last_np.dtype), last_np[:, :-1]], dim=1)
    prev_is_char = torch.where(prev_np >= 0, torch.gather(is_char, 1, prev_np.clamp(min=0)), torch.ones_like(is_char))
    new_line = is_char & ~prev_is_char
    line = torch.cumsum(new_line.long(), 1) - 1
    cnt = torch.cumsum(nonpad.long(), 1)
    seg = torch.cumsum(new_line.long(), 1)
    start = torch.zeros((b, t + 1), device=tokens.device, dtype=torch.long)
    start.scatter_(1, torch.where(new_line, seg, torch.zeros_like(seg)), torch.where(new_line, cnt, torch.zeros_like(cnt)))
    start[:, 0] = 0
    idx = cnt - torch.gather(start, 1, seg)
    return line, idx


class HANDDecoder(nn.Module):
    def __init__(self, cfg, num_symbols, num_levels):
        super().__init__()
        dc = cfg["decoder"]
        assert dc["num_layers"] == 6, "arXiv v1 Sec. III-B: six decoder layers"
        d = dc["d_model"]
        # ids: 0..num_symbols-1 charset, num_symbols = <eot>, +1 = <sot>, +2 = <pad>
        self.eot, self.sot, self.pad = num_symbols, num_symbols + 1, num_symbols + 2
        self.embedding = nn.Embedding(num_symbols + 3, d)
        self.pe1d = HANDPositionalEncoding1D(d)
        self.layers = nn.ModuleList([HANDDecoderLayer(cfg, num_levels) for _ in range(dc["num_layers"])])
        if dc.get("share_cross_kv"):                   # layer 0's K/V projections reused by every layer
            for layer in self.layers[1:]:
                for a, a0 in zip(layer.cross.attn, self.layers[0].cross.attn):
                    a.k_proj, a.v_proj = a0.k_proj, a0.v_proj
        self.output = nn.Linear(d, num_symbols + 1)   # charset + <eot>
        self.use_doc_pe = bool(dc.get("doc_pe"))       # recovery: Faster-DAN document positional encoding
        self.newline_id = None

    def doc_pe(self, history):
        """recovery: Faster-DAN document positional encoding [PE_{d/2}(line); PE_{d/2}(index in line)] for every
        position of `history` (B, T) (the full decoder input so far)."""
        from .positional_encoding import sinusoid_1d
        line, idx = doc_indices(history, self.newline_id, self.eot, self.pad)
        h = self.embedding.embedding_dim // 2
        return torch.cat([sinusoid_1d(line.clamp(min=0, max=10000), h), sinusoid_1d(idx.clamp(min=0, max=10000), h)], -1)

    def queries(self, tokens, state, offset=0, history=None):
        """Eq. 27: q_t = E(y_{t-1}) + alpha(C) P_doc + beta(C) R_t, R_t = PE^1D(t) (A-23). With `doc_pe` enabled
        (recovery), R_t is replaced by the Faster-DAN document position of each input token."""
        T = tokens.shape[1]
        if getattr(self, "use_doc_pe", False):
            full = tokens if history is None else history
            pe = self.doc_pe(full)[:, -T:]
            q = self.embedding(tokens) + state["beta"].view(-1, 1, 1) * pe
            if state["p_doc"] is not None:
                q = q + state["alpha"].view(-1, 1, 1) * state["p_doc"].unsqueeze(1)
            return q
        pe = self.pe1d(offset + T, tokens.device)[offset:]
        q = self.embedding(tokens) + state["beta"].view(-1, 1, 1) * pe.unsqueeze(0)
        if state["p_doc"] is not None:
            q = q + state["alpha"].view(-1, 1, 1) * state["p_doc"].unsqueeze(1)
        return q

    def forward_structured(self, tokens, pos, line_idx, mask, levels, key_pad, state):
        """Two-pass decoding (models/two_pass.py): explicit index-in-segment and line-index positions and a
        per-sample (B, T, T) self-attention mask (True = blocked). q = E(y) + beta PE1D(pos) + PE1D(line)."""
        from .positional_encoding import sinusoid_1d
        d = self.embedding.embedding_dim
        x = self.embedding(tokens) + state["beta"].view(-1, 1, 1) * sinusoid_1d(pos, d) + \
            sinusoid_1d(line_idx.clamp(min=0), d)
        if state["p_doc"] is not None:
            x = x + state["alpha"].view(-1, 1, 1) * state["p_doc"].unsqueeze(1)
        h = self.layers[0].self_attn.num_heads
        am = mask.repeat_interleave(h, dim=0)               # (B*heads, T, T)
        for layer in self.layers:
            x = layer(x, levels, key_pad, am, state)
        return self.output(x)

    def forward(self, tokens, levels, key_pad, state):
        T = tokens.shape[1]
        causal = torch.triu(torch.ones(T, T, dtype=torch.bool, device=tokens.device), 1)
        x = self.queries(tokens, state)
        ckpt = getattr(self, "activation_checkpoint", False) and self.training and torch.is_grad_enabled()
        for layer in self.layers:
            if ckpt:                                  # compute only: recompute each layer in backward
                from torch.utils.checkpoint import checkpoint
                x = checkpoint(layer, x, levels, key_pad, causal, state, use_reentrant=False)
            else:
                x = layer(x, levels, key_pad, causal, state)
        return self.output(x)   # (B, T, V_out) logits; softmax (Eq. 17) is in the loss / decoding

    def step(self, last_token, cache, levels, key_pad, state):
        """Exact incremental decoding: logits for the newest position given `cache` (list of per-layer input
        histories, updated in place). Equivalent to forward on the whole prefix (test_architecture)."""
        t = cache[0].shape[1] if cache else 0
        if getattr(self, "use_doc_pe", False):                 # token history for the document state
            if t == 0:
                self._tok_hist = last_token
            else:
                self._tok_hist = torch.cat([self._tok_hist, last_token], 1)
            x = self.queries(last_token, state, offset=t, history=self._tok_hist)
        else:
            x = self.queries(last_token, state, offset=t)
        new = []
        for i, layer in enumerate(self.layers):
            hist = cache[i] if cache else None
            new.append(x if hist is None else torch.cat([hist, x], 1))
            x = layer(x, levels, key_pad, None, state, history=hist)
        cache[:] = new
        return self.output(x)[:, -1]
