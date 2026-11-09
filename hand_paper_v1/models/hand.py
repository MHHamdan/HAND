"""HANDModel: the reconstructed arXiv:2412.18981v1 network (encoder + MSAP + six-layer decoder).

See hand_paper_v1/__init__.py for provenance: this is NOT the e14 (DAN-derived) model.
"""
import torch
from torch import nn

from .decoder import HANDDecoder
from .encoder import LEVEL_TO_SCALE, HANDEncoder
from .msap import HANDMSAP
from .padding import valid_region


def _null():
    from contextlib import nullcontext
    return nullcontext()


class HANDModel(nn.Module):
    def __init__(self, cfg, num_symbols):
        super().__init__()
        self.cfg = cfg
        if not cfg["fusion"]["enabled"]:
            cfg = {**cfg, "fusion": {**cfg["fusion"], "source_blocks": [5]}}
        self.encoder = HANDEncoder(cfg)
        self.msap = HANDMSAP(cfg, self.encoder.trunk_channels)
        src = cfg["fusion"]["source_blocks"]
        self.num_levels = 3 if src == "octave" else len(set(src) | {5})
        self.decoder = HANDDecoder(cfg, num_symbols, self.num_levels)

    def trunk_valid_hw(self, image_hw):
        r = self.encoder.trunk_width_reduction
        return [HANDEncoder.feature_size(int(h), int(w), r, 1) for h, w in image_hw]

    def encode(self, images, image_hw, level, epoch=0):
        """images (B,3,H,W) padded; image_hw (B,2) true sizes. Returns levels (list of (B,L,d)), key_pad
        (B,L), complexity (B,) or None, MSAP state."""
        scale = LEVEL_TO_SCALE[level]
        pi = self.encoder.padding_invariant
        # statistics region = the image's own canvas when it carries one, else its true size
        region = [hw.canvas if getattr(hw, "canvas", None) else (int(hw[0]), int(hw[1])) for hw in image_hw]
        with valid_region(region, images.shape[-2:]) if pi else _null():
            trunk, block_outs = self.encoder.trunk(images)
        trunk_hw = self.trunk_valid_hw(image_hw)
        c = self.msap.complexity(trunk, trunk_hw, level)
        trunk = self.msap.gated(trunk, c, trunk_hw)
        with valid_region(region, images.shape[-2:]) if pi else _null():
            heads = self.encoder.head(trunk, block_outs, scale)
        maps = [self.msap.first_pass(m, epoch) for m in heads]
        B, d, Hf, Wf = maps[-1].shape
        extra = self.encoder.head_for(scale).extra_width_stride
        if pi:
            canvas_w = None
            if any(getattr(hw, "canvas", None) for hw in image_hw):
                canvas_w = torch.tensor([HANDEncoder.feature_size(h, w, self.encoder.trunk_width_reduction, extra)[1]
                                         for h, w in region], device=images.device).view(-1, 1, 1)
            for a in self._sparse_modules():
                a.grid_w, a.canvas_w = Wf, canvas_w
        key_pad = torch.ones(B, Hf, Wf, dtype=torch.bool, device=images.device)
        for i, (h, w) in enumerate(image_hw):
            hf, wf = HANDEncoder.feature_size(int(h), int(w), self.encoder.trunk_width_reduction, extra)
            key_pad[i, :hf, :wf] = False
        key_pad = key_pad.flatten(1)                                  # j = y * W_f + x (Eq. 6)
        levels = [m.flatten(2).transpose(1, 2) for m in maps]          # (B, H_f W_f, d)
        state = self.msap.state(c, levels[-1], key_pad)
        return levels, key_pad, c, state

    def _sparse_modules(self):
        if not hasattr(self, "_sparse_cache"):
            from .sparse_attention import HANDSparseAttention
            self._sparse_cache = [m for m in self.modules() if isinstance(m, HANDSparseAttention)]
        return self._sparse_cache

    def forward_two_pass(self, images, image_hw, tb, level, epoch=0):
        levels, key_pad, c, state = self.encode(images, image_hw, level, epoch)
        return self.decoder.forward_structured(tb["tokens_in"], tb["pos"], tb["line_idx"], tb["mask"], levels,
                                               key_pad, state), c

    def forward(self, images, image_hw, tokens_in, level, epoch=0):
        levels, key_pad, c, state = self.encode(images, image_hw, level, epoch)
        return self.decoder(tokens_in, levels, key_pad, state), c

    def parameter_budget(self):
        """Parameter count per component."""
        def n(m):
            return sum(p.numel() for p in m.parameters()) if m is not None else 0
        e, dec, ms = self.encoder, self.decoder, self.msap
        rows = {"stem (block 1 FCN 7x7)": n(e.blocks[0].fcn_in)}
        for i, b in enumerate(e.blocks):
            rows[f"encoder block {i + 1}"] = n(b) - (rows["stem (block 1 FCN 7x7)"] if i == 0 else 0)
        rows["scale heads + C_f->d projections"] = n(e.heads)
        rows["fusion level projections"] = n(e.fusion_project)
        rows["embeddings"] = n(dec.embedding)
        sa = sum(n(l.self_attn) for l in dec.layers)
        mem = sum(sum(a.memory.memory.numel() for a in l.cross.attn if a.memory is not None) for l in dec.layers)
        cross = sum(n(l.cross) for l in dec.layers) - mem
        rows["self attention (6 layers)"] = sa
        rows["memory matrices (6 layers)"] = mem
        rows["cross attention projections, memory+sparse branches (6 layers)"] = cross - sum(
            l.cross.level_weights.numel() for l in dec.layers)
        rows["sparse attention (mask only)"] = 0
        rows["fusion weights lambda_l (6 layers)"] = sum(l.cross.level_weights.numel() for l in dec.layers)
        rows["FFN (6 layers)"] = sum(n(l.ffn) for l in dec.layers)
        rows["LayerNorm (6 layers)"] = sum(n(l.norm1) + n(l.norm2) + n(l.norm3) for l in dec.layers)
        rows["complexity network phi"] = n(getattr(ms, "estimator", None))
        rows["complexity gate W_g"] = n(getattr(ms, "gate", None))
        rows["MSAP scaling + document context"] = n(ms) - rows["complexity network phi"] - rows["complexity gate W_g"]
        rows["output head"] = n(dec.output)
        rows["TOTAL"] = n(self)
        assert sum(v for k, v in rows.items() if k != "TOTAL") == rows["TOTAL"], rows
        return rows
