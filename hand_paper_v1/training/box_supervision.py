"""Line-box attention supervision. Training only;
inference never sees a box.

For a target character of line i, p_line = sum_j A_tj M_ij is the final decoder layer's cross-attention mass
(mean over heads and fusion levels) inside line i's region on the encoder grid; L_box = mean(-log(p_line + eps)).

Details:
- Boxes are fractions of the (cropped) image, so dpi resizes keep them exact. Shear / perspective / elastic
  augmentation moves them slightly; the margin absorbs this.
- Grid region: rows floor(top*H_f) .. ceil(bottom*H_f) - 1 (no vertical margin: at stride 32 adjacent line boxes
  already overlap), cols floor(left*W_f) - 1 .. ceil(right*W_f) (1 feature column = 8 px margin), clipped to the
  valid (unpadded) grid.
- Supervised tokens: character targets only. Newline, EOT and padding are excluded, as are synthetic samples and
  samples without boxes.
"""
import math

import torch

EPS = 1e-6


def line_masks(line_boxes, image_hw, padded_hw, width_reduction, extra=1):
    """-> list (per sample) of (n_lines, L) bool on the padded feature grid, or None for samples without boxes."""
    from hand_paper_v1.models.encoder import HANDEncoder
    Hp, Wp = HANDEncoder.feature_size(padded_hw[0], padded_hw[1], width_reduction, extra)
    out = []
    for boxes, (h, w) in zip(line_boxes, image_hw):
        if not boxes:
            out.append(None)
            continue
        hf, wf = HANDEncoder.feature_size(int(h), int(w), width_reduction, extra)
        m = torch.zeros(len(boxes), Hp, Wp, dtype=torch.bool)
        for k, (t, b, l, r) in enumerate(boxes):
            r0, r1 = max(0, math.floor(t * hf)), min(hf, max(math.floor(t * hf) + 1, math.ceil(b * hf)))
            c0, c1 = max(0, math.floor(l * wf) - 1), min(wf, math.ceil(r * wf) + 1)
            m[k, r0:r1, c0:c1] = True
        out.append(m.view(len(boxes), -1))
    return out


def token_lines(targets, newline_id, eot, pad, num_symbols):
    """(B, T) line index of each character target, -1 where unsupervised (newline / EOT / pad / non-char)."""
    nl = targets == newline_id
    line = torch.cumsum(nl.long(), 1) - nl.long()          # number of newlines strictly before position t
    ok = (~nl) & (targets != eot) & (targets != pad) & (targets < num_symbols)
    return torch.where(ok, line, torch.full_like(line, -1))


def box_loss(attn, masks, tok_line):
    """attn (B, T, L) probabilities; masks list of (n_lines, L) or None; tok_line (B, T). -> (loss, n_tokens, mass)."""
    losses, masses = [], []
    for b, m in enumerate(masks):
        if m is None:
            continue
        sel = (tok_line[b] >= 0) & (tok_line[b] < m.shape[0])
        if not sel.any():
            continue
        mk = m.to(attn.device)[tok_line[b][sel]]               # (n, L)
        p = (attn[b][sel] * mk.float()).sum(-1)
        losses.append(-torch.log(p + EPS))
        masses.append(p.detach())
    if not losses:
        return attn.sum() * 0, 0, None
    l = torch.cat(losses)
    return l.mean(), l.numel(), torch.cat(masses).mean()
