"""Line-core segmentation localiser.

Not a HAND component. The mechanism follows text-kernel / DBNet-style detectors from scene-text detection: predict a
shrunk "core" region of every text line (here the central CORE_FRAC of the box height, full box width), so cores of
vertically overlapping handwritten lines stay separated. Each connected component then is one line; the full box is
recovered by expanding the core height by 1 / CORE_FRAC.

Input: grey image at 1/2 resolution, values in [0, 1]. Output: core logits at 1/4 of that (8 px of the original).
"""
import numpy as np
import torch
from torch import nn

CORE_FRAC = 0.4
IN_SCALE = 0.5          # image downscale before the network
OUT_STRIDE = 4          # network stride on the downscaled image -> 8 px in the original
GEOM = {"core_frac": CORE_FRAC, "in_scale": IN_SCALE}   # per-run geometry (set_geometry; stored in checkpoints)


def set_geometry(core_frac=None, in_scale=None):
    if core_frac is not None:
        GEOM["core_frac"] = float(core_frac)
    if in_scale is not None:
        GEOM["in_scale"] = float(in_scale)


def block(ci, co, stride):
    return nn.Sequential(nn.Conv2d(ci, co, 3, stride, 1), nn.BatchNorm2d(co), nn.ReLU(inplace=True),
                         nn.Conv2d(co, co, 3, 1, 1), nn.BatchNorm2d(co), nn.ReLU(inplace=True))


class LineCoreNet(nn.Module):
    def __init__(self, w=32, n_out=1):
        super().__init__()
        self.n_out = n_out
        self.e1 = block(1, w, 1)            # /1
        self.e2 = block(w, 2 * w, 2)        # /2
        self.e3 = block(2 * w, 4 * w, 2)    # /4
        self.e4 = block(4 * w, 4 * w, 2)    # /8
        self.e5 = block(4 * w, 4 * w, 2)    # /16 (context)
        self.ctx = nn.Sequential(nn.Conv2d(4 * w, 4 * w, (1, 9), 1, (0, 4)), nn.ReLU(inplace=True),
                                 nn.Conv2d(4 * w, 4 * w, (1, 9), 1, (0, 4)), nn.ReLU(inplace=True))   # wide horizontal context
        self.u4 = block(8 * w, 4 * w, 1)
        self.u3 = block(8 * w, 4 * w, 1)
        self.head = nn.Conv2d(4 * w, n_out, 1)

    def forward(self, x):
        e1 = self.e1(x); e2 = self.e2(e1); e3 = self.e3(e2); e4 = self.e4(e3)
        e5 = self.ctx(self.e5(e4))
        up = lambda t, ref: nn.functional.interpolate(t, size=ref.shape[-2:], mode="nearest")
        d4 = self.u4(torch.cat([up(e5, e4), e4], 1))
        d3 = self.u3(torch.cat([up(d4, e3), e3], 1))
        out = self.head(d3)
        return out[:, 0] if self.n_out == 1 else out   # (B, H/4, W/4) or (B, C, H/4, W/4) per region type


def core_target(lines, H, W, classes=None):
    """Binary core mask on the output grid for an image of size H x W (original pixels); with `classes` (list of
    region types) one channel per type, using each line's "mode"."""
    if classes:
        return np.stack([core_target([l for l in lines if l.get("mode") == c], H, W) for c in classes])
    s = GEOM["in_scale"] / OUT_STRIDE
    h, w = int(np.ceil(H * s)), int(np.ceil(W * s))
    m = np.zeros((h, w), np.float32)
    for l in lines:
        c, hh = (l["top"] + l["bottom"]) / 2, (l["bottom"] - l["top"])
        t0, t1 = c - GEOM["core_frac"] * hh / 2, c + GEOM["core_frac"] * hh / 2
        r0, r1 = int(np.floor(t0 * s)), max(int(np.floor(t0 * s)) + 1, int(np.ceil(t1 * s)))
        c0, c1 = int(np.floor(l["left"] * s)), max(int(np.floor(l["left"] * s)) + 1, int(np.ceil(l["right"] * s)))
        m[max(0, r0):min(h, r1), max(0, c0):min(w, c1)] = 1
    return m


def separation_target(lines, H, W, cross_mult=2.0):
    """Instance-separation corridors on the output grid (training only).

    For every pair of distinct GT lines that are spatially close, the background cells between their cores get
    weight 1 (x cross_mult when the two lines belong to different region types):
      vertical pair    horizontal overlap > 0, centre distance < 2 mean heights: rows strictly between the cores,
                       over the horizontal overlap;
      horizontal pair  box vertical overlap >= 30 % of the smaller height, gap < 3 heights: columns between the
                       boxes (at least the one column at the midpoint), over the rows of both cores.
    Cells inside any core are zeroed by the caller (corridors are background only)."""
    s = GEOM["in_scale"] / OUT_STRIDE
    h, w = int(np.ceil(H * s)), int(np.ceil(W * s))
    S = np.zeros((h, w), np.float32)
    cf = GEOM["core_frac"]
    core = []
    for l in lines:
        c, hh = (l["top"] + l["bottom"]) / 2, l["bottom"] - l["top"]
        core.append((c - cf * hh / 2, c + cf * hh / 2))
    for i, a in enumerate(lines):
        for j in range(i + 1, len(lines)):
            b = lines[j]
            wgt = cross_mult if a.get("mode") != b.get("mode") else 1.0
            ha, hb = a["bottom"] - a["top"], b["bottom"] - b["top"]
            hov = min(a["right"], b["right"]) - max(a["left"], b["left"])
            dy = abs((a["top"] + a["bottom"]) / 2 - (b["top"] + b["bottom"]) / 2)
            vov = min(a["bottom"], b["bottom"]) - max(a["top"], b["top"])
            if hov > 0 and dy < (ha + hb):              # vertical neighbours
                (u0, u1), (l0, l1) = sorted((core[i], core[j]))
                r0, r1 = int(np.ceil(u1 * s)), int(np.floor(l0 * s))
                c0, c1 = int(np.floor(max(a["left"], b["left"]) * s)), int(np.ceil(min(a["right"], b["right"]) * s))
                if r1 > r0:
                    S[max(0, r0):min(h, r1), max(0, c0):min(w, c1)] = np.maximum(S[max(0, r0):min(h, r1), max(0, c0):min(w, c1)], wgt)
            elif vov >= 0.3 * min(ha, hb):                  # horizontal neighbours (same y)
                lf, rt = (a, b) if a["left"] <= b["left"] else (b, a)
                gap = rt["left"] - lf["right"]
                if -0.5 * min(ha, hb) < gap < 3 * max(ha, hb):
                    if gap > 0:
                        c0, c1 = int(np.ceil(lf["right"] * s)), int(np.floor(rt["left"] * s))
                    else:
                        c0 = c1 = -1
                    if c1 <= c0:                             # narrow gap: the column at the midpoint
                        c0 = int(np.floor((lf["right"] + rt["left"]) / 2 * s)); c1 = c0 + 1
                    r0 = int(np.floor(min(core[i][0], core[j][0]) * s)); r1 = int(np.ceil(max(core[i][1], core[j][1]) * s))
                    S[max(0, r0):min(h, r1), max(0, c0):min(w, c1)] = np.maximum(S[max(0, r0):min(h, r1), max(0, c0):min(w, c1)], wgt)
    return S


MERGE = {"gap_h": None}      # fragment merging: horizontal gap limit in median line heights; None = off


def merge_fragments(boxes, gap_h):
    """Join boxes that overlap vertically (>= 50 % of the smaller height) and are separated horizontally by less than
    gap_h x the median box height (word gaps), repeatedly."""
    if not boxes or not gap_h:
        return boxes
    medh = float(np.median([b["bottom"] - b["top"] for b in boxes]))
    bs = [dict(b) for b in boxes]
    changed = True
    while changed:
        changed = False
        bs.sort(key=lambda b: b["left"])
        for i in range(len(bs)):
            for j in range(i + 1, len(bs)):
                a_, b_ = bs[i], bs[j]
                ov = min(a_["bottom"], b_["bottom"]) - max(a_["top"], b_["top"])
                hmin = min(a_["bottom"] - a_["top"], b_["bottom"] - b_["top"])
                gap = b_["left"] - a_["right"]
                if ov >= 0.5 * hmin and gap < gap_h * medh:
                    bs[i] = {"top": min(a_["top"], b_["top"]), "bottom": max(a_["bottom"], b_["bottom"]),
                             "left": min(a_["left"], b_["left"]), "right": max(a_["right"], b_["right"])}
                    del bs[j]
                    changed = True
                    break
            if changed:
                break
    return sorted(bs, key=lambda b: ((b["top"] + b["bottom"]) / 2, b["left"]))


def decode(prob, H, W, thr=0.5, min_cells=3, split_ratio=None):
    if prob.ndim == 2 and MERGE["gap_h"]:
        return merge_fragments(_decode1(prob, H, W, thr, min_cells, split_ratio), MERGE["gap_h"])
    if prob.ndim == 3:                                  # region-aware: decode every channel separately, then merge
        out = []
        for c in range(prob.shape[0]):
            out += [dict(b, region=c) for b in decode(prob[c], H, W, thr, min_cells, split_ratio)]
        return sorted(out, key=lambda b: ((b["top"] + b["bottom"]) / 2, b["left"]))
    return _decode1(prob, H, W, thr, min_cells, split_ratio)


def _decode1(prob, H, W, thr=0.5, min_cells=3, split_ratio=None):
    """Core probability (h, w) -> boxes in original pixels sorted top-to-bottom: dicts top/bottom/left/right.
    split_ratio (selected on dev_document): a component taller than split_ratio x the paragraph's median
    component height is split into round(height / median) lines at the minima of its row-wise probability profile
    (vertically merged neighbouring cores)."""
    from scipy import ndimage
    s = GEOM["in_scale"] / OUT_STRIDE
    lab, n = ndimage.label(prob > thr)
    comps = []
    for k, sl in enumerate(ndimage.find_objects(lab), start=1):
        if sl is None or (lab[sl] == k).sum() < min_cells:
            continue
        comps.append((sl[0].start, sl[0].stop, sl[1].start, sl[1].stop, k))
    if split_ratio and comps:
        med = float(np.median([r1 - r0 for r0, r1, _, _, _ in comps]))
        out = []
        for r0, r1, c0, c1, k in comps:
            span = r1 - r0
            n_l = int(round(span / max(1.0, med)))
            if span > split_ratio * med and n_l >= 2:
                prof = (prob[r0:r1, c0:c1] * (lab[r0:r1, c0:c1] == k)).sum(1)
                cuts = []
                for q in range(1, n_l):                    # minimum near each expected boundary
                    centre = int(round(q * span / n_l))
                    lo, hi = max(1, centre - int(med // 2) - 1), min(span - 1, centre + int(med // 2) + 1)
                    cuts.append(lo + int(np.argmin(prof[lo:hi])) if hi > lo else centre)
                edges = [0] + sorted(set(cuts)) + [span]
                for e0, e1 in zip(edges, edges[1:]):
                    if e1 > e0:
                        out.append((r0 + e0, r0 + e1, c0, c1, k))
            else:
                out.append((r0, r1, c0, c1, k))
        comps = out
    boxes = []
    for r0, r1, c0, c1, _ in comps:
        R0, R1, C0, C1 = r0 / s, r1 / s, c0 / s, c1 / s
        c, hh = (R0 + R1) / 2, (R1 - R0) / GEOM["core_frac"]
        boxes.append({"top": max(0, int(round(c - hh / 2))), "bottom": min(H, int(round(c + hh / 2))),
                      "left": max(0, int(round(C0))), "right": min(W, int(round(C1)))})
    return sorted(boxes, key=lambda b: ((b["top"] + b["bottom"]) / 2, b["left"]))
