"""Synthetic full pages for localiser training (training only).

New pages are composed from REAL page_train material only (the 315 page_train pages; never page_dev, validation or
test):
  * line ink layers: every page_train GT line box is cut from its page and turned into a transmittance layer
    t = crop / paper (paper = grey closing of the page, i.e. the page with the handwriting removed), t in [0, 1];
    ink components that never reach the central band of the box (ascenders / descenders of the neighbouring lines that
    fall inside the GT box) are removed, so the layer carries the ink of its own line only;
  * paper backgrounds: the same closings (paper tone, stains, scan borders and book edges of real pages) plus Gaussian
    grain, optionally with a faint mirrored copy of a page's ink (bleed-through, unlabelled as in the real data); lines
    are placed inside the text area (GT line extents) of the background's own page, never on the book edge.
Layout is randomised: number of lines, line pitch (including tight pitch where boxes overlap their neighbours by up to
~40 % of the height, the merge failure; page_train pitch / height p5 0.66, p50 0.86), paragraph breaks, first-line
indentation, short paragraph-final lines, a marginal annotation column beside the body text at a random (sometimes
touching) gap, a page number, small per-line rotation, page and line scale jitter, per-line ink strength.

Each line's box is the pasted GT box (rotated rectangle -> axis-aligned bounds, clipped to the page), i.e. the same box convention as the
real labels, so `model.core_target` / `model.separation_target` (separation corridors; "mode" drives the cross-region weight)
apply unchanged. `SyntheticPages.sample(rng)` returns an item {"image": PIL "L", "lines": [{top, bottom, left, right,
mode}], "name"} that `train.augment` accepts in place of a real page item.
"""
import math

import numpy as np
from PIL import Image
from scipy import ndimage

CLOSE = 9            # grey closing size on the half-resolution page (~18 px at 150 dpi; strokes are 3-8 px wide)
INK_T = 0.78         # transmittance below which a pixel counts as ink when selecting a line's own components
BAND = (0.3, 0.7)    # central band of the GT box (fraction of its height) an own ink component must reach


def paper_of(grey):
    """Grey page (uint8, H x W) -> paper estimate (float32, same size): closing at half resolution, smoothed."""
    h, w = grey.shape
    s = grey[::2, ::2]
    c = ndimage.grey_closing(s, size=(CLOSE, CLOSE)).astype(np.float32)
    c = ndimage.uniform_filter(c, 5)
    c = np.asarray(Image.fromarray(c).resize((w, h), Image.BILINEAR), np.float32)
    return np.maximum(c, grey.astype(np.float32))           # paper is never darker than the page itself


def ink_layer(grey, paper, box):
    """Transmittance layer (float32 in [0, 1], 1 = no ink) of one GT line box, own ink components only."""
    t, b, l, r = box["top"], box["bottom"], box["left"], box["right"]
    g = grey[t:b, l:r].astype(np.float32)
    p = np.maximum(paper[t:b, l:r], 1.0)
    tr = np.clip(g / p, 0, 1)
    h = tr.shape[0]
    ink = tr < INK_T
    lab, n = ndimage.label(ink, structure=np.ones((3, 3)))
    if n:
        b0, b1 = int(BAND[0] * h), max(int(BAND[0] * h) + 1, int(math.ceil(BAND[1] * h)))
        keep = np.zeros(n + 1, bool)
        keep[np.unique(lab[b0:b1])] = True
        keep[0] = False
        own = ndimage.binary_dilation(keep[lab], iterations=2)
    else:
        own = np.zeros_like(ink)
    return np.where(own, tr, 1.0).astype(np.float32)


class SyntheticPages:
    """Bank of page_train line ink layers + paper backgrounds; `sample(rng)` composes one synthetic page."""

    def __init__(self, items=None, max_pages=None, verbose=True):
        if items is None:
            from hand_paper_v1.localizer.pages import page_items
            items = page_items("page_train")
        from hand_paper_v1.localizer.pages import page_items as _pi
        names = {it["name"] for it in items}
        assert not names & {it["name"] for it in _pi("page_dev")}, "synthetic bank must not use page_dev pages"   # leakage guard
        assert all("/train/" in it["image"] for it in items), "synthetic bank uses TRAIN pages only"
        items = items[:max_pages] if max_pages else items
        self.bg, self.bleed, self.area = [], [], []
        self.lines = {"body": [], "annotation": [], "page_number": []}
        for k, it in enumerate(items):
            grey = np.asarray(Image.open(it["image"]).convert("L"))
            paper = paper_of(grey)
            H, W = grey.shape
            self.bg.append(np.clip(paper, 0, 255).astype(np.uint8))
            self.bleed.append(np.clip(grey[::2, ::2] / np.maximum(paper[::2, ::2], 1) * 255, 0, 255).astype(np.uint8))
            ls = it["lines"]
            self.area.append((max(0, min(l["left"] for l in ls) - 20), min(W, max(l["right"] for l in ls) + 20),
                              max(0, min(l["top"] for l in ls) - 10), min(H, max(l["bottom"] for l in ls) + 10)))
            for l in ls:
                if l["bottom"] - l["top"] < 8 or l["right"] - l["left"] < 8:
                    continue
                lay = ink_layer(grey, paper, l)
                self.lines[l.get("mode", "body")].append(np.round(lay * 255).astype(np.uint8))
            if verbose and (k + 1) % 50 == 0:
                print(f"synthetic bank: {k + 1}/{len(items)} pages", flush=True)
        self.widths = {m: np.array([x.shape[1] for x in v]) for m, v in self.lines.items()}
        self.heights = {m: np.array([x.shape[0] for x in v]) for m, v in self.lines.items()}
        if verbose:
            print("synthetic bank:", {m: len(v) for m, v in self.lines.items()}, flush=True)

    # ------------------------------------------------------------------ composition helpers
    def _pick(self, rng, mode, max_w, scale, short=False):
        """Random layer of `mode` whose scaled width fits max_w (short: at most half of max_w); falls back to
        truncating a random layer at a column of low ink."""
        ws = self.widths[mode] * scale
        lim = 0.5 * max_w if short else max_w
        ok = np.flatnonzero((ws <= lim) & (ws >= min(lim, 0.08 * max_w)))
        if len(ok):
            return self.lines[mode][int(ok[rng.randrange(len(ok))])].astype(np.float32) / 255
        lay = self.lines[mode][rng.randrange(len(self.lines[mode]))].astype(np.float32) / 255
        cut = max(8, int(lim / scale))
        prof = (1 - lay[:, :cut]).sum(0)
        lo = int(0.7 * cut)
        cut = lo + int(np.argmin(prof[lo:cut])) if cut - lo > 1 else cut       # cut in a gap if possible
        return lay[:, :max(8, cut)]

    @staticmethod
    def _transform(lay, scale, angle):
        h, w = lay.shape
        h2, w2 = max(4, int(round(h * scale))), max(4, int(round(w * scale)))
        im = Image.fromarray(lay).resize((w2, h2), Image.BILINEAR)
        if angle:
            im = im.rotate(angle, Image.BILINEAR, expand=True, fillcolor=1.0)
        return np.asarray(im, np.float32)

    @staticmethod
    def _paste(page, lay, top, left, gamma):
        H, W = page.shape
        h, w = lay.shape
        t0, l0 = max(0, top), max(0, left)
        t1, l1 = min(H, top + h), min(W, left + w)
        if t1 <= t0 or l1 <= l0:
            return None
        page[t0:t1, l0:l1] *= np.clip(lay[t0 - top:t1 - top, l0 - left:l1 - left], 0, 1) ** gamma
        return {"top": t0, "bottom": t1, "left": l0, "right": l1}

    # ------------------------------------------------------------------ one page
    def sample(self, rng):
        """rng: random.Random. -> {"image": PIL L, "lines": [...], "name": "synthetic"}"""
        k = rng.randrange(len(self.bg))
        page = self.bg[k].astype(np.float32)
        H, W = page.shape
        if rng.random() < 0.5:                                      # faint mirrored bleed-through of another page
            j = rng.randrange(len(self.bleed))
            b = np.asarray(Image.fromarray(self.bleed[j][:, ::-1]).resize((W, H), Image.BILINEAR), np.float32) / 255
            page *= 1 - rng.uniform(0.05, 0.25) * (1 - b)
        x0, x1, y0, y1 = self.area[k]
        if x1 - x0 < 300 or y1 - y0 < 300:
            x0, x1, y0, y1 = int(0.05 * W), int(0.95 * W), int(0.04 * H), int(0.96 * H)
        aw = x1 - x0
        s_page = rng.uniform(0.85, 1.15)
        rot = lambda: rng.uniform(-0.6, 0.6) if rng.random() < 0.5 else 0.0
        ink = lambda: rng.uniform(0.6, 1.3)
        lines = []

        def put(lay, top, left, mode, s, short=False, angle=0.0):
            lay2 = self._transform(lay, s, angle)
            box = self._paste(page, lay2, int(round(top)), int(round(left)), ink())
            if box and box["bottom"] - box["top"] >= 8 and box["right"] - box["left"] >= 8:
                lines.append(dict(box, mode=mode))
                return box
            return None

        # page number
        y = y0
        if rng.random() < 0.85 and self.lines["page_number"]:
            s = s_page * rng.uniform(0.9, 1.1)
            lay = self._pick(rng, "page_number", 0.3 * aw, s)
            w = lay.shape[1] * s
            pos = rng.random()
            left = x1 - w - rng.uniform(0, 0.1 * aw) if pos < 0.6 else x0 + rng.uniform(0, 0.1 * aw) if pos < 0.8 else (x0 + x1 - w) / 2
            box = put(lay, y + rng.uniform(0, 30), left, "page_number", s)
            if box:
                y = box["bottom"] + rng.uniform(-0.2, 1.5) * (box["bottom"] - box["top"])
        # columns
        has_annot = rng.random() < 0.65 and self.lines["annotation"]
        if has_annot:
            wa = rng.uniform(0.14, 0.3) * aw
            bx0 = x0 + wa + rng.uniform(0.0, 0.06) * aw
        else:
            bx0 = x0 + rng.uniform(0, 0.15) * aw
        bx1 = x1 - rng.uniform(0, 0.05) * aw
        cw = bx1 - bx0
        rho = rng.uniform(0.62, 1.05)                               # base pitch / height (tight -> overlapping boxes)
        body = []
        prev_c, prev_h = None, None
        while True:
            n_par = rng.randint(1, 9)
            indent_first = rng.uniform(0.03, 0.15) * cw if rng.random() < 0.5 else 0.0
            for q in range(n_par):
                s = s_page * rng.uniform(0.95, 1.05)
                indent = indent_first if q == 0 else rng.uniform(0, 0.02) * cw
                short = q == n_par - 1 and n_par > 1 and rng.random() < 0.5
                lay = self._pick(rng, "body", cw - indent, s, short)
                h = lay.shape[0] * s
                if prev_c is None:
                    c = y + h / 2
                else:
                    gap_par = rng.uniform(0.2, 1.0) * h if q == 0 and rng.random() < 0.6 else 0.0
                    c = prev_c + (rho + rng.uniform(-0.06, 0.06)) * (h + prev_h) / 2 + gap_par
                if c + h / 2 > y1:
                    break
                box = put(lay, c - h / 2, bx0 + indent, "body", s, short, rot())
                if box:
                    body.append(box)
                prev_c, prev_h = c, h
            else:
                continue
            break
        # marginal annotations beside the body, anchored at body lines
        if has_annot and body:
            n_a = rng.randint(1, min(6, len(body)))
            anchors = sorted(rng.sample(range(len(body)), n_a))
            last_bottom = -1e9
            for i in anchors:
                n_stack = 1 if rng.random() < 0.6 else rng.randint(2, 4)
                top = body[i]["top"] + rng.uniform(-0.3, 0.3) * (body[i]["bottom"] - body[i]["top"])
                for _ in range(n_stack):
                    s = s_page * rng.uniform(0.9, 1.05)
                    lay = self._pick(rng, "annotation", wa, s)
                    h, w = lay.shape[0] * s, lay.shape[1] * s
                    top = max(top, last_bottom - rng.uniform(0.0, 0.35) * h)
                    if top + h > y1:
                        break
                    gap = rng.uniform(-0.1, 0.8) * h                # can touch / overlap the body box (cross-region merge)
                    left = bx0 - gap - w if rng.random() < 0.7 else x0 + rng.uniform(0, 0.05) * aw
                    box = put(lay, top, max(0, left), "annotation", s, angle=rot())
                    if not box:
                        break
                    last_bottom = box["bottom"]
                    top = box["top"] + (rho + rng.uniform(-0.05, 0.1)) * (box["bottom"] - box["top"])
        if rng.random() < 0.7:                                      # paper grain (the closing is smooth)
            page += np.random.default_rng(rng.randrange(1 << 30)).normal(0, rng.uniform(1.0, 5.0), page.shape).astype(np.float32)
        img = Image.fromarray(np.clip(page, 0, 255).astype(np.uint8), "L")
        lines.sort(key=lambda b: ((b["top"] + b["bottom"]) / 2, b["left"]))
        return {"image": img, "lines": lines, "name": "synthetic"}


if __name__ == "__main__":                                  # preview: python -m hand_paper_v1.localizer.synthetic_pages OUT_DIR N
    import os
    import random
    import sys
    from PIL import ImageDraw
    out, n = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 6
    os.makedirs(out, exist_ok=True)
    gen = SyntheticPages(max_pages=40)
    rng = random.Random(0)
    for i in range(n):
        it = gen.sample(rng)
        im = it["image"].convert("RGB")
        d = ImageDraw.Draw(im)
        col = {"body": (255, 0, 0), "annotation": (0, 160, 0), "page_number": (0, 0, 255)}
        for l in it["lines"]:
            d.rectangle([l["left"], l["top"], l["right"], l["bottom"]], outline=col[l["mode"]], width=2)
        im.save(os.path.join(out, f"synth_{i}.jpg"), quality=85)
        print(i, len(it["lines"]))
