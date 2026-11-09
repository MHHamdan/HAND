"""Level-specific synthetic documents, arXiv v1 Eq. 22 (X_l^syn = G_l(z; theta_l)) and Alg. 1 l.9-10
("PrepareDataset(l, X_l^syn): combine real and synthetic").

  line         SyntheticLineGenerator (pinned 103-font manifest, slant / stroke / connectivity)
  paragraph    the line boxes of a real READ 2016 *training* paragraph, each refilled with a different
               READ training line rendered by the line generator and fitted to the box
  single_page  the region / line boxes of a real *training* page, same refill; the label is the real
               page's token stream with every line text substituted in place, so layout tokens and their
               order are exactly those of a real page
  double/triple concatenation of 2 / 3 synthetic single pages, as the real sets are built
Background: flat paper tone sampled from the real image's median colour with mild noise. Text, geometry and
token structure come only from the training split. All tone/noise parameters are ASSUMPTION.
"""
import random
import re

import numpy as np
from PIL import Image

TOKENS = "ⓟⓝⓢⓐⓑⓅⓃⓈⒶⒷ"
_SPLIT = re.compile(f"([{TOKENS}\\n])")


def _paper(h, w, ref_rgb, rng):
    base = np.clip(np.array(ref_rgb, np.float32) + np.array([rng.uniform(-12, 12) for _ in range(3)], np.float32), 150, 255)
    noise = np.random.default_rng(rng.randrange(1 << 31)).normal(0, 4, (h, w, 1)).astype(np.float32)
    return np.clip(base[None, None, :] + noise, 0, 255).astype(np.uint8)


def _fit(line_rgb, box_w, box_h):
    """Scale a rendered line to the box height; squeeze horizontally if wider than the box."""
    h, w = line_rgb.shape[:2]
    nh = max(4, int(box_h))
    nw = max(4, int(round(w * nh / h)))
    if nw > box_w:
        nw = max(4, int(box_w))
    return np.array(Image.fromarray(line_rgb).resize((nw, nh), Image.BILINEAR))


def _blend(canvas, patch, top, left):
    """Darken-blend a rendered line (light background) onto the paper."""
    h, w = patch.shape[:2]
    top, left = max(0, top), max(0, left)
    h, w = min(h, canvas.shape[0] - top), min(w, canvas.shape[1] - left)
    if h <= 0 or w <= 0:
        return
    region = canvas[top:top + h, left:left + w].astype(np.float32)
    gray = patch[:h, :w].astype(np.float32).mean(axis=2, keepdims=True)
    bg, dark = float(np.median(gray)), float(gray.min())
    alpha = ((bg - gray) / max(bg - dark, 1.0)).clip(0, 1)                     # 0 = patch paper, 1 = ink
    canvas[top:top + h, left:left + w] = (region * (1 - alpha) + dark * alpha).astype(np.uint8)


class SyntheticDocumentGenerator:
    def __init__(self, line_gen, train_lines, page_labels, paragraph_labels, ref_colours, seed=0):
        """page_labels: list of single-page ground-truth dicts (text, pages[0].paragraphs with line boxes);
        paragraph_labels: list of paragraph dicts (text, lines with boxes); ref_colours: list of RGB medians."""
        self.lines, self.texts = line_gen, [t for t in train_lines if t.strip()]
        self.pages, self.paragraphs, self.colours = page_labels, paragraph_labels, ref_colours
        self.rng = random.Random(seed)
        self.by_len = {}
        for t in self.texts:
            self.by_len.setdefault(len(t), []).append(t)

    def _text_like(self, original):
        """A training line of similar length (within +-30 %), so it fits the original box without squeezing."""
        n = len(original)
        cands = [t for k in range(max(1, int(n * 0.7)), int(n * 1.3) + 2) for t in self.by_len.get(k, ())]
        return self.rng.choice(cands or self.texts)

    def _render_line(self, text):
        self.lines.rng = self.rng
        return self.lines.render(text)

    def _number(self):
        return str(self.rng.randint(1, 999))

    def paragraph(self):
        g = self.rng.choice(self.paragraphs)
        boxes = g["lines"]
        k = getattr(self, "max_lines", None)                  # line-count curriculum
        if k and len(boxes) > k:
            s = self.rng.randrange(len(boxes) - k + 1)
            off = boxes[s]["top"]
            boxes = [dict(b, top=b["top"] - off, bottom=b["bottom"] - off) for b in boxes[s:s + k]]
        H = max(b["bottom"] for b in boxes) + self.rng.randint(4, 20)
        W = max(b["right"] for b in boxes) + self.rng.randint(4, 20)
        canvas = _paper(H, W, self.rng.choice(self.colours), self.rng)
        new = []
        for b in boxes:
            t = self._text_like(b["text"])
            new.append(t)
            _blend(canvas, _fit(self._render_line(t), b["right"] - b["left"], b["bottom"] - b["top"]), b["top"], b["left"])
        return canvas, "\n".join(new)

    def single_page(self):
        g = self.rng.choice(self.pages)
        page = g["pages"][0]
        pool = {}
        for p in page["paragraphs"]:
            for ln in p["lines"]:
                pool.setdefault(ln["text"], []).append((p["mode"], ln))
        H = max(ln["bottom"] for p in page["paragraphs"] for ln in p["lines"]) + self.rng.randint(40, 120)
        W = page.get("page_width") or (max(ln["right"] for p in page["paragraphs"] for ln in p["lines"]) + 60)
        canvas = _paper(H, W, self.rng.choice(self.colours), self.rng)
        out = []
        for piece in _SPLIT.split(g["text"]):
            if piece == "" or (len(piece) == 1 and (piece in TOKENS or piece == "\n")):
                out.append(piece)
                continue
            mode, ln = pool[piece].pop(0)
            t = self._number() if mode == "page_number" else self._text_like(piece)
            out.append(t)
            _blend(canvas, _fit(self._render_line(t), ln["right"] - ln["left"], ln["bottom"] - ln["top"]),
                   ln["top"], ln["left"])
        return canvas, "".join(out)

    def multi_page(self, n):
        pages = [self.single_page() for _ in range(n)]
        h = max(p[0].shape[0] for p in pages)
        ims = [np.pad(p[0], ((0, h - p[0].shape[0]), (0, 0), (0, 0)), mode="edge") for p in pages]
        return np.concatenate(ims, axis=1), "".join(p[1] for p in pages)

    def sample(self, level):
        if level == "line":
            self.lines.rng = self.rng
            return self.lines.sample()
        if level == "paragraph":
            return self.paragraph()
        if level == "single_page":
            return self.single_page()
        return self.multi_page({"double_page": 2, "triple_page": 3}[level])
