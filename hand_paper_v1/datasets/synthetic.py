"""Synthetic printed lines for CTC pre-training, arXiv v1 Eq. 22: X^syn = G_l(z; theta_l).

v1: "G_l generates level-specific handwriting variations using 103 diverse historical fonts. The generator
reproduces authentic variations in slant, stroke width, and connectivity patterns". Implemented
variations, and only these (A-33): font (from a frozen font manifest), slant (horizontal shear),
stroke width (PIL stroke), connectivity (inter-character spacing, negative = touching glyphs), plus font
size and ink/background tone as in DAN's printed-line synthesis. Text: READ 2016 *training* lines.
All parameters below are ASSUMPTION ranges; they are recorded in every run's provenance.

 (Arabic, KHATT): a line containing Arabic letters is rendered by `render_rtl` (R0 only): the text is shaped
with libraqm (contextual joining forms, lam-alef ligatures, marks) piece by piece, where a piece is a
part-of-Arabic-word (PAW: letters up to and including one that does not join to the left), a Latin / digit run (drawn
left to right), a punctuation mark or a space; pieces are placed right to left, and the R0 `spacing` (connectivity)
is applied between pieces, so it never breaks a joined letter pair. The label stays the logical-order Unicode text.
Lines without Arabic letters take exactly the previous code path (no extra RNG draw).
"""
import json
import os
import random
import re
import unicodedata

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from hand_paper_v1.training.provenance import ROOT, sha256_file

PALETTE = os.path.join(ROOT, "experiments", "arxiv_v1_reconstruction", "fonts", "read_train_palette.json")
# Renderer variants (audit/SYNTHETIC_REAL_GAP.md; every range from READ *training* lines). Fonts, texts and
# labels are identical in all variants.
# R0 frozen renderer: grey ink on grey paper, symmetric slant (the reconstruction default)
# R1 R0 geometry + photometry: paper / ink colour of a random training line (ink lightened towards the paper
# by t ~ U(0, 0.5)), alpha-composited, Gaussian blur sigma ~ U(0.3, 0.8) px, pixel noise sd 3
# R2 R1 + geometry: right-lean slant ~ U(0, 0.9), word spaces scaled by U(0.4, 0.8), baseline random walk
# (step sd 0.5 px, clipped to +-0.06 text height), crop to the ink rows + U(0, 3) px vertical pad,
# horizontal stretch ~ U(1.2, 2.0)
STYLES = {"R0": {}, "R1": {"t_light": (0.0, 0.5), "blur": (0.3, 0.8), "noise": 3.0},
          "R2": {"t_light": (0.0, 0.5), "blur": (0.3, 0.8), "noise": 3.0, "slant": (0.0, 0.9),
                 "space_scale": (0.4, 0.8), "baseline_step": 0.5, "baseline_max": 0.06, "vpad": (0, 3),
                 "x_stretch": (1.2, 2.0)},
          # R3 (W3-B; audit/.md §5.1 setting G2; fonts, texts and labels
          # unchanged): small font, horizontal stretch with stroke thinning, right-lean slant N(29°, 9°), baseline
          # walk, two unlabelled neighbour lines, real-crop framing, palette ink lightening, scanner blur, paper
          # texture and bleed-through. Classification: (not a blind v1
          # reconstruction choice): the t_light upper bound 0.35 was informed by validation statistics (audit §5.3)
          "R3": {"font_size": (20, 32), "stroke": 1, "spacing": (-2, 1), "space_scale": (0.5, 0.9),
                 "x_stretch": (1.6, 2.3), "slant_deg": (29.0, 9.0, 0.0, 45.0), "baseline_step_xh": 0.08,
                 "baseline_max_xh": 0.25, "neighbour_xh": (2.7, 3.4), "crop_xh": (3.8, 5.6),
                 "band_centre": (0.50, 0.64), "lpad": (0, 2), "rpad": (0, 28), "t_light": (0.0, 0.35),
                 "blur": (0.6, 1.2), "texture_sigma": (4, 16), "texture_amp": (6, 12), "bleed": (0.05, 0.15),
                 "noise": 3.0, "max_width": 768}}

DEFAULT_RANGES = {"font_size": (28, 44), "slant": (-0.35, 0.35), "stroke": (0, 1), "spacing": (-2, 3),
                  "ink": (0, 70), "paper": (200, 255), "pad": (4, 12)}


def clusters(text):
    """Base character + following combining marks (READ uses U+0304 / U+0308) stay together."""
    out = []
    for c in text:
        if out and unicodedata.combining(c):
            out[-1] += c
        else:
            out.append(c)
    return out


_ARABIC = re.compile("[\u0600-\u06FF]")
_ARABIC_LETTER = re.compile("[\u0620-\u064A\u066E-\u06D3\u06D5\u0640]")
# Arabic letters that join only to the right (or not at all): a PAW ends after them
_NO_LEFT_JOIN = set("\u0621\u0622\u0623\u0624\u0625\u0627\u0629\u062F\u0630\u0631\u0632\u0648\u0649\u0671\u0672"
                    "\u0673\u0675\u0676\u0677\u0688\u0689\u068A\u068B\u068C\u068D\u068E\u068F\u0690\u0691"
                    "\u0692\u0693\u0694\u0695\u0696\u0697\u0698\u0699\u06C0\u06C3\u06C4\u06C5\u06C6\u06C7"
                    "\u06C8\u06C9\u06CA\u06CB\u06CD\u06CF\u06D2\u06D3\u06D5")
_LTR_RUN = re.compile("[0-9A-Za-z]")


def rtl_pieces(text):
    """Logical-order pieces of a right-to-left line: [(string, direction)]. Marks (category Mn) stay with the
    preceding piece; a PAW ends after a non-left-joining letter; Latin letters / digits form left-to-right runs."""
    out = []
    for c in text:
        if out and unicodedata.category(c) == "Mn":
            out[-1][0] += c
            continue
        if _ARABIC_LETTER.match(c):
            prev = out[-1] if out else None
            if prev and prev[2] == "paw" and not prev[3]:
                prev[0] += c
                prev[3] = c in _NO_LEFT_JOIN
            else:
                out.append([c, "rtl", "paw", c in _NO_LEFT_JOIN])
        elif _LTR_RUN.match(c):
            if out and out[-1][2] == "ltr":
                out[-1][0] += c
            else:
                out.append([c, "ltr", "ltr", True])
        else:
            out.append([c, "rtl", "other", True])
    return [(p[0], p[1]) for p in out]


class SyntheticLineGenerator:
    def __init__(self, font_manifest, texts, ranges=None, seed=0, style="R0"):
        m = json.load(open(font_manifest))
        if "source" in m:     # frozen Google Fonts reconstruction: paths relative to the pinned snapshot
            root = os.environ.get("HAND_GOOGLE_FONTS", os.path.expanduser("~/fonts_snapshots/google-fonts-8e770576"))
            self.fonts = [os.path.join(root, f["path"]) for f in m["fonts"]]
            self.stroke_max = {p: f.get("stroke_max", 1) for p, f in zip(self.fonts, m["fonts"])}
            for f, path in zip(m["fonts"], self.fonts):
                if sha256_file(path) != f["sha256"]:
                    raise ValueError(f"font differs from the frozen manifest: {path}")
        else:
            self.fonts = [os.path.join(ROOT, f) for f in m["eligible"]]
            self.stroke_max = {}
        self.manifest_sha256 = sha256_file(font_manifest)
        self.texts = [t for t in texts if t.strip()]
        self.r = dict(DEFAULT_RANGES, **(ranges or {}))
        self.rng = random.Random(seed)
        self._cache = {}
        self.style, self.s = style, STYLES[style]
        self.palette = json.load(open(PALETTE))["pairs"] if style != "R0" else None

    def _font(self, path, size):
        key = (path, size)
        if key not in self._cache:
            self._cache[key] = ImageFont.truetype(path, size)
        return self._cache[key]

    def sample(self):
        text = self.rng.choice(self.texts)
        return self.render(text), text

    def render(self, text):
        if _ARABIC.search(text):                            # Arabic lines (KHATT); no effect on other corpora
            if self.style != "R0":
                raise NotImplementedError(f"right-to-left rendering is implemented for R0 only, not {self.style}")
            return self.render_rtl(text)
        if self.style == "R3":
            return self.render_r3(text)
        if self.style != "R0":
            return self.render_styled(text)
        r, g = self.r, self.rng
        path = g.choice(self.fonts)
        font = self._font(path, g.randint(*r["font_size"]))
        spacing, stroke = g.randint(*r["spacing"]), g.randint(*r["stroke"])
        stroke = min(stroke, self.stroke_max.get(path, stroke))   # never close a glyph's counters
        ink, paper = g.randint(*r["ink"]), g.randint(*r["paper"])
        glyphs = clusters(text)
        widths = [font.getlength(c) for c in glyphs]
        asc, desc = font.getmetrics()
        pad = g.randint(*r["pad"])
        w = int(sum(widths) + spacing * max(0, len(glyphs) - 1) + 2 * pad + 2 * stroke) + 1
        h = asc + desc + 2 * pad + 2 * stroke
        img = Image.new("L", (max(w, 8), h), paper)
        d = ImageDraw.Draw(img)
        x = pad + stroke
        for c, cw in zip(glyphs, widths):                   # per-glyph placement = connectivity control
            d.text((x, pad + stroke), c, font=font, fill=ink, stroke_width=stroke, stroke_fill=ink)
            x += cw + spacing
        slant = g.uniform(*r["slant"])                     # horizontal shear = slant
        extra = int(abs(slant) * h) + 1
        img = img.transform((img.width + extra, h), Image.AFFINE,
                            (1, slant, -extra if slant > 0 else 0, 0, 1, 0), fillcolor=paper)
        arr = np.array(img)
        return np.stack([arr] * 3, -1)

    def _font_raqm(self, path, size):
        key = (path, size, "raqm")
        if key not in self._cache:
            self._cache[key] = ImageFont.truetype(path, size, layout_engine=ImageFont.Layout.RAQM)
        return self._cache[key]

    def render_rtl(self, text):
        """R0 for a right-to-left (Arabic) line: same parameter draws in the same order as `render`, shaped pieces
        placed from the right edge leftwards."""
        r, g = self.r, self.rng
        path = g.choice(self.fonts)
        font = self._font_raqm(path, g.randint(*r["font_size"]))
        spacing, stroke = g.randint(*r["spacing"]), g.randint(*r["stroke"])
        stroke = min(stroke, self.stroke_max.get(path, stroke))
        ink, paper = g.randint(*r["ink"]), g.randint(*r["paper"])
        pieces = rtl_pieces(text)
        widths = [font.getlength(p, direction=d) for p, d in pieces]
        asc, desc = font.getmetrics()
        top, bottom = 0, asc + desc                          # marks may reach above the ascender / below the descender
        for p, d in pieces:
            if p.strip():
                b = font.getbbox(p, direction=d)
                top, bottom = min(top, b[1]), max(bottom, b[3])
        pad = g.randint(*r["pad"])
        w = int(sum(widths) + spacing * max(0, len(pieces) - 1) + 2 * pad + 2 * stroke) + 1
        h = int(bottom - top) + 2 * pad + 2 * stroke
        img = Image.new("L", (max(w, 8), h), paper)
        d = ImageDraw.Draw(img)
        x, y = w - pad - stroke, pad + stroke - top
        for (p, dr), pw in zip(pieces, widths):             # right to left in logical order
            x -= pw
            if p.strip():
                d.text((x, y), p, font=font, fill=ink, stroke_width=stroke, stroke_fill=ink, direction=dr)
            x -= spacing
        slant = g.uniform(*r["slant"])
        extra = int(abs(slant) * h) + 1
        img = img.transform((img.width + extra, h), Image.AFFINE,
                            (1, slant, -extra if slant > 0 else 0, 0, 1, 0), fillcolor=paper)
        arr = np.array(img)
        return np.stack([arr] * 3, -1)

    def render_styled(self, text):
        """R1 / R2. Glyphs are drawn as an ink-coverage mask, then composited in colour."""
        r, s, g = self.r, self.s, self.rng
        path = g.choice(self.fonts)
        font = self._font(path, g.randint(*r["font_size"]))
        spacing, stroke = g.randint(*r["spacing"]), g.randint(*r["stroke"])
        stroke = min(stroke, self.stroke_max.get(path, stroke))
        glyphs = clusters(text)
        widths = [font.getlength(c) for c in glyphs]
        if "space_scale" in s:
            k = g.uniform(*s["space_scale"])
            widths = [w * k if c == " " else w for c, w in zip(glyphs, widths)]
        asc, desc = font.getmetrics()
        pad = g.randint(*r["pad"])
        jit = int(np.ceil(s.get("baseline_max", 0) * (asc + desc))) + 1
        w = int(sum(widths) + spacing * max(0, len(glyphs) - 1) + 2 * pad + 2 * stroke) + 1
        h = asc + desc + 2 * pad + 2 * stroke + 2 * jit
        mask = Image.new("L", (max(w, 8), h), 0)
        d = ImageDraw.Draw(mask)
        x, y = pad + stroke, 0.0
        for c, cw in zip(glyphs, widths):
            if "baseline_step" in s:                        # baseline random walk
                lim = s["baseline_max"] * (asc + desc)
                y = float(np.clip(y + g.gauss(0, s["baseline_step"]), -lim, lim))
            d.text((x, pad + stroke + jit + round(y)), c, font=font, fill=255, stroke_width=stroke, stroke_fill=255)
            x += cw + spacing
        if "vpad" in s:                                     # crop to the ink rows, small vertical pad
            rows = np.nonzero(np.asarray(mask).max(1) > 0)[0]
            if len(rows):
                vp = g.randint(*s["vpad"])
                mask = mask.crop((0, max(0, rows[0] - vp), mask.width, min(mask.height, rows[-1] + 1 + vp)))
        if "x_stretch" in s:
            mask = mask.resize((max(8, int(mask.width * g.uniform(*s["x_stretch"]))), mask.height), Image.BILINEAR)
        slant = g.uniform(*s.get("slant", r["slant"]))
        extra = int(abs(slant) * mask.height) + 1
        mask = mask.transform((mask.width + extra, mask.height), Image.AFFINE,
                              (1, slant, -extra if slant > 0 else 0, 0, 1, 0), resample=Image.BILINEAR, fillcolor=0)
        mask = mask.filter(ImageFilter.GaussianBlur(g.uniform(*s["blur"])))
        pair = g.choice(self.palette)
        paper, ink = np.array(pair["paper"], np.float32), np.array(pair["ink"], np.float32)
        ink = ink + g.uniform(*s["t_light"]) * (paper - ink)
        a = (np.asarray(mask, np.float32) / 255.0)[:, :, None]
        noise = np.random.default_rng(g.randrange(1 << 31)).normal(0, s["noise"], a.shape).astype(np.float32)
        return np.clip(paper * (1 - a) + ink * a + noise, 0, 255).astype(np.uint8)

    def _r3_mask(self, text, font, stroke, spacing, space_k, xh):
        """One text line as an ink-coverage mask (float32, 0..1) with its baseline row; baseline random walk."""
        s, g = self.s, self.rng
        glyphs = clusters(text)
        widths = [font.getlength(c) * (space_k if c == " " else 1.0) for c in glyphs]
        asc, desc = font.getmetrics()
        jit = int(np.ceil(s["baseline_max_xh"] * xh)) + 1
        w = int(sum(widths) + spacing * max(0, len(glyphs) - 1) + 2 * stroke) + 2
        h = asc + desc + 2 * stroke + 2 * jit
        mask = Image.new("L", (max(w, 8), h), 0)
        d = ImageDraw.Draw(mask)
        x, y, lim = float(stroke), 0.0, s["baseline_max_xh"] * xh
        for c, cw in zip(glyphs, widths):
            y = float(np.clip(y + g.gauss(0, s["baseline_step_xh"] * xh), -lim, lim))
            d.text((x, stroke + jit + round(y)), c, font=font, fill=255, stroke_width=stroke, stroke_fill=255)
            x += cw + spacing
        return np.asarray(mask, np.float32) / 255.0, stroke + jit + asc

    def render_r3(self, text):
        from scipy.ndimage import gaussian_filter, grey_erosion
        s, g = self.s, self.rng
        path = g.choice(self.fonts)
        size = g.randint(*s["font_size"])
        font = self._font(path, size)
        xh = 0.45 * size + 1.9                                   # audit fit: x-height of the frozen fonts
        stroke = min(s["stroke"], self.stroke_max.get(path, s["stroke"]))
        spacing, space_k = g.randint(*s["spacing"]), g.uniform(*s["space_scale"])
        main, base = self._r3_mask(text, font, stroke, spacing, space_k, xh)
        # two unlabelled neighbour lines (other training texts, same font) above and below
        offs = [-g.uniform(*s["neighbour_xh"]) * xh, g.uniform(*s["neighbour_xh"]) * xh]
        neigh = [self._r3_mask(g.choice(self.texts), font, stroke, spacing, space_k, xh) for _ in offs]
        top = int(np.ceil(max(nb - off for (m, nb), off in zip(neigh, offs)))) + 2
        H = int(max(top - base + main.shape[0], *[top + off - nb + m.shape[0] for (m, nb), off in zip(neigh, offs)])) + 2
        W = max([main.shape[1]] + [m.shape[1] for m, _ in neigh])
        canvas = np.zeros((H, W), np.float32)
        def paste(m, y0):
            y0 = int(round(y0))
            ys, ye = max(0, y0), min(H, y0 + m.shape[0])
            if ye > ys:
                canvas[ys:ye, :m.shape[1]] = np.maximum(canvas[ys:ye, :m.shape[1]], m[ys - y0:ye - y0])
        paste(main, top - base)
        for (m, nb), off in zip(neigh, offs):
            paste(m, top + off - nb)
        # crop window around the main line's x-band (real-crop framing), computed before the stretch
        ch = g.uniform(*s["crop_xh"]) * xh
        centre = top - xh / 2.0                                  # middle of the x-band of the main line
        y0 = int(round(centre - g.uniform(*s["band_centre"]) * ch))
        y1 = y0 + int(round(ch))
        pad_top, pad_bot = max(0, -y0), max(0, y1 - H)
        canvas = np.pad(canvas, ((pad_top, pad_bot), (0, 0)))[y0 + pad_top:y1 + pad_top]
        # horizontal stretch with thinning so strokes keep ~4 px; capped so the line fits the 768-px canvas width
        cols = np.nonzero(main.max(0) > 0)[0]
        ink_w = (cols[-1] + 1) if len(cols) else main.shape[1]
        ang = float(np.clip(g.gauss(s["slant_deg"][0], s["slant_deg"][1]), s["slant_deg"][2], s["slant_deg"][3]))
        sh = float(np.tan(np.radians(ang)))
        room = s["max_width"] - s["lpad"][1] - s["rpad"][1] - sh * canvas.shape[0]   # canvas-overflow cap (§5.1)
        k = max(1.0, min(g.uniform(*s["x_stretch"]), room / max(1, ink_w)))
        img = Image.fromarray((canvas * 255).astype(np.uint8)).resize((max(8, int(canvas.shape[1] * k)), canvas.shape[0]),
                                                                      Image.BILINEAR)
        er = int(round((k - 1) * (2 + 2 * stroke))) + 1
        m = grey_erosion(np.asarray(img), size=(1, er)) if er > 1 else np.asarray(img)
        # right-lean slant, sheared about the main baseline
        hgt = m.shape[0]
        by = top - y0                                            # main baseline row in the crop
        extra = int(np.ceil(sh * hgt)) + 1
        img = Image.fromarray(m).transform((m.shape[1] + extra, hgt), Image.AFFINE,
                                           (1, sh, -sh * by, 0, 1, 0), resample=Image.BILINEAR, fillcolor=0)
        a = np.asarray(img, np.float32) / 255.0
        cols = np.nonzero(a.max(0) > 0.05)[0]                    # tight horizontal crop, then real-crop padding
        if len(cols):
            a = a[:, cols[0]:cols[-1] + 1]
        a = np.pad(a, ((0, 0), (g.randint(*s["lpad"]), g.randint(*s["rpad"]))))
        a = gaussian_filter(a, g.uniform(*s["blur"]))            # scanner softness
        # colour: training-line palette pair, ink lightened toward the paper
        pair = g.choice(self.palette)
        paper, ink = np.array(pair["paper"], np.float32), np.array(pair["ink"], np.float32)
        ink = ink + g.uniform(*s["t_light"]) * (paper - ink)
        nrng = np.random.default_rng(g.randrange(1 << 31))
        tex = gaussian_filter(nrng.normal(0, 1, a.shape), g.uniform(*s["texture_sigma"]))
        tex = tex / max(1e-6, tex.std()) * g.uniform(*s["texture_amp"])
        bm, _ = self._r3_mask(g.choice(self.texts), font, stroke, spacing, space_k, xh)   # mirrored bleed-through
        bleed = np.zeros_like(a)
        bm = bm[:, ::-1][:a.shape[0], :a.shape[1]]
        bleed[:bm.shape[0], :bm.shape[1]] = gaussian_filter(bm, 2.0)
        a = np.clip(a + g.uniform(*s["bleed"]) * bleed, 0, 1)[:, :, None]
        out = paper * (1 - a) + ink * a + tex[:, :, None] + nrng.normal(0, s["noise"], a.shape)
        return np.clip(out, 0, 255).astype(np.uint8)
