"""Deterministic per-image photometric normalisation (not in arXiv v1). Every statistic is
computed from the current image only; the percentiles (3 / 90, darkest 3 %, brightest 10 %) are fixed definitions
and are never tuned on the official validation split. Input and output: uint8 RGB (H, W, 3); the output is mapped back to 0-255 so the
existing mean/std normalisation applies unchanged.

  pn_a  grey (luminance) + robust stretch: x = clip((Y - p3) / (p90 - p3), 0, 1), replicated to 3 channels
  pn_b  the same robust stretch per RGB channel (colour kept)
  pn_c  paper / ink: ink = mean RGB of the darkest 3 % pixels (by luminance), paper = mean RGB of the brightest
        10 %; each channel mapped so ink -> 0 and paper -> 1 (canonical black-on-white, chroma removed)
"""
import numpy as np

EPS = 8.0                     # minimum dark-light range in grey levels (flat images are left nearly unchanged)
LUMA = np.array([0.299, 0.587, 0.114], np.float32)


def _stretch(x, lo, hi):
    return np.clip((x - lo) / np.maximum(hi - lo, EPS), 0.0, 1.0)


def pn_a(img):
    y = img.astype(np.float32) @ LUMA
    lo, hi = np.percentile(y, 3), np.percentile(y, 90)
    g = (_stretch(y, lo, hi) * 255.0).astype(np.uint8)
    return np.repeat(g[:, :, None], 3, axis=2)


def pn_b(img):
    x = img.astype(np.float32)
    flat = x.reshape(-1, 3)
    lo, hi = np.percentile(flat, 3, axis=0), np.percentile(flat, 90, axis=0)
    return (_stretch(x, lo, hi) * 255.0).astype(np.uint8)


def pn_c(img):
    x = img.astype(np.float32)
    flat = x.reshape(-1, 3)
    y = flat @ LUMA
    ink = flat[y <= np.percentile(y, 3)].mean(0)
    paper = flat[y >= np.percentile(y, 90)].mean(0)
    return (_stretch(x, ink, paper) * 255.0).astype(np.uint8)


TRANSFORMS = {"pn_a": pn_a, "pn_b": pn_b, "pn_c": pn_c}


def apply(img, name):
    return img if not name else TRANSFORMS[name](img)
