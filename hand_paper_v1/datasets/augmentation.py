"""Training-image augmentation presets. Labels are never changed.

AUG0 is DAN's aug_config(0.9, 0.1) (REPOSITORY_PRIOR, the default). AUG1/AUG2 keep DAN's
transforms and ranges, raise the per-transform probability and add a horizontal shear (handwriting slant,
the one geometric variation of the declared list that DAN's set lacks). With probability 0.9 an image is
augmented; each transform is then applied independently with its probability, in random order.
"""
import random

import numpy as np
from PIL import Image

from hand.basic.transforms import apply_data_augmentation, aug_config, line_aug_config


def _mod_config(p):
    """AUGMOD: moderate, label-preserving."""
    return {"order": "random", "proba": 0.9, "augmentations": [
        {"type": "dpi", "proba": p, "min_factor": 0.9, "max_factor": 1.2, "preserve_ratio": True},
        {"type": "rotate", "proba": p, "max_degree": 1, "keep_all": True},
        {"type": "dilation_erosion", "proba": p, "min_kernel": 1, "max_kernel": 2, "iterations": 1},
        {"type": "color_jittering", "proba": p, "factor_hue": (-0.05, 0.05), "factor_brightness": (0.95, 1.3),
         "factor_contrast": (0.7, 1.1), "factor_saturation": (0.9, 1.1)}]}


def _str_config(p):
    """AUGSTR: AUGMOD + mild elastic / blur / noise / sharpen, wider stroke range."""
    c = _mod_config(p)
    c["augmentations"][2]["max_kernel"] = 3
    c["augmentations"] += [
        {"type": "elastic_distortion", "proba": 0.1, "min_alpha": 0.2, "max_alpha": 0.5, "min_sigma": 1, "max_sigma": 10,
         "min_kernel_size": 3, "max_kernel_size": 9},
        {"type": "gaussian_blur", "proba": p, "min_kernel": 3, "max_kernel": 3, "min_sigma": 0.1, "max_sigma": 1.0},
        {"type": "gaussian_noise", "proba": p, "std": 0.1},
        {"type": "sharpen", "proba": p, "min_alpha": 0, "max_alpha": 0.5, "min_strength": 0, "max_strength": 0.5}]
    return c


SHEAR_ONE_SIDED = {"mod": (-0.10, 0.35), "str": (-0.10, 0.45)}   # handwriting slants right

#        per-transform p   max |shear| (x-offset per unit height; 0.2 ~ 11 deg, 0.35 ~ 19 deg)
LEVELS = {0: (0.10, 0.0),
          1: (0.20, 0.20),
          2: (0.35, 0.35),
          3: (0.50, 0.45)}          # stronger, for long training budgets


def shear(img, s, fill=255):
    """Shear rows horizontally by s * (distance from the bottom row); the canvas widens so no ink is cut."""
    h, w = img.shape[:2]
    extra = int(np.ceil(abs(s) * h))
    pil = Image.fromarray(img[:, :, 0] if img.shape[2] == 1 else img)
    # output (x, y) samples input (x + s*y - s*h - c0, y): bottom row fixed, top row shifted by s*h
    c0 = extra if s < 0 else 0
    fc = fill if isinstance(fill, tuple) else (fill if pil.mode == "L" else (fill,) * 3)
    out = pil.transform((w + extra, h), Image.AFFINE, (1, s, -s * h - c0, 0, 1, 0), resample=Image.BILINEAR,
                        fillcolor=fc)
    out = np.array(out)
    return out[:, :, None] if out.ndim == 2 else out


def ink_fade(img, f_b, u_g, u_r):
    """Fade ink towards the paper per channel: x' = bg + f_c (x - bg), bg = the image's per-channel median,
    f = (f_b u_r, f_b u_g, f_b). f < 1 lowers ink contrast; u_r < u_g < 1 shifts black ink towards brown."""
    x = img.astype(np.float32)
    bg = np.median(x.reshape(-1, x.shape[2]), axis=0)
    f = np.array([f_b * u_r, f_b * u_g, f_b], np.float32)[:x.shape[2]]
    return np.clip(bg + f * (x - bg), 0, 255).astype(np.uint8)


def augment(img, level, fade=None, fill="white", preset="page"):
    """fade: None or {"p": .., "f_b": [lo, hi], "u_g": [lo, hi], "u_r": [lo, hi]}, applied first.
    fill: "white" = 255 (legacy) or "paper" = the image's per-channel median colour, used by shear,
    perspective and rotation (DAN fills with a mean colour, not white)."""
    fv = 255
    if fill == "paper":
        fv = tuple(int(v) for v in np.median(img.reshape(-1, img.shape[2]), axis=0))
    if fade and img.shape[2] == 3 and random.random() < fade["p"]:
        img = ink_fade(img, random.uniform(*fade["f_b"]), random.uniform(*fade["u_g"]), random.uniform(*fade["u_r"]))
    p, s_max = LEVELS[level]
    if preset in SHEAR_ONE_SIDED:                         # mod / str presets: fixed p 0.5 per transform
        p = 0.5
        if random.random() < p:
            img = shear(img, random.uniform(*SHEAR_ONE_SIDED[preset]), fill=fv)
        cfg = (_mod_config if preset == "mod" else _str_config)(p)
    else:
        if s_max > 0 and random.random() < 0.9 * p:      # same 0.9 gate as the DAN pipeline
            img = shear(img, random.uniform(-s_max, s_max), fill=fv)
        cfg = (line_aug_config if preset == "line" else aug_config)(0.9, p)
    cfg["fill_value"] = fv
    img, _ = apply_data_augmentation(np.ascontiguousarray(img), cfg)
    return img
