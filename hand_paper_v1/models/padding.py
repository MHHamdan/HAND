"""Padding-invariant encoder (`encoder.padding_invariant`).

Batches are padded to a common (bucketed) size. Without care, padding changes every valid feature: instance
norm takes its statistics over the padded map, biases make the padded region non-zero so 3x3 convolutions
bleed it into the borders, SE and average pooling average over padding, and the sparse window indexes the
padded grid, so the same line can decode differently unpadded, bucket-padded or inside a large batch.

With the flag on, inside `valid_region(image_hw, padded_hw)`:
  * every encoder Conv2d sees its input with the padding zeroed (PadAwareConv2d),
  * every encoder InstanceNorm2d takes its statistics over valid pixels only and zeroes the padding
    (PadAwareInstanceNorm2d),
  * SE squeezes and average pools divide by valid pixels only (`masked_mean`, `avg_pool2d`), and the SE
    merge upsamples the octave low branch by an exact x2 (`upsample2_to`), not to the padded size.
The sparse window uses valid-width coordinates (HANDSparseAttention.grid_w). No parameter is added or
removed and every v1 component is unchanged: the result is the forward pass of the unpadded image.
"""
import math
from contextlib import contextmanager

import torch
import torch.nn.functional as F
from torch import nn

_CTX = {"hw": None, "padded": None}


@contextmanager
def valid_region(image_hw, padded_hw):
    prev = dict(_CTX)
    _CTX["hw"], _CTX["padded"] = [(int(h), int(w)) for h, w in image_hw], tuple(padded_hw)
    try:
        yield
    finally:
        _CTX.update(prev)


def active():
    return _CTX["hw"] is not None


def upsample2_to(low, size):
    """Exact x2 nearest upsampling cropped to `size` (index i -> i // 2 at any padding)."""
    return F.interpolate(low, scale_factor=2, mode="nearest")[..., :size[0], :size[1]]


def _halvings(full, size):
    """Number of ceil-halvings that take the padded extent `full` to `size` (stride-2 conv / ceil pooling)."""
    n = 0
    while full > size:
        full, n = math.ceil(full / 2), n + 1
    return n


def mask_like(x):
    """(B,1,h,w) valid mask for an encoder map x, or None outside a valid_region / for other batches."""
    hw, padded = _CTX["hw"], _CTX["padded"]
    if hw is None or x.dim() != 4 or x.shape[0] != len(hw):
        return None
    h, w = x.shape[-2:]
    nh, nw = _halvings(padded[0], h), _halvings(padded[1], w)
    m = torch.zeros(x.shape[0], 1, h, w, dtype=x.dtype, device=x.device)
    for i, (H, W) in enumerate(hw):
        for _ in range(nh):
            H = math.ceil(H / 2)
        for _ in range(nw):
            W = math.ceil(W / 2)
        m[i, :, :H, :W] = 1
    return m


class PadAwareConv2d(nn.Conv2d):
    def forward(self, x):
        m = mask_like(x)
        return super().forward(x if m is None else x * m)


class PadAwareInstanceNorm2d(nn.InstanceNorm2d):
    def forward(self, x):
        m = mask_like(x)
        if m is None:
            return super().forward(x)
        n = m.sum((2, 3), keepdim=True).clamp(min=1)
        mu = (x * m).sum((2, 3), keepdim=True) / n
        var = (((x - mu) * m) ** 2).sum((2, 3), keepdim=True) / n
        y = (x - mu) / torch.sqrt(var + self.eps)
        if self.affine:
            y = y * self.weight[None, :, None, None] + self.bias[None, :, None, None]
        return y * m


def masked_mean(x):
    """Spatial mean over valid pixels (plain mean outside a valid_region)."""
    m = mask_like(x)
    if m is None:
        return x.mean(dim=(2, 3))
    return (x * m).sum((2, 3)) / m.sum((2, 3)).clamp(min=1)


def avg_pool2d(x, kernel_size, ceil_mode=True):
    m = mask_like(x)
    if m is None:
        return F.avg_pool2d(x, kernel_size, ceil_mode=ceil_mode)
    num = F.avg_pool2d(x * m, kernel_size, ceil_mode=ceil_mode)
    den = F.avg_pool2d(m, kernel_size, ceil_mode=ceil_mode)
    return num / den.clamp(min=1e-6)


def make_padding_aware(module):
    """Swap every Conv2d / InstanceNorm2d under `module` for its padding-aware subclass (same state_dict)."""
    for sub in module.modules():
        if type(sub) is nn.Conv2d:
            sub.__class__ = PadAwareConv2d
        elif type(sub) is nn.InstanceNorm2d:
            sub.__class__ = PadAwareInstanceNorm2d
    return module
