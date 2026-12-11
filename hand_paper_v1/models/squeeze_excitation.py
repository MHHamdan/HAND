"""Squeeze-and-excitation merge of the octave outputs, arXiv v1 Eq. 4: f4 = SE(f3^H, f3^L).

v1 says SE "combines the two outputs of the previous layer into a calibrated feature" without saying how
the two resolutions meet. Two readings (`encoder.se_merge`):
  "concat"       nearest-upsample f3^L to f3^H's size, concatenate to C channels, SE recalibration. No layer
                 that v1 does not name (Eq. 4 is SE applied to the two octave outputs); the squeeze sees the
                 IN+ReLU octave features directly.
  "concat_conv"  earlier reading: concatenate, 1x1 convolution back to C (+ IN + ReLU), then SE.
SE is Hu et al.'s with reduction r = 16 (CITATION_DEFAULT), bottleneck at least 8 channels (a 2-4 unit ReLU
bottleneck can be entirely dead at init).
"""
import torch
import torch.nn.functional as F
from torch import nn

from .padding import active, masked_mean, upsample2_to


class HANDSqueezeExcitation(nn.Module):
    def __init__(self, channels, reduction=16):
        super().__init__()
        hidden = max(8, channels // reduction)
        self.fc1 = nn.Linear(channels, hidden)
        self.fc2 = nn.Linear(hidden, channels)

    def forward(self, x, squeeze_from=None):
        s = masked_mean(x if squeeze_from is None else squeeze_from)   # squeeze (valid pixels only)
        e = self.fc2(F.relu(self.fc1(s))).sigmoid()          # excitation
        return x * e[:, :, None, None]


class HANDSEMerge(nn.Module):
    def __init__(self, c_high, c_low, channels, reduction=16, squeeze="post_norm", merge="concat_conv"):
        super().__init__()
        assert merge in ("concat", "concat_conv"), merge
        self.merge_mode = merge
        self.squeeze = squeeze                               # concat_conv only
        if merge == "concat_conv":
            self.merge = nn.Conv2d(c_high + c_low, channels, 1)
            self.norm = nn.InstanceNorm2d(channels, affine=True)
            self.act = nn.ReLU()
        else:
            assert c_high + c_low == channels, (c_high, c_low, channels)
        self.se = HANDSqueezeExcitation(channels, reduction)

    def forward(self, high, low):
        low = upsample2_to(low, high.shape[-2:]) if active() else F.interpolate(low, size=high.shape[-2:], mode="nearest")
        cat = torch.cat([high, low], dim=1)
        if self.merge_mode == "concat":
            return self.se(cat)
        merged = self.merge(cat)
        out = self.act(self.norm(merged))
        return self.se(out, merged if self.squeeze == "pre_norm" else None)
