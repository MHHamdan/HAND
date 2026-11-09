"""Octave convolution, arXiv v1 Eq. 3: f3^H, f3^L = OctaveConv(f2) [Chen et al. 2019, cited].

f2 is single-frequency, so this is Chen et al.'s *first* octave layer: the high-frequency output is a
3x3 convolution at full resolution with (1-a)C channels; the low-frequency output is a 3x3 convolution
of the 2x average-pooled input with aC channels. a = 0.5 is Chen et al.'s default
(CITATION_DEFAULT). Each output gets instance norm + ReLU (ENC-09).
"""
from torch import nn

from .padding import avg_pool2d


class HANDOctaveConv(nn.Module):
    def __init__(self, channels, alpha=0.5):
        super().__init__()
        assert 0.0 < alpha < 1.0
        self.c_low = max(1, int(round(alpha * channels)))
        self.c_high = channels - self.c_low
        self.high = nn.Conv2d(channels, self.c_high, 3, padding=1)
        self.low = nn.Conv2d(channels, self.c_low, 3, padding=1)
        self.norm_high = nn.InstanceNorm2d(self.c_high, affine=True)
        self.norm_low = nn.InstanceNorm2d(self.c_low, affine=True)
        self.act = nn.ReLU()

    def forward(self, f2):
        high = self.act(self.norm_high(self.high(f2)))
        low = self.act(self.norm_low(self.low(avg_pool2d(f2, 2))))
        return high, low
