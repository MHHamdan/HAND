"""Gated depth-wise separable convolution, arXiv v1 Eq. 2.

    f2 = sigma(W_g * DSConv_g(f1)) (.) (W_l * DSConv_l(f1))

DSConv = depth-wise 3x3 + point-wise 1x1 [Chollet 2017, cited]. Two independent DSConv branches,
W_g and W_l are learnable 1x1 convolutions ("global and local weight matrices"). Instance norm + ReLU
follow the gated product (ENC-09).
"""
from torch import nn


class HANDDepthwiseSeparableConv(nn.Module):
    def __init__(self, c_in, c_out, kernel=3):
        super().__init__()
        self.depthwise = nn.Conv2d(c_in, c_in, kernel, padding=kernel // 2, groups=c_in)
        self.pointwise = nn.Conv2d(c_in, c_out, 1)

    def forward(self, x):
        return self.pointwise(self.depthwise(x))


class HANDGatedDSConv(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.ds_global = HANDDepthwiseSeparableConv(channels, channels)
        self.ds_local = HANDDepthwiseSeparableConv(channels, channels)
        self.w_global = nn.Conv2d(channels, channels, 1)
        self.w_local = nn.Conv2d(channels, channels, 1)
        self.norm = nn.InstanceNorm2d(channels, affine=True)
        self.act = nn.ReLU()

    def forward(self, f1):
        gate = self.w_global(self.ds_global(f1)).sigmoid()
        return self.act(self.norm(gate * self.w_local(self.ds_local(f1))))
