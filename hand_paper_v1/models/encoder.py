"""HAND encoder, arXiv v1 Sec. III-A, Eq. 1-6, Fig. 1 ("Encoder block (5x)").

One HANDEncoderBlock is the Eq. 1->5 chain, repeated five times (Fig. 1):

    x ->  FCN (7x7 in block 1, 3x3 after; IN+ReLU)                  Eq. 1  f1 = Conv2D(FCN(X))
      ->  Conv2D 3x3, stride (2, s_w) (IN+ReLU)                      (the block's down-sampling)
      ->  gated depth-wise separable conv                           Eq. 2  f2
      ->  octave conv -> (f3^H, f3^L)                               Eq. 3
      ->  SE merge/recalibration                                    Eq. 4  f4
      ->  gated conv (+) residual (1x1, same stride) of the input  Eq. 5 + Fig. 1 dashed skip into the
      ->  FCN (3x3, IN+ReLU)                                        Gated Conv (+): f5 = FCN(GatedConv(f4) + x')
      ->  MixDropout                                                Sec. III-A
    (`encoder.residual_position`: "gated_conv" = the Fig. 1 placement above; "block_output" = earlier
    reading f5 = FCN(GatedConv(f4)) then + x' after the FCN.)

Five blocks halve the height each -> H_f = H/32 (PAPER). Width strides (2,2,2,1,1) give W/8 for the
shared trunk. v1's scale-dependent geometry (W/8, C_f=64 single; W/16, 128 double; W/32, 256 triple)
is realised by one small scale head per page scale (RECONSTRUCTED_WITH_ASSUMPTION): a 3x3 conv
with an extra width stride 1/2/4 producing C_f channels, followed by a 1x1 projection C_f -> d so
that one decoder consumes every scale. The trunk is shared and transferred across curriculum levels
(Eq. 20); line and paragraph levels use the single-page head.
"""
import math
import random

import torch
import torch.nn.functional as F
from torch import nn

from .gated_dsconv import HANDGatedDSConv
from .octave_conv import HANDOctaveConv
from .padding import avg_pool2d as masked_avg_pool2d, make_padding_aware
from .squeeze_excitation import HANDSEMerge

LEVEL_TO_SCALE = {"line": "single", "paragraph": "single", "single_page": "single",
                  "double_page": "double", "triple_page": "triple"}


class HANDMixDropout(nn.Module):
    """Standard dropout or spatial dropout, one of the two chosen at random per call (DAN's MixDropout,
    which v1 describes in words). `p` is updated by the curriculum-dropout scheduler."""

    def __init__(self, p=0.5, p2d=0.25):
        super().__init__()
        self.p, self.p2d = p, p2d
        self.scale = 1.0

    def forward(self, x):
        if not self.training:
            return x
        if random.random() < 0.5:
            return F.dropout(x, self.p * self.scale, True)
        return F.dropout2d(x, self.p2d * self.scale, True)


class HANDConvINReLU(nn.Sequential):
    def __init__(self, c_in, c_out, kernel=3, stride=1):
        super().__init__(nn.Conv2d(c_in, c_out, kernel, stride=stride, padding=kernel // 2),
                         nn.InstanceNorm2d(c_out, affine=True), nn.ReLU())


class HANDGatedConv(nn.Module):
    """Gated convolution [Yu et al. 2019, cited]: act(IN(W_f * x)) (.) sigmoid(W_g * x)."""

    def __init__(self, channels):
        super().__init__()
        self.feature = nn.Conv2d(channels, channels, 3, padding=1)
        self.gate = nn.Conv2d(channels, channels, 3, padding=1)
        self.norm = nn.InstanceNorm2d(channels, affine=True)

    def forward(self, x):
        return F.relu(self.norm(self.feature(x))) * self.gate(x).sigmoid()


class HANDEncoderBlock(nn.Module):
    def __init__(self, c_in, c_out, width_stride, first=False, octave_alpha=0.5, se_reduction=16,
                 dropout=0.5, use_gated_dsconv=True, use_octave=True, use_se=True, use_gated_conv=True,
                 se_squeeze="post_norm", se_merge="concat_conv", residual_position="block_output"):
        super().__init__()
        assert residual_position in ("gated_conv", "block_output"), residual_position
        self.residual_position = residual_position
        stride = (2, width_stride)
        self.fcn_in = HANDConvINReLU(c_in, c_out, kernel=7 if first else 3)
        self.down = HANDConvINReLU(c_out, c_out, kernel=3, stride=stride)
        self.gated_dsconv = HANDGatedDSConv(c_out) if use_gated_dsconv else nn.Identity()
        self.use_octave = use_octave
        if use_octave:
            self.octave = HANDOctaveConv(c_out, octave_alpha)
            self.se = HANDSEMerge(self.octave.c_high, self.octave.c_low, c_out, se_reduction,
                                  se_squeeze, se_merge) if use_se else None
            if self.se is None:
                self.octave_merge = nn.Conv2d(c_out, c_out, 1)
        self.gated_conv = HANDGatedConv(c_out) if use_gated_conv else nn.Identity()
        self.fcn_out = HANDConvINReLU(c_out, c_out, kernel=3)
        self.residual = nn.Conv2d(c_in, c_out, 1, stride=stride)
        self.dropout = HANDMixDropout(dropout, dropout / 2)

    def forward(self, x):
        f1 = self.down(self.fcn_in(x))
        f2 = self.gated_dsconv(f1)
        if self.use_octave:
            high, low = self.octave(f2)
            self.last_octave = (high, low)
            if self.se is not None:
                f4 = self.se(high, low)
            else:
                f4 = self.octave_merge(torch.cat([high, F.interpolate(low, size=high.shape[-2:])], 1))
        else:
            f4 = f2
        if self.residual_position == "gated_conv":          # Fig. 1: skip joins at the Gated Conv (+), then FCN
            return self.dropout(self.fcn_out(self.gated_conv(f4) + self.residual(x)))
        f5 = self.fcn_out(self.gated_conv(f4))               # legacy: skip after the FCN
        return self.dropout(f5 + self.residual(x))


class HANDScaleHead(nn.Module):
    """Scale-specific end of the encoder: extra width stride and C_f, then C_f -> d."""

    def __init__(self, c_trunk, c_f, extra_width_stride, d_model):
        super().__init__()
        self.extra_width_stride = extra_width_stride
        self.conv = HANDConvINReLU(c_trunk, c_f, kernel=3, stride=(1, extra_width_stride))
        self.project = nn.Conv2d(c_f, d_model, 1)

    def forward(self, x):
        return self.project(self.conv(x))


class HANDEncoder(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        e = cfg["encoder"]
        chans = e["block_channels"]
        strides = e["block_width_strides"]
        assert len(chans) == len(strides) == 5, "arXiv v1: five encoder blocks"
        self.blocks = nn.ModuleList()
        c_in = 3
        for i, (c, s) in enumerate(zip(chans, strides)):
            self.blocks.append(HANDEncoderBlock(
                c_in, c, s, first=(i == 0), octave_alpha=e["octave_alpha"], se_reduction=e["se_reduction"],
                dropout=e["dropout"], use_gated_dsconv=e.get("use_gated_dsconv", True),
                use_octave=e.get("use_octave", True), use_se=e.get("use_se", True),
                use_gated_conv=e.get("use_gated_conv", True), se_squeeze=e.get("se_squeeze", "post_norm"),
                se_merge=e.get("se_merge_mode", "concat_conv"),
                residual_position=e.get("residual_position", "block_output")))
            c_in = c
        self.trunk_channels = chans[-1]
        self.trunk_width_reduction = math.prod(strides)
        self.block_width_reduction = [math.prod(strides[:i + 1]) for i in range(5)]
        d = cfg["decoder"]["d_model"]
        self.heads = nn.ModuleDict({
            f"scale_{name}": HANDScaleHead(chans[-1], spec["c_f"], spec["extra_width_stride"], d)
            for name, spec in e["scale_heads"].items()})
        # Eq. 14 fusion sources: 1-based block indices other than the last, projected to d, or
        # "octave": the final block's high- and low-frequency octave maps.
        src = cfg["fusion"]["source_blocks"]
        self.fusion_octave = src == "octave"
        if self.fusion_octave:
            last = self.blocks[-1].octave
            self.fusion_blocks = []
            self.fusion_project = nn.ModuleDict({"octave_high": nn.Conv2d(last.c_high, d, 1),
                                                 "octave_low": nn.Conv2d(last.c_low, d, 1)})
        else:
            self.fusion_blocks = [b for b in src if b != 5]
            self.fusion_project = nn.ModuleDict({str(b): nn.Conv2d(chans[b - 1], d, 1) for b in self.fusion_blocks})
        self.padding_invariant = bool(e.get("padding_invariant", False))
        if self.padding_invariant:
            make_padding_aware(self)

    def head_for(self, scale):
        return self.heads[f"scale_{scale}"]

    def trunk(self, x):
        """Shared five-block trunk. Returns the final trunk map and every block output."""
        outs = []
        for b in self.blocks:
            x = b(x)
            outs.append(x)
        if self.fusion_octave:
            outs.append(self.blocks[-1].last_octave)
        return x, outs

    def head(self, trunk_out, block_outs, scale):
        """Scale head + fusion levels, all on the final (H/32, W/(8*s)) grid, d channels.
        Returns a list of level maps ordered as cfg fusion.source_blocks (block 5 = scale-head output)."""
        head = self.head_for(scale)
        final = head(trunk_out)
        levels = []
        if self.fusion_octave:
            high, low = block_outs[-1]
            for name, f in (("octave_high", high), ("octave_low", low)):
                f = F.interpolate(self.fusion_project[name](f), size=trunk_out.shape[-2:], mode="nearest")
                if head.extra_width_stride > 1:
                    f = masked_avg_pool2d(f, kernel_size=(1, head.extra_width_stride))
                levels.append(f[..., :final.shape[-2], :final.shape[-1]])
            return levels + [final]
        for b in sorted(set(self.fusion_blocks) | {5}):
            if b == 5:
                levels.append(final)
                continue
            f = self.fusion_project[str(b)](block_outs[b - 1])
            kh = 2 ** (5 - b)
            kw = self.trunk_width_reduction // self.block_width_reduction[b - 1] * head.extra_width_stride
            if kh > 1 or kw > 1:
                f = masked_avg_pool2d(f, kernel_size=(kh, kw))
            levels.append(f[..., :final.shape[-2], :final.shape[-1]])
        return levels

    @staticmethod
    def feature_size(h, w, width_reduction, extra):
        """Valid (H_f, W_f) of an unpadded h x w image: every stride-2 conv maps n -> ceil(n/2)."""
        for _ in range(5):
            h = math.ceil(h / 2)
        for _ in range(int(math.log2(width_reduction))):
            w = math.ceil(w / 2)
        for _ in range(int(math.log2(extra))):
            w = math.ceil(w / 2)
        return h, w
