"""Standalone re-implementation of the villa 9um ink model (vesuvius_unet_3d_stem_2d).

Architecture reconstructed from reading villa's ink_detection/models/hybrid_3d2d.py and
models/build/{encoder,decoder,resblocks,simple_conv_blocks}.py, and checked against the checkpoint
state_dict (strict load). No villa code is imported or executed.
Normalization: per-crop robust MAD (clip to p1..p99, subtract median, divide by 1.4826*MAD), from
vc_reader/src/cpp/transforms/cpu/normalization.hpp.
"""
import torch
from torch import nn


class CNR(nn.Module):
    """ConvDropoutNormReLU (keys: conv, norm, all_modules.*)."""

    def __init__(self, cin, cout, k, stride, bias, nonlin=True):
        super().__init__()
        self.conv = nn.Conv2d(cin, cout, k, stride, padding=(k - 1) // 2, bias=bias)
        self.norm = nn.InstanceNorm2d(cout, affine=True, eps=1e-5)
        ops = [self.conv, self.norm]
        if nonlin:
            self.nonlin = nn.LeakyReLU(0.01, inplace=True)
            ops.append(self.nonlin)
        self.all_modules = nn.Sequential(*ops)

    def forward(self, x):
        return self.all_modules(x)


class BasicBlockD(nn.Module):
    def __init__(self, cin, cout, stride):
        super().__init__()
        self.conv1 = CNR(cin, cout, 3, stride, True)
        self.conv2 = CNR(cout, cout, 3, 1, True, nonlin=False)
        self.nonlin2 = nn.LeakyReLU(0.01, inplace=True)
        ops = []
        if stride != 1:
            ops.append(nn.AvgPool2d(stride, stride))
        if cin != cout:
            ops.append(CNR(cin, cout, 1, 1, False, nonlin=False))
        self.skip = nn.Sequential(*ops) if ops else None

    def forward(self, x):
        r = self.skip(x) if self.skip is not None else x
        out = self.conv2(self.conv1(x))
        out = out + r
        return self.nonlin2(out)


class Stage(nn.Module):
    def __init__(self, n, cin, cout, stride):
        super().__init__()
        self.blocks = nn.Sequential(*[BasicBlockD(cin if i == 0 else cout, cout, stride if i == 0 else 1) for i in range(n)])

    def forward(self, x):
        return self.blocks(x)


class Stem(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.convs = nn.Sequential(CNR(cin, cout, 3, 1, True))

    def forward(self, x):
        return self.convs(x)


class Encoder(nn.Module):
    def __init__(self, cin, feats=(32, 64, 128, 256, 320, 320), blocks=(1, 3, 4, 6, 6, 6)):
        super().__init__()
        self.stem = Stem(cin, feats[0])
        stages = []
        c = feats[0]
        for i, (f, n) in enumerate(zip(feats, blocks)):
            stages.append(Stage(n, c, f, 1 if i == 0 else 2)); c = f
        self.stages = nn.Sequential(*stages)

    def forward(self, x):
        x = self.stem(x); skips = []
        for s in self.stages:
            x = s(x); skips.append(x)
        return skips


class DecStage(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.convs = nn.Sequential(CNR(cin, cout, 3, 1, True))

    def forward(self, x):
        return self.convs(x)


class Decoder(nn.Module):
    def __init__(self, feats=(32, 64, 128, 256, 320, 320)):
        super().__init__()
        t, s = [], []
        for i in range(len(feats) - 1, 0, -1):
            t.append(nn.ConvTranspose2d(feats[i], feats[i - 1], 2, 2, bias=True))
            s.append(DecStage(2 * feats[i - 1], feats[i - 1]))
        self.transpconvs = nn.ModuleList(t); self.stages = nn.ModuleList(s)

    def forward(self, skips):
        x = skips[-1]
        for i in range(len(self.stages)):
            x = self.transpconvs[i](x)
            x = torch.cat((x, skips[-(i + 2)]), 1)
            x = self.stages[i](x)
        return x


class Net(nn.Module):
    def __init__(self, cin=32):
        super().__init__()
        self.shared_encoder = Encoder(cin)
        self.shared_decoder = Decoder()
        self.task_heads = nn.ModuleDict({'ink': nn.Conv2d(32, 1, 1)})

    def forward(self, x):
        return self.task_heads['ink'](self.shared_decoder(self.shared_encoder(x)))


class DepthFusion(nn.Module):
    def __init__(self, c=16):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv3d(1, c, 3, padding=1, bias=False), nn.InstanceNorm3d(c, affine=True), nn.LeakyReLU(0.01, inplace=True),
            nn.Conv3d(c, c, 3, padding=1, bias=False), nn.InstanceNorm3d(c, affine=True), nn.LeakyReLU(0.01, inplace=True))
        self.attention_logits = nn.Conv3d(c, 1, 1)

    def forward(self, x):
        f = self.features(x)
        w = torch.softmax(self.attention_logits(f).float(), dim=2)
        return torch.cat([(f * w.to(f.dtype)).sum(2), f.amax(2)], 1)


class HybridInk(nn.Module):
    depth = 17

    def __init__(self):
        super().__init__()
        self.network = Net(32)
        self.depth_fusion = DepthFusion(16)

    def forward(self, x):  # x [B,1,17,H,W] normalized
        return self.network(self.depth_fusion(x))


def load(path, device='cuda'):
    ck = torch.load(path, map_location='cpu', weights_only=True)
    m = HybridInk()
    m.load_state_dict(ck['model'], strict=True)
    return m.eval().to(device)


def robust_mad(x, lower=1.0, upper=99.0):
    """x: [B, ...] float tensor; per-sample robust normalization."""
    b = x.shape[0]; flat = x.reshape(b, -1)
    lo = torch.quantile(flat, lower / 100, dim=1, keepdim=True)
    hi = torch.quantile(flat, upper / 100, dim=1, keepdim=True)
    flat = torch.maximum(torch.minimum(flat, hi), lo)
    med = flat.median(dim=1, keepdim=True).values
    mad = (flat - med).abs().median(dim=1, keepdim=True).values * 1.4826
    std = flat.std(dim=1, keepdim=True, unbiased=False)
    scale = torch.where(mad >= 1e-6, mad, torch.where(std >= 1e-6, std, torch.ones_like(mad)))
    return ((flat - med) / scale).reshape(x.shape)
