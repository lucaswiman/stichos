import torch, torch.nn as nn, torch.nn.functional as F
def blk(i, o): return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(inplace=True), nn.Conv2d(o, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(inplace=True))
class UNet(nn.Module):
    """small denoiser: noisy ink-prob map -> clean glyph mask logits"""
    def __init__(self, c=32):
        super().__init__()
        self.e1, self.e2, self.e3, self.e4 = blk(1, c), blk(c, 2 * c), blk(2 * c, 4 * c), blk(4 * c, 8 * c)
        self.u3, self.u2, self.u1 = blk(12 * c, 4 * c), blk(6 * c, 2 * c), blk(3 * c, c)
        self.out = nn.Conv2d(c, 1, 1)
    def forward(self, x):
        e1 = self.e1(x); e2 = self.e2(F.max_pool2d(e1, 2)); e3 = self.e3(F.max_pool2d(e2, 2)); e4 = self.e4(F.max_pool2d(e3, 2))
        up = lambda t: F.interpolate(t, scale_factor=2, mode="bilinear", align_corners=False)
        d3 = self.u3(torch.cat([up(e4), e3], 1)); d2 = self.u2(torch.cat([up(d3), e2], 1)); d1 = self.u1(torch.cat([up(d2), e1], 1))
        return self.out(d1)
