"""Standalone pure-PyTorch definition of ResUNetHybridSeg (11.2M params, 3D->2D + 2D-RoPE SwiGLU).

Exact state_dict compatibility with code/foundation/resunet_pretrain_and_scale.py, with zero
matplotlib/sklearn/dataset imports so it runs cleanly on remote GPUs (mcr.local) and AWS Batch.
"""

import torch
from torch import nn
from torch.nn import functional as F


class ResBlock3d(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv3d(in_ch, out_ch, 3, padding=1, bias=False),
            nn.GroupNorm(min(8, out_ch // 4), out_ch),
            nn.GELU(),
            nn.Conv3d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.GroupNorm(min(8, out_ch // 4), out_ch),
        )
        self.skip = nn.Conv3d(in_ch, out_ch, 1, bias=False) if in_ch != out_ch else nn.Identity()

    def forward(self, x):
        return F.gelu(self.net(x) + self.skip(x))


class ResBlock2d(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
            nn.GroupNorm(min(8, out_ch // 4), out_ch),
            nn.GELU(),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.GroupNorm(min(8, out_ch // 4), out_ch),
        )
        self.skip = nn.Conv2d(in_ch, out_ch, 1, bias=False) if in_ch != out_ch else nn.Identity()

    def forward(self, x):
        return F.gelu(self.net(x) + self.skip(x))


class RoPE2D(nn.Module):
    def __init__(self, head_dim, theta=10000.0):
        super().__init__()
        assert head_dim % 4 == 0
        half = head_dim // 2
        inv = 1.0 / (theta ** (torch.arange(0, half, 2, dtype=torch.float32) / half))
        self.register_buffer("inv_freq", inv, persistent=False)

    def forward(self, h, w, device, dtype):
        fy = torch.arange(h, device=device, dtype=torch.float32)[:, None] * self.inv_freq[None, :]
        fx = torch.arange(w, device=device, dtype=torch.float32)[:, None] * self.inv_freq[None, :]
        gy = fy[:, None, :].expand(h, w, -1)
        gx = fx[None, :, :].expand(h, w, -1)
        ang = torch.cat([gy, gx], dim=-1).reshape(h * w, -1)
        return ang.cos().to(dtype), ang.sin().to(dtype)


def apply_rope(x, cos, sin):
    x1, x2 = x[..., ::2], x[..., 1::2]
    c = cos[None, None]
    s = sin[None, None]
    out = torch.stack([x1 * c - x2 * s, x1 * s + x2 * c], dim=-1)
    return out.flatten(-2)


class RoPESwiGLUBlock(nn.Module):
    def __init__(self, dim, heads=8, mlp_ratio=8 / 3, drop=0.1):
        super().__init__()
        self.heads = heads
        self.head_dim = dim // heads
        self.norm1 = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, dim * 3, bias=False)
        self.proj = nn.Linear(dim, dim, bias=False)
        self.rope = RoPE2D(self.head_dim)
        self.drop = drop
        self.norm2 = nn.LayerNorm(dim)
        hidden = int(round(dim * mlp_ratio / 16)) * 16
        self.w12 = nn.Linear(dim, hidden * 2, bias=False)
        self.w3 = nn.Linear(hidden, dim, bias=False)

    def forward(self, x, h, w):
        b, n, d = x.shape
        qkv = self.qkv(self.norm1(x)).reshape(b, n, 3, self.heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        cos, sin = self.rope(h, w, x.device, q.dtype)
        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
        attn = F.scaled_dot_product_attention(q, k, v, dropout_p=self.drop if self.training else 0.0)
        x = x + self.proj(attn.transpose(1, 2).reshape(b, n, d))
        a, b_gate = self.w12(self.norm2(x)).chunk(2, dim=-1)
        x = x + self.w3(F.silu(a) * b_gate)
        return x


class ResUNetHybridEncoder(nn.Module):
    def __init__(self, ch=(24, 48, 96, 192), bot_w=320, use_attn=True, attn_layers=2, heads=8):
        super().__init__()
        c0, c1, c2, c3 = ch
        self.ch = ch
        self.bot_w = bot_w
        self.use_attn = use_attn

        self.e0 = nn.Sequential(nn.Conv3d(2, c0, 3, padding=1, bias=False), nn.GroupNorm(min(8, c0 // 4), c0), nn.GELU(), ResBlock3d(c0, c0))
        self.s0_z = nn.Conv3d(c0, c0, (3, 1, 1), stride=(2, 1, 1), padding=(1, 0, 0), bias=False)
        self.s0_p = nn.Sequential(nn.Conv2d(c0 * 8, c1, 1, bias=False), nn.GroupNorm(min(8, c1 // 4), c1), nn.GELU())

        self.e1 = nn.Sequential(nn.Conv3d(c0, c1, 3, stride=2, padding=1, bias=False), nn.GroupNorm(8, c1), nn.GELU(), ResBlock3d(c1, c1), ResBlock3d(c1, c1))
        self.s1_z = nn.Conv3d(c1, c1, (3, 1, 1), stride=(2, 1, 1), padding=(1, 0, 0), bias=False)
        self.s1_p = nn.Sequential(nn.Conv2d(c1 * 4, c2, 1, bias=False), nn.GroupNorm(8, c2), nn.GELU())

        self.e2 = nn.Sequential(nn.Conv3d(c1, c2, 3, stride=2, padding=1, bias=False), nn.GroupNorm(8, c2), nn.GELU(), ResBlock3d(c2, c2), ResBlock3d(c2, c2))
        self.s2_z = nn.Conv3d(c2, c2, (3, 1, 1), stride=(2, 1, 1), padding=(1, 0, 0), bias=False)
        self.s2_p = nn.Sequential(nn.Conv2d(c2 * 2, c3, 1, bias=False), nn.GroupNorm(8, c3), nn.GELU())

        self.e3 = nn.Sequential(nn.Conv3d(c2, c3, 3, stride=2, padding=1, bias=False), nn.GroupNorm(8, c3), nn.GELU(), ResBlock3d(c3, c3), ResBlock3d(c3, c3))
        self.bot_p = nn.Sequential(nn.Conv2d(c3 * 2, bot_w, 1, bias=False), nn.GroupNorm(8, bot_w), nn.GELU())

        if use_attn:
            self.bot_blocks = nn.ModuleList([RoPESwiGLUBlock(bot_w, heads=heads) for _ in range(attn_layers)])
            self.bot_norm = nn.LayerNorm(bot_w)
        else:
            self.bot_conv = nn.Sequential(ResBlock2d(bot_w, bot_w), ResBlock2d(bot_w, bot_w))

    def forward(self, x):
        b, _, _, h, w = x.shape
        f0 = self.e0(x)
        s0 = self.s0_p(self.s0_z(f0).reshape(b, -1, h, w))
        f1 = self.e1(f0)
        s1 = self.s1_p(self.s1_z(f1).reshape(b, -1, h // 2, w // 2))
        f2 = self.e2(f1)
        s2 = self.s2_p(self.s2_z(f2).reshape(b, -1, h // 4, w // 4))
        f3 = self.e3(f2)
        bot = self.bot_p(f3.reshape(b, -1, h // 8, w // 8))
        if self.use_attn:
            bh, bw = bot.shape[-2], bot.shape[-1]
            tok = bot.flatten(2).transpose(1, 2)
            for blk in self.bot_blocks:
                tok = blk(tok, bh, bw)
            tok = self.bot_norm(tok)
            u3 = tok.transpose(1, 2).reshape(b, self.bot_w, bh, bw)
        else:
            u3 = self.bot_conv(bot)
        return s0, s1, s2, u3


class ResUNetHybridDecoder(nn.Module):
    def __init__(self, ch=(24, 48, 96, 192), bot_w=320, out_ch=1):
        super().__init__()
        c0, c1, c2, c3 = ch
        self.d2 = nn.Sequential(ResBlock2d(bot_w + c3, c3), ResBlock2d(c3, c3))
        self.d1 = nn.Sequential(ResBlock2d(c3 + c2, c2), ResBlock2d(c2, c2))
        self.d0 = nn.Sequential(ResBlock2d(c2 + c1, c1), ResBlock2d(c1, c1))
        self.head = nn.Conv2d(c1, out_ch, 1)

    def forward(self, s0, s1, s2, u3):
        u2 = self.d2(torch.cat([F.interpolate(u3, size=s2.shape[-2:], mode="bilinear", align_corners=False), s2], dim=1))
        u1 = self.d1(torch.cat([F.interpolate(u2, size=s1.shape[-2:], mode="bilinear", align_corners=False), s1], dim=1))
        u0 = self.d0(torch.cat([F.interpolate(u1, size=s0.shape[-2:], mode="bilinear", align_corners=False), s0], dim=1))
        return self.head(u0)


class ResUNetHybridSeg(nn.Module):
    def __init__(self, ch=(24, 48, 96, 192), bot_w=320, use_attn=True, attn_layers=2, heads=8):
        super().__init__()
        self.encoder = ResUNetHybridEncoder(ch=ch, bot_w=bot_w, use_attn=use_attn, attn_layers=attn_layers, heads=heads)
        self.decoder = ResUNetHybridDecoder(ch=ch, bot_w=bot_w, out_ch=1)

    def forward(self, x):
        return self.decoder(*self.encoder(x))[:, 0]
