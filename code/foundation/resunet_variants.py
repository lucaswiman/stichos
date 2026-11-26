"""Deep and Middle-Looped 3D->2D ResUNetHybrid variants (pure PyTorch, torch.compile-clean).

Companion architectures to `code/foundation/resunet_hybrid_arch.py` with identical
SSL encoder/decoder interface (`enc(x) -> (s0, s1, s2, u3)` and `dec(s0, s1, s2, u3)`):

1. `ResUNetHybridDeep` ("more layers"):
   - Deeper encoder/decoder stages (`enc_depths=(1, 3, 3, 3)`, `dec_depths=(3, 3, 2)`) +
     `6x RoPESwiGLUBlockLS` bottleneck with Pre-LN, LayerScale, QK-RMSNorm, and DropPath.
   - Pre-activation residual blocks with LayerScale for rock-solid deep gradient flow.
   - `fast_stem=True` (default): replaces the bandwidth-heavy `e0` 3-conv `3x3x3` stem at full
     `16x128x128` resolution with a lighter factorized stem (cutting `e0` FLOPs by ~80% and
     `e0` activation memory traffic by ~33%) so the deeper model stays fast.

2. `ResUNetHybridLooped` ("middle-looped"):
   - Keeps the exact `e0..e3` encoder and `ResUNetHybridDecoder` structure (enabling controlled
     ablations and `strict=False` warm-starting from baseline checkpoints), while replacing the
     `2x` untied bottleneck with a weight-tied recurrent `LoopedBottleneck` looped `n_loops=6`
     times at the `16x16` bottleneck.
   - Features normalized concat-projection input injection (preserving initial CT bottleneck
     evidence `u_in` at every loop step), learned per-loop AdaLN/FiLM step conditioning,
     LayerScale + QK-RMSNorm stability, and optional truncated BPTT (`bptt_steps`).
"""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

try:
    from .resunet_hybrid_arch import (
        ResBlock2d,
        ResBlock3d,
        ResUNetHybridDecoder,
        RoPE2D,
        apply_rope,
    )
except ImportError:
    from resunet_hybrid_arch import (
        ResBlock2d,
        ResBlock3d,
        ResUNetHybridDecoder,
        RoPE2D,
        apply_rope,
    )


def _gn_groups(ch: int, max_groups: int = 8) -> int:
    """Largest valid GroupNorm group count <= min(max_groups, ch // 4) dividing `ch`."""
    target = max(1, min(max_groups, ch // 4))
    for g in range(target, 0, -1):
        if ch % g == 0:
            return g
    return 1


class DropPath(nn.Module):
    """Stochastic depth per sample, torch.compile-friendly (no data-dependent branches)."""

    def __init__(self, drop_prob: float = 0.0):
        super().__init__()
        self.drop_prob = float(drop_prob)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.drop_prob == 0.0 or not self.training:
            return x
        keep = 1.0 - self.drop_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        mask = torch.empty(shape, dtype=x.dtype, device=x.device).bernoulli_(keep).div_(keep)
        return x * mask


class PreActResBlock3d(nn.Module):
    """Pre-activation 3D residual block with LayerScale and optional DropPath."""

    def __init__(self, in_ch: int, out_ch: int, ls_init: float = 0.1, drop_path: float = 0.0):
        super().__init__()
        self.net = nn.Sequential(
            nn.GroupNorm(_gn_groups(in_ch), in_ch),
            nn.GELU(),
            nn.Conv3d(in_ch, out_ch, 3, padding=1, bias=False),
            nn.GroupNorm(_gn_groups(out_ch), out_ch),
            nn.GELU(),
            nn.Conv3d(out_ch, out_ch, 3, padding=1, bias=False),
        )
        self.skip = nn.Conv3d(in_ch, out_ch, 1, bias=False) if in_ch != out_ch else nn.Identity()
        self.ls = nn.Parameter(torch.full((1, out_ch, 1, 1, 1), ls_init))
        self.drop_path = DropPath(drop_path)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.net(x)
        return self.skip(x) + self.drop_path(self.ls.to(out.dtype) * out)


class PreActResBlock2p1d(nn.Module):
    """Factorized (2+1)D pre-activation residual block: (1,3,3) spatial + (3,1,1) depth."""

    def __init__(self, in_ch: int, out_ch: int, ls_init: float = 0.1, drop_path: float = 0.0):
        super().__init__()
        self.net = nn.Sequential(
            nn.GroupNorm(_gn_groups(in_ch), in_ch),
            nn.GELU(),
            nn.Conv3d(in_ch, out_ch, (1, 3, 3), padding=(0, 1, 1), bias=False),
            nn.GroupNorm(_gn_groups(out_ch), out_ch),
            nn.GELU(),
            nn.Conv3d(out_ch, out_ch, (3, 1, 1), padding=(1, 0, 0), bias=False),
        )
        self.skip = nn.Conv3d(in_ch, out_ch, 1, bias=False) if in_ch != out_ch else nn.Identity()
        self.ls = nn.Parameter(torch.full((1, out_ch, 1, 1, 1), ls_init))
        self.drop_path = DropPath(drop_path)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.net(x)
        return self.skip(x) + self.drop_path(self.ls.to(out.dtype) * out)


class PreActResBlockSpatial3d(nn.Module):
    """Single-conv residual (1,3,3) spatial refinement for a bandwidth-lean full-res stem."""

    def __init__(self, ch: int, ls_init: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.GroupNorm(_gn_groups(ch), ch),
            nn.GELU(),
            nn.Conv3d(ch, ch, (1, 3, 3), padding=(0, 1, 1), bias=False),
        )
        self.ls = nn.Parameter(torch.full((1, ch, 1, 1, 1), ls_init))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.net(x)
        return x + self.ls.to(out.dtype) * out


class PreActResBlock2d(nn.Module):
    """Pre-activation 2D residual block with LayerScale and optional DropPath."""

    def __init__(self, in_ch: int, out_ch: int, ls_init: float = 0.1, drop_path: float = 0.0):
        super().__init__()
        self.net = nn.Sequential(
            nn.GroupNorm(_gn_groups(in_ch), in_ch),
            nn.GELU(),
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
            nn.GroupNorm(_gn_groups(out_ch), out_ch),
            nn.GELU(),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
        )
        self.skip = nn.Conv2d(in_ch, out_ch, 1, bias=False) if in_ch != out_ch else nn.Identity()
        self.ls = nn.Parameter(torch.full((1, out_ch, 1, 1), ls_init))
        self.drop_path = DropPath(drop_path)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.net(x)
        return self.skip(x) + self.drop_path(self.ls.to(out.dtype) * out)


def _build_stem_e0(
    c0: int,
    stem_mode: str,
    depth: int = 1,
    ls_init: float = 0.1,
    preact: bool = True,
) -> nn.Sequential:
    """Build full-resolution `e0` stem with selectable compute/bandwidth tradeoff.

    Modes:
      - `"standard"`: `Conv3d(2->c0, 3x3x3)` + `depth x ResBlock3d` (baseline layout).
      - `"2p1d"`:     `Conv3d(2->c0, 3x3x3)` + `depth x PreActResBlock2p1d` (-75% e0 FLOPs).
      - `"fast"`:     `Conv3d(2->c0, 3x3x3)` + `depth x PreActResBlockSpatial3d`
                      (-80% e0 FLOPs AND -33% e0 activation memory traffic).
    """
    if stem_mode == "standard":
        if preact:
            layers: list[nn.Module] = [nn.Conv3d(2, c0, 3, padding=1, bias=False)]
            layers.extend(PreActResBlock3d(c0, c0, ls_init=ls_init) for _ in range(depth))
            layers.extend([nn.GroupNorm(_gn_groups(c0), c0), nn.GELU()])
            return nn.Sequential(*layers)
        layers = [
            nn.Conv3d(2, c0, 3, padding=1, bias=False),
            nn.GroupNorm(_gn_groups(c0), c0),
            nn.GELU(),
        ]
        layers.extend(ResBlock3d(c0, c0) for _ in range(depth))
        return nn.Sequential(*layers)
    if stem_mode == "2p1d":
        layers = [nn.Conv3d(2, c0, 3, padding=1, bias=False)]
        layers.extend(PreActResBlock2p1d(c0, c0, ls_init=ls_init) for _ in range(depth))
        layers.extend([nn.GroupNorm(_gn_groups(c0), c0), nn.GELU()])
        return nn.Sequential(*layers)
    if stem_mode == "fast":
        layers = [nn.Conv3d(2, c0, 3, padding=1, bias=False)]
        layers.extend(PreActResBlockSpatial3d(c0, ls_init=ls_init) for _ in range(depth))
        layers.extend([nn.GroupNorm(_gn_groups(c0), c0), nn.GELU()])
        return nn.Sequential(*layers)
    raise ValueError(f"Unknown stem_mode={stem_mode!r}; expected 'fast', '2p1d', or 'standard'.")


class RoPESwiGLUBlockLS(nn.Module):
    """Pre-LN 2D-RoPE SwiGLU block with LayerScale, optional QK-RMSNorm, and DropPath."""

    def __init__(
        self,
        dim: int,
        heads: int = 8,
        mlp_ratio: float = 8 / 3,
        drop: float = 0.1,
        ls_init: float = 0.1,
        drop_path: float = 0.0,
        qk_norm: bool = True,
    ):
        super().__init__()
        self.heads = heads
        self.head_dim = dim // heads
        self.norm1 = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, dim * 3, bias=False)
        self.proj = nn.Linear(dim, dim, bias=False)
        self.q_norm = nn.RMSNorm(self.head_dim) if qk_norm else nn.Identity()
        self.k_norm = nn.RMSNorm(self.head_dim) if qk_norm else nn.Identity()
        self.rope = RoPE2D(self.head_dim)
        self.drop = drop
        self.ls1 = nn.Parameter(torch.full((dim,), ls_init))
        self.drop_path1 = DropPath(drop_path)

        self.norm2 = nn.LayerNorm(dim)
        hidden = int(round(dim * mlp_ratio / 16)) * 16
        self.w12 = nn.Linear(dim, hidden * 2, bias=False)
        self.w3 = nn.Linear(hidden, dim, bias=False)
        self.ls2 = nn.Parameter(torch.full((dim,), ls_init))
        self.drop_path2 = DropPath(drop_path)

    def forward(
        self,
        x: torch.Tensor,
        h: int,
        w: int,
        rope_cos_sin: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        b, n, d = x.shape
        qkv = self.qkv(self.norm1(x)).reshape(b, n, 3, self.heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = self.q_norm(qkv[0]), self.k_norm(qkv[1]), qkv[2]
        if rope_cos_sin is None:
            cos, sin = self.rope(h, w, x.device, q.dtype)
        else:
            cos, sin = rope_cos_sin
        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
        attn = F.scaled_dot_product_attention(q, k, v, dropout_p=self.drop if self.training else 0.0)
        p_out = self.proj(attn.transpose(1, 2).reshape(b, n, d))
        x = x + self.drop_path1(self.ls1.to(p_out.dtype) * p_out)
        a, b_gate = self.w12(self.norm2(x)).chunk(2, dim=-1)
        m_out = self.w3(F.silu(a) * b_gate)
        x = x + self.drop_path2(self.ls2.to(m_out.dtype) * m_out)
        return x


class AdaLNLoopedRoPESwiGLUBlock(nn.Module):
    """Weight-tied 2D-RoPE SwiGLU block with per-loop AdaLN/FiLM conditioning + LayerScale."""

    def __init__(
        self,
        dim: int,
        step_dim: int = 128,
        heads: int = 8,
        mlp_ratio: float = 8 / 3,
        drop: float = 0.1,
        ls_init: float = 0.1,
        qk_norm: bool = True,
        rope_theta: float = 10000.0,
    ):
        super().__init__()
        self.heads = heads
        self.head_dim = dim // heads
        self.norm1 = nn.LayerNorm(dim, elementwise_affine=False)
        self.qkv = nn.Linear(dim, dim * 3, bias=False)
        self.proj = nn.Linear(dim, dim, bias=False)
        self.q_norm = nn.RMSNorm(self.head_dim) if qk_norm else nn.Identity()
        self.k_norm = nn.RMSNorm(self.head_dim) if qk_norm else nn.Identity()
        self.rope = RoPE2D(self.head_dim, theta=rope_theta)
        self.drop = drop
        self.ls1 = nn.Parameter(torch.full((dim,), ls_init))

        self.norm2 = nn.LayerNorm(dim, elementwise_affine=False)
        hidden = int(round(dim * mlp_ratio / 16)) * 16
        self.w12 = nn.Linear(dim, hidden * 2, bias=False)
        self.w3 = nn.Linear(hidden, dim, bias=False)
        self.ls2 = nn.Parameter(torch.full((dim,), ls_init))

        # Zero-initialized AdaLN projection: starts as pure Pre-LN + LayerScale(ls_init)
        self.ada_proj = nn.Linear(step_dim, dim * 6)
        nn.init.zeros_(self.ada_proj.weight)
        nn.init.zeros_(self.ada_proj.bias)

    def forward(
        self,
        x: torch.Tensor,
        h: int,
        w: int,
        step_feat: torch.Tensor | None = None,
        rope_cos_sin: tuple[torch.Tensor, torch.Tensor] | None = None,
        ada_params: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        b, n, d = x.shape
        if ada_params is None:
            assert step_feat is not None
            shift1, scale1, g1, shift2, scale2, g2 = self.ada_proj(step_feat).chunk(6, dim=-1)
        else:
            shift1, scale1, g1, shift2, scale2, g2 = ada_params
        x1 = self.norm1(x) * (1.0 + scale1) + shift1
        qkv = self.qkv(x1).reshape(b, n, 3, self.heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = self.q_norm(qkv[0]), self.k_norm(qkv[1]), qkv[2]
        if rope_cos_sin is None:
            cos, sin = self.rope(h, w, x.device, q.dtype)
        else:
            cos, sin = rope_cos_sin
        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
        attn = F.scaled_dot_product_attention(q, k, v, dropout_p=self.drop if self.training else 0.0)
        p_out = self.proj(attn.transpose(1, 2).reshape(b, n, d))
        x = x + (self.ls1.to(p_out.dtype) + g1.to(p_out.dtype)) * p_out

        x2 = self.norm2(x) * (1.0 + scale2) + shift2
        a, b_gate = self.w12(x2).chunk(2, dim=-1)
        m_out = self.w3(F.silu(a) * b_gate)
        x = x + (self.ls2.to(m_out.dtype) + g2.to(m_out.dtype)) * m_out
        return x


class LoopedBottleneck(nn.Module):
    """Parameter-tied recurrent 2D-RoPE bottleneck with input injection & step AdaLN.

    At each loop step `t = 0 .. n_loops - 1`:
      1. Normalized concat-projection input injection preserves the initial encoder CT
         bottleneck representation `u_in` without unbounded norm growth.
         Algebraically splits `in_proj([state_norm(tok), u_ref]) == state_norm(tok)@W_s^T + u_ref@W_in^T`
         so `u_ref@W_in^T` is computed once outside the loop (zero per-step `cat`, 50% less `in_proj` GEMM).
      2. Learned per-loop step embedding modulates attention & SwiGLU via AdaLN + LayerScale
         (batched across all loop steps in one `ada_proj` GEMM per cell block).
      3. Optional `bptt_steps` runs the first `n_loops - bptt_steps` iterations under `no_grad`
         and backpropagates through the last `bptt_steps` iterations (while still sending direct
         gradients into the encoder via `u_in` input injection).
    """

    def __init__(
        self,
        dim: int,
        n_loops: int = 6,
        cell_layers: int = 1,
        heads: int = 8,
        mlp_ratio: float = 8 / 3,
        drop: float = 0.1,
        ls_init: float = 0.1,
        qk_norm: bool = True,
        step_dim: int = 128,
        max_loops: int = 16,
        bptt_steps: int | None = None,
        rope_theta: float = 10000.0,
    ):
        super().__init__()
        self.dim = dim
        self.n_loops = n_loops
        self.cell_layers = cell_layers
        self.max_loops = max_loops
        self.bptt_steps = bptt_steps

        self.rope = RoPE2D(dim // heads, theta=rope_theta)
        self.in_norm = nn.LayerNorm(dim)
        self.state_norm = nn.LayerNorm(dim)
        self.in_proj = nn.Linear(dim * 2, dim, bias=False)
        self.in_scale = nn.Parameter(torch.full((dim,), ls_init))

        self.step_emb = nn.Embedding(max_loops, step_dim)
        nn.init.normal_(self.step_emb.weight, std=0.02)

        self.cell = nn.ModuleList(
            [
                AdaLNLoopedRoPESwiGLUBlock(
                    dim=dim,
                    step_dim=step_dim,
                    heads=heads,
                    mlp_ratio=mlp_ratio,
                    drop=drop,
                    ls_init=ls_init,
                    qk_norm=qk_norm,
                    rope_theta=rope_theta,
                )
                for _ in range(cell_layers)
            ]
        )
        self.out_norm = nn.LayerNorm(dim)

    def _step(
        self,
        tok: torch.Tensor,
        u_ref_proj: torch.Tensor,
        w_state: torch.Tensor,
        bh: int,
        bw: int,
        t: int,
        ada_per_blk: list[tuple[torch.Tensor, ...]],
        rope_cos_sin: tuple[torch.Tensor, torch.Tensor],
    ) -> torch.Tensor:
        inj = F.linear(self.state_norm(tok), w_state) + u_ref_proj
        tok = tok + self.in_scale.to(inj.dtype) * inj
        for blk, ada_chunks in zip(self.cell, ada_per_blk):
            ada_t = (
                ada_chunks[0][t],
                ada_chunks[1][t],
                ada_chunks[2][t],
                ada_chunks[3][t],
                ada_chunks[4][t],
                ada_chunks[5][t],
            )
            tok = blk(tok, bh, bw, rope_cos_sin=rope_cos_sin, ada_params=ada_t)
        return tok

    def forward(
        self,
        tok: torch.Tensor,
        bh: int,
        bw: int,
        n_loops: int | None = None,
    ) -> torch.Tensor:
        steps = self.n_loops if n_loops is None else n_loops
        rope_cos_sin = self.rope(bh, bw, tok.device, tok.dtype)
        u_ref = self.in_norm(tok)
        w_state, w_in = self.in_proj.weight.chunk(2, dim=1)
        u_ref_proj = F.linear(u_ref, w_in)

        if steps <= self.max_loops:
            step_feats = F.silu(self.step_emb.weight[:steps])
        else:
            idx = torch.arange(steps, device=tok.device).clamp_(max=self.max_loops - 1)
            step_feats = F.silu(self.step_emb(idx))

        # Batch AdaLN projection once across all loop steps per cell block (1 GEMM vs `steps` M=1 GEMMs)
        ada_per_blk = [blk.ada_proj(step_feats).chunk(6, dim=-1) for blk in self.cell]

        if self.bptt_steps is not None and self.bptt_steps < steps:
            no_grad_steps = steps - self.bptt_steps
            with torch.no_grad():
                u_ref_proj_ng = u_ref_proj.detach()
                w_state_ng = w_state.detach()
                ada_ng = [tuple(c.detach() for c in ch) for ch in ada_per_blk]
                for t in range(no_grad_steps):
                    tok = self._step(tok, u_ref_proj_ng, w_state_ng, bh, bw, t, ada_ng, rope_cos_sin)
            tok = tok.detach()
            for t in range(no_grad_steps, steps):
                tok = self._step(tok, u_ref_proj, w_state, bh, bw, t, ada_per_blk, rope_cos_sin)
        else:
            for t in range(steps):
                tok = self._step(tok, u_ref_proj, w_state, bh, bw, t, ada_per_blk, rope_cos_sin)

        return self.out_norm(tok)


# ==============================================================================
# Variant 1: ResUNetHybridDeep ("more layers" + fast stem + Pre-Act + LayerScale)
# ==============================================================================


class ResUNetHybridDeepEncoder(nn.Module):
    """Deeper 3D->2D ResUNet encoder with Pre-Act LayerScale blocks & 6x RoPE-SwiGLU bottleneck."""

    def __init__(
        self,
        ch: tuple[int, int, int, int] = (24, 48, 96, 192),
        bot_w: int = 320,
        enc_depths: tuple[int, int, int, int] = (1, 3, 3, 3),
        use_attn: bool = True,
        attn_layers: int = 6,
        heads: int = 8,
        drop: float = 0.1,
        drop_path: float = 0.1,
        ls_init: float = 0.1,
        qk_norm: bool = True,
        fast_stem: bool = True,
        stem_mode: str | None = None,
    ):
        super().__init__()
        c0, c1, c2, c3 = ch
        d0, d1, d2, d3 = enc_depths
        self.ch = ch
        self.bot_w = bot_w
        self.enc_depths = enc_depths
        self.use_attn = use_attn
        self.attn_layers = attn_layers
        self.stem_mode = stem_mode if stem_mode is not None else ("fast" if fast_stem else "standard")

        # Linearly increasing drop_path schedule across deep encoder stages + bottleneck
        total_dp_blocks = d1 + d2 + d3 + (attn_layers if use_attn else 2)
        dp_rates = [drop_path * i / max(1, total_dp_blocks - 1) for i in range(total_dp_blocks)]
        dp_idx = 0

        self.e0 = _build_stem_e0(c0, stem_mode=self.stem_mode, depth=d0, ls_init=ls_init, preact=True)
        self.s0_z = nn.Conv3d(c0, c0, (3, 1, 1), stride=(2, 1, 1), padding=(1, 0, 0), bias=False)
        self.s0_p = nn.Sequential(nn.Conv2d(c0 * 8, c1, 1, bias=False), nn.GroupNorm(_gn_groups(c1), c1), nn.GELU())

        self.e1 = self._make_stage3d(c0, c1, d1, ls_init, dp_rates[dp_idx : dp_idx + d1])
        dp_idx += d1
        self.s1_z = nn.Conv3d(c1, c1, (3, 1, 1), stride=(2, 1, 1), padding=(1, 0, 0), bias=False)
        self.s1_p = nn.Sequential(nn.Conv2d(c1 * 4, c2, 1, bias=False), nn.GroupNorm(_gn_groups(c2), c2), nn.GELU())

        self.e2 = self._make_stage3d(c1, c2, d2, ls_init, dp_rates[dp_idx : dp_idx + d2])
        dp_idx += d2
        self.s2_z = nn.Conv3d(c2, c2, (3, 1, 1), stride=(2, 1, 1), padding=(1, 0, 0), bias=False)
        self.s2_p = nn.Sequential(nn.Conv2d(c2 * 2, c3, 1, bias=False), nn.GroupNorm(_gn_groups(c3), c3), nn.GELU())

        self.e3 = self._make_stage3d(c2, c3, d3, ls_init, dp_rates[dp_idx : dp_idx + d3])
        dp_idx += d3
        self.bot_p = nn.Sequential(nn.Conv2d(c3 * 2, bot_w, 1, bias=False), nn.GroupNorm(_gn_groups(bot_w), bot_w), nn.GELU())

        if use_attn:
            self.rope = RoPE2D(bot_w // heads)
            self.bot_blocks = nn.ModuleList(
                [
                    RoPESwiGLUBlockLS(
                        dim=bot_w,
                        heads=heads,
                        drop=drop,
                        ls_init=ls_init,
                        drop_path=dp_rates[dp_idx + i],
                        qk_norm=qk_norm,
                    )
                    for i in range(attn_layers)
                ]
            )
            self.bot_norm = nn.LayerNorm(bot_w)
        else:
            self.bot_conv = nn.Sequential(
                PreActResBlock2d(bot_w, bot_w, ls_init=ls_init),
                PreActResBlock2d(bot_w, bot_w, ls_init=ls_init),
                nn.GroupNorm(_gn_groups(bot_w), bot_w),
                nn.GELU(),
            )

    @staticmethod
    def _make_stage3d(in_ch: int, out_ch: int, depth: int, ls_init: float, dp_rates: list[float]) -> nn.Sequential:
        layers: list[nn.Module] = [nn.Conv3d(in_ch, out_ch, 3, stride=2, padding=1, bias=False)]
        for dp in dp_rates:
            layers.append(PreActResBlock3d(out_ch, out_ch, ls_init=ls_init, drop_path=dp))
        layers.extend([nn.GroupNorm(_gn_groups(out_ch), out_ch), nn.GELU()])
        return nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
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
            rope_cos_sin = self.rope(bh, bw, tok.device, tok.dtype)
            for blk in self.bot_blocks:
                tok = blk(tok, bh, bw, rope_cos_sin=rope_cos_sin)
            tok = self.bot_norm(tok)
            u3 = tok.transpose(1, 2).reshape(b, self.bot_w, bh, bw)
        else:
            u3 = self.bot_conv(bot)
        return s0, s1, s2, u3


class ResUNetHybridDeepDecoder(nn.Module):
    """Deeper 2D Pre-Act LayerScale decoder compatible with any ResUNetHybrid encoder."""

    def __init__(
        self,
        ch: tuple[int, int, int, int] = (24, 48, 96, 192),
        bot_w: int = 320,
        dec_depths: tuple[int, int, int] = (3, 3, 2),
        out_ch: int = 1,
        ls_init: float = 0.1,
        drop_path: float = 0.05,
    ):
        super().__init__()
        c0, c1, c2, c3 = ch
        n2, n1, n0 = dec_depths
        self.d2 = self._make_stage2d(bot_w + c3, c3, n2, ls_init, drop_path)
        self.d1 = self._make_stage2d(c3 + c2, c2, n1, ls_init, drop_path * 0.5)
        self.d0 = self._make_stage2d(c2 + c1, c1, n0, ls_init, 0.0)
        self.head = nn.Conv2d(c1, out_ch, 1)

    @staticmethod
    def _make_stage2d(in_ch: int, out_ch: int, depth: int, ls_init: float, drop_path: float) -> nn.Sequential:
        layers: list[nn.Module] = [PreActResBlock2d(in_ch, out_ch, ls_init=ls_init, drop_path=0.0)]
        for _ in range(depth - 1):
            layers.append(PreActResBlock2d(out_ch, out_ch, ls_init=ls_init, drop_path=drop_path))
        layers.extend([nn.GroupNorm(_gn_groups(out_ch), out_ch), nn.GELU()])
        return nn.Sequential(*layers)

    def forward(self, s0: torch.Tensor, s1: torch.Tensor, s2: torch.Tensor, u3: torch.Tensor) -> torch.Tensor:
        u2 = self.d2(torch.cat([F.interpolate(u3, size=s2.shape[-2:], mode="bilinear", align_corners=False), s2], dim=1))
        u1 = self.d1(torch.cat([F.interpolate(u2, size=s1.shape[-2:], mode="bilinear", align_corners=False), s1], dim=1))
        u0 = self.d0(torch.cat([F.interpolate(u1, size=s0.shape[-2:], mode="bilinear", align_corners=False), s0], dim=1))
        return self.head(u0)


class ResUNetHybridDeep(nn.Module):
    """Deeper ResUNetHybrid segmentation model (more conv + 6x RoPE-SwiGLU layers + fast stem)."""

    def __init__(
        self,
        ch: tuple[int, int, int, int] = (24, 48, 96, 192),
        bot_w: int = 320,
        enc_depths: tuple[int, int, int, int] = (1, 3, 3, 3),
        dec_depths: tuple[int, int, int] = (3, 3, 2),
        use_attn: bool = True,
        attn_layers: int = 6,
        heads: int = 8,
        drop: float = 0.1,
        drop_path: float = 0.1,
        ls_init: float = 0.1,
        qk_norm: bool = True,
        fast_stem: bool = True,
        stem_mode: str | None = None,
        out_ch: int = 1,
    ):
        super().__init__()
        self.encoder = ResUNetHybridDeepEncoder(
            ch=ch,
            bot_w=bot_w,
            enc_depths=enc_depths,
            use_attn=use_attn,
            attn_layers=attn_layers,
            heads=heads,
            drop=drop,
            drop_path=drop_path,
            ls_init=ls_init,
            qk_norm=qk_norm,
            fast_stem=fast_stem,
            stem_mode=stem_mode,
        )
        self.decoder = ResUNetHybridDeepDecoder(
            ch=ch,
            bot_w=bot_w,
            dec_depths=dec_depths,
            out_ch=out_ch,
            ls_init=ls_init,
            drop_path=drop_path * 0.5,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.decoder(*self.encoder(x))
        return out[:, 0] if out.shape[1] == 1 else out


# ==============================================================================
# Variant 2: ResUNetHybridLooped (parameter-tied recurrent middle bottleneck)
# ==============================================================================


class ResUNetHybridLoopedEncoder(nn.Module):
    """ResUNetHybrid encoder with a parameter-tied recurrent 2D-RoPE bottleneck.

    When `fast_stem=False` (default), `e0..e3` and `s0..s2, bot_p` match the exact architecture
    and parameter names of baseline `ResUNetHybridEncoder`, enabling controlled ablations and
    partial warm-starting (`load_state_dict(..., strict=False)`) from pretrained baseline weights.
    """

    def __init__(
        self,
        ch: tuple[int, int, int, int] = (24, 48, 96, 192),
        bot_w: int = 320,
        n_loops: int = 6,
        cell_layers: int = 1,
        heads: int = 8,
        mlp_ratio: float = 8 / 3,
        drop: float = 0.1,
        ls_init: float = 0.1,
        qk_norm: bool = True,
        step_dim: int = 128,
        max_loops: int = 16,
        bptt_steps: int | None = None,
        fast_stem: bool = False,
        stem_mode: str | None = None,
        rope_theta: float = 10000.0,
    ):
        super().__init__()
        c0, c1, c2, c3 = ch
        self.ch = ch
        self.bot_w = bot_w
        self.use_attn = True
        self.n_loops = n_loops
        self.stem_mode = stem_mode if stem_mode is not None else ("fast" if fast_stem else "standard")

        self.e0 = _build_stem_e0(c0, stem_mode=self.stem_mode, depth=1, ls_init=ls_init, preact=(self.stem_mode != "standard"))
        self.s0_z = nn.Conv3d(c0, c0, (3, 1, 1), stride=(2, 1, 1), padding=(1, 0, 0), bias=False)
        self.s0_p = nn.Sequential(nn.Conv2d(c0 * 8, c1, 1, bias=False), nn.GroupNorm(_gn_groups(c1), c1), nn.GELU())

        self.e1 = nn.Sequential(
            nn.Conv3d(c0, c1, 3, stride=2, padding=1, bias=False),
            nn.GroupNorm(_gn_groups(c1), c1),
            nn.GELU(),
            ResBlock3d(c1, c1),
            ResBlock3d(c1, c1),
        )
        self.s1_z = nn.Conv3d(c1, c1, (3, 1, 1), stride=(2, 1, 1), padding=(1, 0, 0), bias=False)
        self.s1_p = nn.Sequential(nn.Conv2d(c1 * 4, c2, 1, bias=False), nn.GroupNorm(_gn_groups(c2), c2), nn.GELU())

        self.e2 = nn.Sequential(
            nn.Conv3d(c1, c2, 3, stride=2, padding=1, bias=False),
            nn.GroupNorm(_gn_groups(c2), c2),
            nn.GELU(),
            ResBlock3d(c2, c2),
            ResBlock3d(c2, c2),
        )
        self.s2_z = nn.Conv3d(c2, c2, (3, 1, 1), stride=(2, 1, 1), padding=(1, 0, 0), bias=False)
        self.s2_p = nn.Sequential(nn.Conv2d(c2 * 2, c3, 1, bias=False), nn.GroupNorm(_gn_groups(c3), c3), nn.GELU())

        self.e3 = nn.Sequential(
            nn.Conv3d(c2, c3, 3, stride=2, padding=1, bias=False),
            nn.GroupNorm(_gn_groups(c3), c3),
            nn.GELU(),
            ResBlock3d(c3, c3),
            ResBlock3d(c3, c3),
        )
        self.bot_p = nn.Sequential(nn.Conv2d(c3 * 2, bot_w, 1, bias=False), nn.GroupNorm(_gn_groups(bot_w), bot_w), nn.GELU())

        self.looped_bot = LoopedBottleneck(
            dim=bot_w,
            n_loops=n_loops,
            cell_layers=cell_layers,
            heads=heads,
            mlp_ratio=mlp_ratio,
            drop=drop,
            ls_init=ls_init,
            qk_norm=qk_norm,
            step_dim=step_dim,
            max_loops=max_loops,
            bptt_steps=bptt_steps,
            rope_theta=rope_theta,
        )

    def forward(
        self,
        x: torch.Tensor,
        n_loops: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        b, _, _, h, w = x.shape
        f0 = self.e0(x)
        s0 = self.s0_p(self.s0_z(f0).reshape(b, -1, h, w))
        f1 = self.e1(f0)
        s1 = self.s1_p(self.s1_z(f1).reshape(b, -1, h // 2, w // 2))
        f2 = self.e2(f1)
        s2 = self.s2_p(self.s2_z(f2).reshape(b, -1, h // 4, w // 4))
        f3 = self.e3(f2)
        bot = self.bot_p(f3.reshape(b, -1, h // 8, w // 8))
        bh, bw = bot.shape[-2], bot.shape[-1]
        tok = bot.flatten(2).transpose(1, 2)
        tok = self.looped_bot(tok, bh, bw, n_loops=n_loops)
        u3 = tok.transpose(1, 2).reshape(b, self.bot_w, bh, bw)
        return s0, s1, s2, u3


class ResUNetHybridLooped(nn.Module):
    """Middle-looped ResUNetHybrid segmentation model (~10.4M params, 6x recurrent bottleneck)."""

    def __init__(
        self,
        ch: tuple[int, int, int, int] = (24, 48, 96, 192),
        bot_w: int = 320,
        n_loops: int = 6,
        cell_layers: int = 1,
        heads: int = 8,
        mlp_ratio: float = 8 / 3,
        drop: float = 0.1,
        ls_init: float = 0.1,
        qk_norm: bool = True,
        step_dim: int = 128,
        max_loops: int = 16,
        bptt_steps: int | None = None,
        fast_stem: bool = False,
        stem_mode: str | None = None,
        rope_theta: float = 10000.0,
        out_ch: int = 1,
    ):
        super().__init__()
        self.encoder = ResUNetHybridLoopedEncoder(
            ch=ch,
            bot_w=bot_w,
            n_loops=n_loops,
            cell_layers=cell_layers,
            heads=heads,
            mlp_ratio=mlp_ratio,
            drop=drop,
            ls_init=ls_init,
            qk_norm=qk_norm,
            step_dim=step_dim,
            max_loops=max_loops,
            bptt_steps=bptt_steps,
            fast_stem=fast_stem,
            stem_mode=stem_mode,
            rope_theta=rope_theta,
        )
        self.decoder = ResUNetHybridDecoder(ch=ch, bot_w=bot_w, out_ch=out_ch)

    def forward(self, x: torch.Tensor, n_loops: int | None = None) -> torch.Tensor:
        out = self.decoder(*self.encoder(x, n_loops=n_loops))
        return out[:, 0] if out.shape[1] == 1 else out


__all__ = [
    "AdaLNLoopedRoPESwiGLUBlock",
    "DropPath",
    "LoopedBottleneck",
    "PreActResBlock2d",
    "PreActResBlock2p1d",
    "PreActResBlock3d",
    "PreActResBlockSpatial3d",
    "ResUNetHybridDeep",
    "ResUNetHybridDeepDecoder",
    "ResUNetHybridDeepEncoder",
    "ResUNetHybridLooped",
    "ResUNetHybridLoopedEncoder",
    "RoPESwiGLUBlockLS",
]
