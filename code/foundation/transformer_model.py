"""3D patch transformer for CT completion and dense ink transfer."""
import math

import torch
from torch import nn
from torch.nn import functional as F


PATCH = 8
DIM = 192
DEPTH = 6
HEADS = 6
DECODER_DIM = 96


def patchify(x, patch_shape=(8, 8, 8)):
    """Group a single-channel volume into z-y-x ordered tokens and voxels."""
    b, c, z, y, w = x.shape
    pz, py, px = patch_shape
    if c != 1 or any(v % p for v, p in zip((z, y, w), patch_shape)):
        raise ValueError(f"Volume shape {x.shape} is incompatible with {patch_shape}")
    grouped = x.reshape(b, z // pz, pz, y // py, py, w // px, px)
    return grouped.permute(0, 1, 3, 5, 2, 4, 6).reshape(b, -1, pz * py * px)


def position_grid(grid, dim, device, patch_shape=(8, 8, 8)):
    axes = [(torch.arange(n, device=device, dtype=torch.float32) - (n - 1) / 2) * (p / PATCH)
            for n, p in zip(grid, patch_shape)]
    xyz = torch.stack(torch.meshgrid(*axes, indexing="ij"), dim=-1).reshape(-1, 3, 1)
    frequencies = torch.exp(torch.arange(dim // 6, device=device) * (-math.log(10000) / (dim // 6)))
    angles = xyz * frequencies
    return torch.cat((angles.sin(), angles.cos()), dim=-1).reshape(1, -1, dim)


class AttentionBlock(nn.Module):
    def __init__(self, dim, heads):
        super().__init__()
        self.heads = heads
        self.attn_norm = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, 3 * dim)
        self.project = nn.Linear(dim, dim)
        self.mlp_norm = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(nn.Linear(dim, 4 * dim), nn.GELU(approximate="tanh"), nn.Linear(4 * dim, dim))

    def forward(self, x):
        b, n, dim = x.shape
        qkv = self.qkv(self.attn_norm(x)).reshape(b, n, 3, self.heads, dim // self.heads)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind()
        mixed = F.scaled_dot_product_attention(q, k, v)
        x = x + self.project(mixed.transpose(1, 2).reshape(b, n, dim))
        return x + self.mlp(self.mlp_norm(x))


class VolumeTransformer(nn.Module):
    def __init__(self, patch_shape=(8, 8, 8)):
        super().__init__()
        self.patch_shape = patch_shape
        self.embed = nn.Linear(math.prod(patch_shape), DIM)
        self.blocks = nn.Sequential(*(AttentionBlock(DIM, HEADS) for _ in range(DEPTH)))
        self.norm = nn.LayerNorm(DIM)

    def encode(self, tokens, positions):
        x = self.embed(tokens)
        return self.norm(self.blocks(x + positions.to(x.dtype)))

    def forward(self, x):
        grid = tuple(v // p for v, p in zip(x.shape[2:], self.patch_shape))
        return self.encode(patchify(x, self.patch_shape), position_grid(grid, DIM, x.device, self.patch_shape))


class ReconstructionDecoder(nn.Module):
    def __init__(self, output_dim):
        super().__init__()
        self.project = nn.Linear(DIM, DECODER_DIM)
        self.mask_token = nn.Parameter(torch.zeros(1, 1, DECODER_DIM))
        self.blocks = nn.Sequential(*(AttentionBlock(DECODER_DIM, 3) for _ in range(2)))
        self.output = nn.Sequential(nn.LayerNorm(DECODER_DIM), nn.Linear(DECODER_DIM, output_dim))

    def forward(self, features, observed_positions, target_positions):
        x = self.project(features)
        known = x + observed_positions.to(x.dtype)
        queries = (self.mask_token.to(x.dtype) + target_positions.to(x.dtype)).expand(x.shape[0], -1, -1)
        mixed = self.blocks(torch.cat((known, queries), dim=1))
        return self.output(mixed[:, known.shape[1]:])
