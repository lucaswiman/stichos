"""Nested 4³ subtoken mixing and a geometry-aware masked CT prediction head."""
import math

import torch
from torch import nn
from torch.nn import functional as F

from transformer_model import AttentionBlock, DECODER_DIM, DIM, VolumeTransformer, position_grid


class NestedEmbedding(nn.Module):
    """Mix eight disjoint measured 4³ cells inside each observed 8³ parent."""

    def __init__(self, width=48):
        super().__init__()
        self.input = nn.Linear(64, width)
        self.local = AttentionBlock(width, 4)
        self.merge = nn.Sequential(nn.LayerNorm(width), nn.Flatten(1), nn.Linear(8 * width, DIM))
        self.register_buffer("positions", position_grid((2, 2, 2), width, "cpu", (4, 4, 4)))

    def forward(self, voxels):
        b, n, _ = voxels.shape
        children = voxels.reshape(b * n, 2, 4, 2, 4, 2, 4)
        children = children.permute(0, 1, 3, 5, 2, 4, 6).reshape(b * n, 8, 64)
        x = self.input(children)
        return self.merge(self.local(x + self.positions.to(x.dtype))).reshape(b, n, DIM)


class NestedVolumeTransformer(VolumeTransformer):
    def __init__(self):
        # Build the same global blocks in the same RNG sequence as the plain encoder.
        super().__init__()
        self.embed = NestedEmbedding()


class Neighbourhood(nn.Module):
    """Nearest observed parents to each target on the physical 8-voxel lattice."""

    def __init__(self, task, shape, neighbours=16):
        super().__init__()
        axes = [torch.arange(n // 8, device=task.observed.device) for n in shape]
        grid = torch.stack(torch.meshgrid(*axes, indexing="ij"), dim=-1).reshape(-1, 3).float()
        distances = torch.cdist(grid[task.target], grid[task.observed])
        count = min(neighbours, len(task.observed))
        # Stable ordering gives reproducible treatment of tied distances at the boundary.
        index = distances.argsort(dim=-1, stable=True)[:, :count]
        self.register_buffer("index", index)
        self.register_buffer("squared_distance", distances.gather(1, index).square())
        self.register_buffer("target_pos", task.decoder_pos[1])
        self.register_buffer("observed_pos", task.decoder_pos[0])


class GeometricDecoder(nn.Module):
    """Shared learned target queries attend to nearby, globally contextualized measurements."""

    def __init__(self, output_dims, heads=3):
        super().__init__()
        self.heads = heads
        self.known = nn.Sequential(nn.LayerNorm(DIM), nn.Linear(DIM, DECODER_DIM))
        self.key_value = nn.Linear(DECODER_DIM, 2 * DECODER_DIM)
        self.query = nn.Linear(DECODER_DIM, DECODER_DIM)
        self.query_token = nn.Parameter(torch.zeros(1, 1, DECODER_DIM))
        self.distance_weight = nn.Parameter(torch.full((heads,), -1.0))
        self.project = nn.Linear(DECODER_DIM, DECODER_DIM)
        self.refine = nn.Sequential(nn.LayerNorm(DECODER_DIM), nn.Linear(DECODER_DIM, 2 * DECODER_DIM),
                                    nn.GELU(), nn.Linear(2 * DECODER_DIM, DECODER_DIM))
        self.output = nn.ModuleDict({name: nn.Sequential(nn.LayerNorm(DECODER_DIM),
                                                         nn.Linear(DECODER_DIM, n))
                                     for name, n in output_dims.items()})

    def forward(self, features, geometry, arm):
        b = len(features)
        d = DECODER_DIM // self.heads
        known = self.known(features)
        kv = self.key_value(known + geometry.observed_pos.to(known.dtype))
        qbase = self.query_token.to(known.dtype) + geometry.target_pos.to(known.dtype)
        q = self.query(qbase).reshape(1, -1, self.heads, d)
        kv = kv[:, geometry.index].reshape(b, len(geometry.index), -1, 2, self.heads, d)
        k, v = kv.unbind(3)
        logits = (k * q.unsqueeze(2)).sum(-1).float() / math.sqrt(d)
        bias = geometry.squared_distance[..., None] * F.softplus(self.distance_weight)
        weights = (logits - bias).softmax(dim=2).to(v.dtype)
        mixed = (weights[..., None] * v).sum(2).flatten(2)
        x = self.project(mixed) + qbase
        return self.output[arm](x + self.refine(x))
