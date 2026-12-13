"""Fuse 2 m pair context with diagonal attention on a 1 m comparison grid."""

import torch
from torch import nn
from torch.nn import functional as F

from region_attention import LocalDiagonalAttention, WIDTH


class MultiscaleRegionEvidence(nn.Module):
    """Use both physical resolutions when scoring each A/B region pair."""

    def __init__(self, dropout=.1):
        super().__init__()
        width = 16
        self.coarse_projection = nn.Linear(WIDTH, width)
        self.fine_projection = nn.Linear(WIDTH, width)
        self.fine_attention = LocalDiagonalAttention(width, dropout=dropout)
        self.score = nn.Linear(width, 1)
        nn.init.zeros_(self.score.weight)
        nn.init.zeros_(self.score.bias)

    def forward(self, coarse, fine, a_pad, b_pad):
        a_parent = torch.arange(fine.shape[2], device=fine.device) // 2
        b_parent = torch.arange(fine.shape[1], device=fine.device) // 2
        context = self.coarse_projection(coarse)
        grid = self.fine_projection(fine) + context[:, b_parent[:, None], a_parent[None, :]]
        grid = self.fine_attention(grid, a_pad, b_pad)
        valid = ~b_pad[:, :, None] & ~a_pad[:, None, :]
        fine_score = (2. * self.score(grid).squeeze(-1).tanh()).masked_fill(~valid, 0.)

        pool_a = F.one_hot(a_parent, num_classes=coarse.shape[2]).to(fine.dtype)[None]
        pool_b = F.one_hot(b_parent, num_classes=coarse.shape[1]).to(fine.dtype)[None]
        pool_a = pool_a.masked_fill(a_pad[..., None], 0.)
        pool_b = pool_b.masked_fill(b_pad[..., None], 0.)
        count = pool_b.sum(dim=1)[..., None] * pool_a.sum(dim=1)[:, None, :]
        coarse_delta = (pool_b.transpose(1, 2) @ fine_score @ pool_a) / count.clamp_min(1.)
        # Center the fine contribution so the pooled score is counted only once.
        fine_delta = fine_score - coarse_delta[:, b_parent[:, None], a_parent[None, :]]
        return coarse_delta, fine_delta.masked_fill(~valid, 0.)
