"""Node-level fit features (not a full prediction head)."""

from __future__ import annotations

import torch
import torch.nn as nn


class FitFeat(nn.Module):
    def __init__(
        self, seq_len: int = 12, hidden: int = 128, feat_dim: int = 64, n_groups: int = 64
    ):
        super().__init__()
        self.n_groups = n_groups
        self.enc = nn.Sequential(
            nn.Linear(seq_len, hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Linear(hidden, feat_dim),
        )
        self.mix = nn.Parameter(torch.tensor(-2.0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        flow = x[..., 0]
        b, steps, n = flow.shape
        device, dtype = flow.device, flow.dtype
        local = self.enc(flow.permute(0, 2, 1))
        gids = (torch.arange(n, device=device) % self.n_groups).long()
        gsum = torch.zeros(b, steps, self.n_groups, device=device, dtype=dtype)
        gcnt = torch.zeros(b, steps, self.n_groups, device=device, dtype=dtype)
        idx = gids.view(1, 1, n).expand(b, steps, n)
        gsum.scatter_add_(2, idx, flow)
        gcnt.scatter_add_(2, idx, torch.ones_like(flow))
        gmean = gsum / gcnt.clamp_min(1.0)
        pooled = gmean.gather(2, idx)
        pool = self.enc(pooled.permute(0, 2, 1))
        a = torch.sigmoid(self.mix)
        return (1.0 - a) * local + a * pool
