"""Calendar / temporal affine stem for RAC."""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class CalendarAffine(nn.Module):
    """Time-of-day / day-of-week conditioned affine on the flow channel."""

    def __init__(self, tod_size: int = 96, dow_size: int = 7, hidden: int = 32):
        super().__init__()
        self.tod_size = tod_size
        self.dow_size = dow_size
        self.tod_emb = nn.Embedding(tod_size, hidden)
        self.dow_emb = nn.Embedding(dow_size, hidden)
        self.mlp = nn.Sequential(
            nn.Linear(hidden * 2, hidden),
            nn.GELU(),
            nn.Linear(hidden, 2),
        )
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        flow = x[..., 0:1]
        tod = x[..., 1]
        dow = x[..., 2]
        tod_idx = (tod.clamp(0, 0.999) * self.tod_size).long().clamp(0, self.tod_size - 1)
        dow_idx = (dow.clamp(0, 0.999) * self.dow_size).long().clamp(0, self.dow_size - 1)
        te = self.tod_emb(tod_idx[:, -1, :])
        de = self.dow_emb(dow_idx[:, -1, :])
        wb = self.mlp(torch.cat([te, de], dim=-1))
        w = (F.softplus(wb[..., 0:1]) + 0.5).unsqueeze(1)
        b = wb[..., 1:2].unsqueeze(1)
        return torch.cat([w * flow + b, x[..., 1:]], dim=-1)


class SharedTemporalStem(nn.Module):
    """Shallow shared temporal residual on flow; wraps CalendarAffine (or identity)."""

    def __init__(self, affine: Optional[nn.Module], seq_len: int = 12, hidden: int = 32):
        super().__init__()
        self.affine = affine
        self.net = nn.Sequential(
            nn.Linear(seq_len, hidden),
            nn.GELU(),
            nn.Linear(hidden, seq_len),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.affine is not None:
            x = self.affine(x)
        flow = x[..., 0]
        delta = self.net(flow.permute(0, 2, 1)).permute(0, 2, 1)
        return torch.cat([(flow + delta).unsqueeze(-1), x[..., 1:]], dim=-1)
