"""Monotonic horizon gate with mild node modulation."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

# Allocate sensor scales by input column; keep the sensor order fixed.
DEFAULT_MAX_NODES = 16384


class StructureGate(nn.Module):
    """g(h, n) with monotonic cumulative softplus on horizons."""

    def __init__(
        self,
        horizon: int = 12,
        node_dim: int = 16,
        max_nodes: int = DEFAULT_MAX_NODES,
        g_init: float = 0.35,
    ):
        super().__init__()
        self.horizon = horizon
        self.max_nodes = int(max_nodes)
        self.node_emb = nn.Embedding(self.max_nodes, node_dim)
        self.hz_raw = nn.Parameter(torch.zeros(horizon))
        nn.init.constant_(self.hz_raw, math.log(math.expm1(max(g_init, 1e-3))))

    def forward(self, n_nodes: int, device, dtype) -> torch.Tensor:
        if n_nodes > self.max_nodes:
            raise ValueError(
                f"n_nodes={n_nodes} exceeds StructureGate.max_nodes={self.max_nodes}; "
                "increase max_nodes when constructing RACModel / StructureGate"
            )
        n_ids = torch.arange(n_nodes, device=device)
        zn = self.node_emb(n_ids)
        w = F.softplus(self.hz_raw)
        c = torch.cumsum(w, dim=0)
        g = (c / (c[-1] + 1e-6)).view(1, self.horizon, 1)
        node_scale = torch.sigmoid(zn.mean(-1)).view(1, 1, n_nodes)
        return (g * (0.5 + 0.5 * node_scale)).to(dtype=dtype)
