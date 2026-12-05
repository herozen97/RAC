"""Feature fusion φ(I, F) → residual in representation space."""

from __future__ import annotations

import torch
import torch.nn as nn


class FusePhi(nn.Module):
    def __init__(self, in_dim: int, feat_dim: int):
        super().__init__()
        self.proj_f = nn.Linear(feat_dim, in_dim)
        self.mlp = nn.Sequential(
            nn.Linear(in_dim * 2, in_dim),
            nn.GELU(),
            nn.Linear(in_dim, in_dim),
        )
        # Lazy residual in representation space: Δ≈0 at init ⇒ H≈I.
        # Note: Dec(I) is generally nonzero, so ŷ ≠ ŷ_stem at step 0 unless
        # the decoder itself is also zero-initialized (this release does not).
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)

    def forward(self, residual: torch.Tensor, features: torch.Tensor) -> torch.Tensor:
        projected = self.proj_f(features)
        return self.mlp(torch.cat([residual, projected], dim=-1))
