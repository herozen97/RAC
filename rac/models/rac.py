"""RAC: Robust Additive Correction for traffic forecasting."""

from __future__ import annotations

import torch
import torch.nn as nn

from rac.backbone import BackboneBranch
from rac.models.fit_feat import FitFeat
from rac.models.fuse import FusePhi
from rac.models.gate import DEFAULT_MAX_NODES, StructureGate


class RACModel(nn.Module):
    """Combine a base forecast and a gated residual prediction.

    ŷ = ŷ_stem + g ⊙ Dec(I + φ(I, F))
    """

    def __init__(
        self,
        affine: nn.Module,
        backbone: BackboneBranch,
        g_init: float = 0.35,
        feat_dim: int = 64,
        fit_hidden: int = 128,
        horizon: int = 12,
        seq_len: int = 12,
        max_nodes: int = DEFAULT_MAX_NODES,
    ):
        super().__init__()
        self.affine = affine
        self.backbone = backbone
        self.fit_feat = FitFeat(seq_len=seq_len, hidden=fit_hidden, feat_dim=feat_dim)
        self.phi = FusePhi(backbone.in_dim, feat_dim)
        # Zero-init lives in FusePhi (φ), not in the backbone decoder — see fuse.py.
        self.gate = StructureGate(horizon=horizon, g_init=g_init, max_nodes=max_nodes)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        shared = self.affine(x) if self.affine is not None else x
        base, residual = self.backbone(shared)
        features = self.fit_feat(shared)
        fused = residual + self.phi(residual, features)
        correction = self.backbone.decode(fused)
        gate = self.gate(correction.shape[-1], correction.device, correction.dtype)
        return base + gate * correction, gate.mean()
