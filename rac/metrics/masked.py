"""Masked training and per-horizon evaluation in original flow units."""

import math

import torch


def observed_mae(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Mask explicitly, including valid zero-flow targets; an empty mask gives zero."""
    return torch.where(mask, (pred - target).abs(), 0.0).sum() / mask.sum().clamp_min(1)


class ProtocolMetrics:
    """Pool valid observations, not batch means; report every forecast step."""

    def __init__(self, horizon: int, mean: float, std: float):
        self.mean = mean
        self.std = std
        self.totals = torch.zeros((5, horizon), dtype=torch.float64)

    def update(self, pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> None:
        if pred.ndim != 3 or pred.shape != target.shape or pred.shape != mask.shape:
            raise ValueError("Expected matching prediction, target and mask shapes (B, H, N)")
        if pred.shape[1] != self.totals.shape[1]:
            raise ValueError("Prediction horizon does not match the metric accumulator")
        # Detach and reduce within a batch instead of concatenating all forecasts.
        pred = pred.detach().float()
        target = target.to(device=pred.device, dtype=torch.float32) * self.std + self.mean
        mask = mask.to(device=pred.device, dtype=torch.bool)
        error = (pred * self.std + self.mean - target).abs()
        error = torch.where(mask, error, 0.0)
        if not torch.isfinite(error).all():
            raise ValueError("Non-finite evaluation errors at observed cells")
        mape_mask = mask & (target.abs() >= 1.0)
        rel_error = torch.where(mape_mask, error / target.abs().clamp_min(1.0), 0.0)
        rows = (error, error.square(), mask, rel_error, mape_mask)
        totals = torch.stack([row.sum(dim=(0, 2), dtype=torch.float64) for row in rows])
        self.totals += totals.cpu()

    @staticmethod
    def _summary(values) -> dict:
        ae, se, count, pe, pe_count = map(float, values)
        return {
            "MAE": ae / count if count else None,
            "RMSE": math.sqrt(se / count) if count else None,
            "MAPE": pe / pe_count if pe_count else None,
            "n_valid": int(count),
            "n_mape": int(pe_count),
        }

    def result(self) -> dict:
        if not self.totals[2].sum():
            raise ValueError("No observed targets in this split")
        return {
            "horizons": {f"h{i}": self._summary(v) for i, v in enumerate(self.totals.T, start=1)},
            "avg": self._summary(self.totals.sum(dim=1)),
        }


@torch.inference_mode()
def evaluate(model, loader, pack, cfg: dict, device: torch.device) -> dict:
    model.eval()
    metrics = ProtocolMetrics(cfg["horizon"], pack.mean, pack.std)
    for batch in loader:
        prediction, _ = model(batch["x"].to(device))
        metrics.update(prediction, batch["y"], batch["obs_mask"])
    return metrics.result()
