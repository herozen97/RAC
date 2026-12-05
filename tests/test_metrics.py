import numpy as np
import pytest
import torch

from rac.metrics.masked import ProtocolMetrics, observed_mae


def test_pooled_metrics_match_reference_across_unequal_batches():
    raw = np.array(
        [[[0, 8], [10, 4], [3, 20]], [[7, 6], [14, 2], [0, 1]], [[-2, 9], [3, 16], [5, 6]]]
    )
    pred = raw + np.arange(raw.size).reshape(raw.shape) - 5
    mask = np.array(
        [[[1, 0], [0, 1], [0, 0]], [[1, 1], [0, 0], [0, 0]], [[1, 0], [1, 1], [0, 0]]], dtype=bool
    )
    pred, labels, valid = [torch.from_numpy(x) for x in ((pred - 2) / 4, (raw - 2) / 4, mask)]
    acc = ProtocolMetrics(horizon=3, mean=2, std=4)
    acc.update(pred[:2], labels[:2], valid[:2])
    acc.update(pred[2:], labels[2:], valid[2:])
    result = acc.result()
    error = np.abs(pred.numpy() * 4 + 2 - raw)
    tests = [(result["avg"], mask)]
    for h in range(3):
        step_mask = mask.copy()
        step_mask[:, :h] = False
        step_mask[:, h + 1 :] = False
        tests.append((result["horizons"][f"h{h + 1}"], step_mask))
    for summary, obs in tests:
        relative = obs & (np.abs(raw) >= 1.0)
        assert summary["n_valid"] == obs.sum()
        assert summary["n_mape"] == relative.sum()
        if obs.any():
            assert summary["MAE"] == pytest.approx(error[obs].mean())
            assert summary["RMSE"] == pytest.approx(np.sqrt((error[obs] ** 2).mean()))
            assert summary["MAPE"] == pytest.approx(
                (error[relative] / np.abs(raw[relative])).mean()
            )
        else:
            assert summary["MAE"] is summary["RMSE"] is summary["MAPE"] is None


def test_valid_zero_target_and_empty_mask():
    pred = torch.tensor([[[2.0, 20.0]]])
    target = torch.zeros_like(pred)
    mask = torch.tensor([[[True, False]]])
    assert observed_mae(pred, target, mask).item() == 2.0
    assert observed_mae(pred, target, ~torch.ones_like(mask)).item() == 0.0
    acc = ProtocolMetrics(horizon=1, mean=0.0, std=1.0)
    with pytest.raises(ValueError, match="No observed targets"):
        acc.result()
    acc.update(pred, target, mask)
    assert acc.result()["horizons"]["h1"] == dict(MAE=2.0, RMSE=2.0, MAPE=None, n_valid=1, n_mape=0)


def test_nonfinite_observed_error_is_rejected():
    pred = torch.tensor([[[float("inf"), 3.0]]])
    target = torch.zeros_like(pred)
    acc = ProtocolMetrics(horizon=1, mean=0, std=1)
    acc.update(pred, target, torch.tensor([[[False, True]]]))
    assert acc.result()["avg"]["MAE"] == 3
    with pytest.raises(ValueError, match="Non-finite evaluation errors"):
        acc.update(pred, target, torch.ones_like(pred, dtype=torch.bool))
