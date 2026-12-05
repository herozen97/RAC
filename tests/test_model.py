from pathlib import Path

import torch

from rac.config import build_config
from rac.runtime import build_model


def make_inputs(n_nodes=5):
    gen = torch.Generator().manual_seed(11)
    x = torch.rand(3, 12, n_nodes, 3, generator=gen)
    x[1, ..., 0] = 40 * x[1, ..., 0] - 20
    x[2, ..., 0] = -7 * x[2, ..., 0] + 2
    return x


def test_sample_independence_in_eval():
    torch.manual_seed(7)
    cfg = build_config(Path("configs/smoke.yaml"))
    x = make_inputs(n_nodes=68)  # multiple sensors in some fitting-feature groups
    model = build_model(cfg).eval()
    with torch.inference_mode():
        # Activate the fitting-feature path, which is inactive at initialization.
        model.phi.mlp[-1].weight.normal_(std=0.1)
        alone, _ = model(x[:1])
        paired, _ = model(x[:2])
        other_neighbor, _ = model(x[[0, 2]])
        reordered, _ = model(x[[2, 1, 0]])
        torch.testing.assert_close(alone[0], paired[0], atol=2e-6, rtol=1e-5)
        torch.testing.assert_close(paired[0], other_neighbor[0], atol=2e-6, rtol=1e-5)
        torch.testing.assert_close(alone[0], reordered[2], atol=2e-6, rtol=1e-5)


def test_additive_forecast_and_fusion_initialization():
    cfg = build_config(Path("configs/smoke.yaml"))
    x = make_inputs()
    model = build_model(cfg).eval()
    with torch.inference_mode():
        backbone = model.backbone
        shared = model.affine(x)
        embedded, encoded, base = backbone.base_predictor(shared)
        gap = embedded - backbone.reconstruct(encoded)
        residual = backbone.residual_encoder(gap.transpose(1, -1)).transpose(1, -1)
        base_out, residual_out = backbone(shared)
        torch.testing.assert_close(base_out, base.squeeze(-1))
        torch.testing.assert_close(residual_out, residual.squeeze(1))
        features = model.fit_feat(shared)
        delta = model.phi(residual_out, features)
        assert torch.count_nonzero(delta) == 0
        decoded = backbone.decoder(residual).transpose(1, -1).squeeze(-1)
        g = model.gate(x.shape[2], x.device, x.dtype)
        assert g.shape == (1, 12, 5)
        assert torch.all(g.diff(dim=1) >= 0) and torch.all((g > 0) & (g < 1))
        prediction, mean_gate = model(x)
        torch.testing.assert_close(prediction, base.squeeze(-1) + g * decoded)
        torch.testing.assert_close(mean_gate, g.mean())


def test_all_trainable_parameters_participate_in_full_rac():
    model = build_model(build_config(Path("configs/smoke.yaml")))
    prediction, gate_mean = model(make_inputs())
    (prediction.square().mean() + gate_mean).backward()
    assert not [p for p, value in model.named_parameters() if value.grad is None]
