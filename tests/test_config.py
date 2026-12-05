from pathlib import Path

import pytest

from rac.config import DEFAULTS, build_config, validate_config


def test_default_yaml_matches_code_defaults():
    assert build_config() == DEFAULTS
    assert build_config(Path("configs/default.yaml")) == DEFAULTS


@pytest.mark.parametrize(
    ("override", "message"),
    [
        ({"batchsize": 2}, "Unknown configuration"),
        ({"batch_size": False}, "batch_size"),
        ({"head": 3}, "divisible"),
        ({"kernel_size": 2}, "odd"),
        ({"scenario": ["s_clean"]}, "Unknown LargeST"),
        ({"unknown_option": 1}, "Unknown configuration keys: unknown_option"),
        ({"lrate": "0.1"}, "lrate"),
        ({"balance_w": float("nan")}, "balance_w"),
        ({"seed": -1}, "seed"),
    ],
)
def test_invalid_config(override, message):
    with pytest.raises(ValueError, match=message):
        validate_config(override)


def test_config_override_and_invalid_yaml(tmp_path):
    path = tmp_path / "run.yaml"
    path.write_text("seed: 45\nbatch_size: 16\n", encoding="utf-8")
    cfg = build_config(path, seed=42, batch_size=None)
    assert cfg["seed"] == 42
    assert cfg["batch_size"] == 16
    path.write_text("[42, 16]\n", encoding="utf-8")
    with pytest.raises(ValueError, match="YAML mapping"):
        build_config(path)
