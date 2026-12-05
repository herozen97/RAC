"""Configuration shared by training, evaluation and the example scripts."""

from pathlib import Path

import yaml

SCENARIOS = {
    "s_clean": ((2018,), 2019),
    "s_large": ((2018, 2019), 2021),
    "s_covid": ((2018, 2019), 2020),
}
SUBSETS = ("sd", "gba", "gla")
SLOTS_PER_DAY = 96
DEFAULTS = {
    "subset": "sd",
    "scenario": "s_clean",
    "epochs": 50,
    "batch_size": 48,
    "seed": 42,
    "lrate": 0.002,
    "wdecay": 1e-5,
    "clip_grad_value": 5.0,
    "g_init": 0.35,
    "balance_w": 0.005,
    "fit_hidden": 128,
    "feat_dim": 64,
    "seq_len": 12,
    "horizon": 12,
    "num_layer": 4,
    "model_dim": 64,
    "prompt_dim": 32,
    "kernel_size": 3,
    "hid_dim": 256,
    "core": 16,
    "head": 8,
}
POSITIVE_INTS = (
    "epochs",
    "batch_size",
    "seq_len",
    "horizon",
    "num_layer",
    "fit_hidden",
    "feat_dim",
    "model_dim",
    "prompt_dim",
    "kernel_size",
    "hid_dim",
    "core",
    "head",
)


def build_config(path: Path | None = None, **overrides) -> dict:
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) if path else {}
    if raw is None:
        raw = {}
    if not isinstance(raw, dict):
        raise ValueError("Config must be a YAML mapping")
    return validate_config({**raw, **{k: v for k, v in overrides.items() if v is not None}})


def validate_config(raw: dict) -> dict:
    unknown = raw.keys() - DEFAULTS.keys() - {"data_root"}
    if unknown:
        raise ValueError(f"Unknown configuration keys: {', '.join(sorted(map(str, unknown)))}")
    cfg = DEFAULTS | raw
    if cfg["subset"] not in SUBSETS or cfg["scenario"] not in tuple(SCENARIOS):
        raise ValueError("Unknown LargeST subset or scenario")
    for key in POSITIVE_INTS:
        if type(cfg[key]) is not int or cfg[key] <= 0:
            raise ValueError(f"{key} must be a positive integer")
    if cfg["kernel_size"] % 2 == 0 or (cfg["model_dim"] + 2 * cfg["prompt_dim"]) % cfg["head"]:
        raise ValueError("kernel_size must be odd, and feature width must be divisible by head")
    if type(cfg["seed"]) is not int or not 0 <= cfg["seed"] < 2**32:
        raise ValueError("seed must be an integer in [0, 2**32)")
    for key in ("lrate", "clip_grad_value", "g_init", "balance_w", "wdecay"):
        value = cfg[key]
        if type(value) not in (int, float) or not 0 <= value < float("inf"):
            raise ValueError(f"{key} must be a finite nonnegative number")
        if key in ("lrate", "clip_grad_value", "g_init") and value == 0:
            raise ValueError(f"{key} must be positive")
    if cfg["g_init"] >= 1:
        raise ValueError("g_init must be in (0, 1)")
    if cfg.get("data_root") is not None and not isinstance(cfg["data_root"], (Path, str)):
        raise ValueError("data_root must be a path string")
    return cfg
