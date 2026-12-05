"""Shared model construction and a restricted checkpoint interface."""

import json
from pathlib import Path

import torch

from rac.backbone import BackboneBranch
from rac.config import DEFAULTS, SLOTS_PER_DAY, validate_config
from rac.data.pack import load_pack, pack_dir
from rac.models.affine import CalendarAffine, SharedTemporalStem
from rac.models.gate import DEFAULT_MAX_NODES
from rac.models.rac import RACModel

CHECKPOINT_FORMAT_VERSION = 2


def resolve_device(name: str) -> torch.device:
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(name)
    if device.type not in ("cpu", "cuda"):
        raise ValueError("Use --device auto, cpu, cuda, or cuda:N")
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError(
            "CUDA was requested but is unavailable; use --device cpu or install a CUDA build"
        )
    return device


def open_pack(cfg: dict):
    subset, scenario = cfg["subset"], cfg["scenario"]
    path = pack_dir(subset, scenario, cfg.get("data_root"))
    pack = load_pack(path, cfg["seq_len"], cfg["horizon"], subset=subset, scenario=scenario)
    if pack.data.shape[1] > DEFAULT_MAX_NODES:
        raise ValueError(f"Pack exceeds the supported limit of {DEFAULT_MAX_NODES} sensors")
    return pack


def build_model(cfg: dict, device: torch.device | str = "cpu") -> RACModel:
    backbone = BackboneBranch(cfg)
    affine = SharedTemporalStem(CalendarAffine(SLOTS_PER_DAY), seq_len=cfg["seq_len"])
    return RACModel(
        affine,
        backbone,
        g_init=cfg["g_init"],
        feat_dim=cfg["feat_dim"],
        fit_hidden=cfg["fit_hidden"],
        horizon=cfg["horizon"],
        seq_len=cfg["seq_len"],
    ).to(device)


def write_json(path: Path, obj: dict) -> None:
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def save_checkpoint(path: Path, model: RACModel, cfg: dict, pack_signature: dict) -> None:
    torch.save(
        {
            "format_version": CHECKPOINT_FORMAT_VERSION,
            "model": model.state_dict(),
            "config": cfg,
            "pack_signature": pack_signature,
        },
        path,
    )


def read_checkpoint(path: Path) -> dict:
    # Never enable arbitrary pickle loading. Still use only trusted checkpoints.
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    if (
        not isinstance(ckpt, dict)
        or ckpt.get("format_version") != CHECKPOINT_FORMAT_VERSION
        or any(not isinstance(ckpt.get(k), dict) for k in ("model", "config", "pack_signature"))
        or ckpt["config"].keys() != DEFAULTS.keys()
    ):
        raise ValueError("Expected a RAC checkpoint produced by this release")
    ckpt["config"] = validate_config(ckpt["config"])
    return ckpt
