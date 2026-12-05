"""Read and validate a split pack without loading it once per split."""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np

SPLITS = ("train", "val", "test")
PACK_FILES = ("his.npz", *(f"idx_{key}.npy" for key in SPLITS))


def pack_dir(subset: str, scenario: str, root: str | Path | None = None) -> Path:
    path = Path(root or os.environ.get("RAC_DATA_ROOT") or "data/largest").expanduser()
    direct = path / subset / scenario
    latest = direct / "LATEST"
    return (
        direct if not (latest / "his.npz").is_file() and (direct / "his.npz").is_file() else latest
    )


@dataclass
class ProtocolPack:
    data: np.ndarray
    mask: np.ndarray
    mean: float
    std: float
    indices: dict[str, np.ndarray]
    metadata: dict
    source: Path

    def signature(self) -> dict:
        """Record file identity, not proof of the data source or split protocol."""
        files = [*PACK_FILES]
        if (self.source / "split_meta.json").is_file():
            files.append("split_meta.json")
        hashes = {}
        for name in files:
            with (self.source / name).open("rb") as stream:
                hashes[name] = hashlib.file_digest(stream, "sha256").hexdigest()
        return {
            "file_sha256": hashes,
            "shape": list(self.data.shape),
            "mean": self.mean,
            "std": self.std,
            "split_counts": {k: len(v) for k, v in self.indices.items()},
            "index_sha256": {
                k: hashlib.sha256(v.astype("<i8", copy=False).tobytes()).hexdigest()
                for k, v in self.indices.items()
            },
            "sensor_order_sha256": self.metadata.get("sensor_order_sha256"),
        }


def load_pack(
    path: Path,
    lookback: int = 12,
    horizon: int = 12,
    *,
    subset: str | None = None,
    scenario: str | None = None,
) -> ProtocolPack:
    if lookback <= 0 or horizon <= 0:
        raise ValueError("Lookback and horizon must be positive")
    for name in PACK_FILES:
        if not (path / name).is_file():
            raise FileNotFoundError(f"Missing {path / name}. See docs/DATA.md for the pack layout.")
    with np.load(path / "his.npz", allow_pickle=False) as arrays:
        data = arrays["data"]
        if data.dtype.kind != "f":
            raise ValueError("data must contain floating-point values")
        data = data.astype(np.float32, copy=False)
        mask = arrays["obs_mask"]
        mean, std = (_load_scalar(arrays[key], key) for key in ("mean", "std"))
    if data.ndim != 3 or data.shape[-1] != 3 or not data.shape[1]:
        raise ValueError("data must be (timestamps, sensors, 3) with at least one sensor")
    if mask.shape != data.shape[:2] or mask.dtype.kind not in "buif":
        raise ValueError("obs_mask must be a numeric/bool array of shape (timestamps, sensors)")
    if np.float32(std) <= 0:
        raise ValueError("Normalization needs positive std")
    # Bounded scratch space, including on the largest regional pack.
    observed_timesteps = np.empty(len(data), dtype=np.bool_)
    for i in range(0, len(data), 1024):
        block, obs = data[i : i + 1024], mask[i : i + 1024]
        flow, calendar = block[..., 0], block[..., 1:]
        if not np.all((obs == 0) | (obs == 1)):
            raise ValueError("obs_mask must be binary")
        if np.isinf(flow).any() or (np.isnan(flow) & (obs == 1)).any():
            raise ValueError("Flow must be finite at observed cells (no Inf anywhere)")
        if not np.all((calendar >= 0) & (calendar < 1)):
            raise ValueError("Calendar channels must be finite and in [0, 1)")
        observed_timesteps[i : i + len(block)] = obs.any(axis=1)
    meta_path = path / "split_meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.is_file() else {}
    if not isinstance(meta, dict):
        raise ValueError("split_meta.json must contain a JSON object")
    expected = dict(
        lookback=lookback, horizon=horizon, n_nodes=data.shape[1], subset=subset, scenario=scenario
    )
    for key, value in expected.items():
        if value is not None and key in meta and meta[key] != value:
            raise ValueError(f"split_meta.json {key}={meta[key]} does not match {value}")
    # Verify that each split has at least one scorable target without allocating
    # a (windows, horizon, sensors) copy of the data.
    observed_prefix = np.r_[0, observed_timesteps.cumsum(dtype=np.int64)]
    indices = {}
    prev = None
    for split in SPLITS:
        idx = np.load(path / f"idx_{split}.npy", allow_pickle=False)
        if idx.ndim != 1 or not idx.size or idx.dtype.kind not in "iu":
            raise ValueError(f"{split} anchors must be a nonempty 1D integer array")
        if np.any(idx < lookback - 1) or np.any(idx >= len(data) - horizon):
            raise ValueError(f"{split} anchors have out-of-range windows")
        if np.any(idx[1:] <= idx[:-1]):
            raise ValueError(f"{split} anchors must be unique and strictly increasing")
        if prev is not None and int(idx[0]) < prev + horizon:
            raise ValueError(f"{split} target timestamps overlap or predate the preceding split")
        prev = int(idx[-1])
        idx = idx.astype(np.int64, copy=False)
        if not np.any(observed_prefix[idx + horizon + 1] > observed_prefix[idx + 1]):
            raise ValueError(f"{split} windows contain no observed targets")
        indices[split] = idx
    return ProtocolPack(data, mask.astype(np.bool_, copy=False), mean, std, indices, meta, path)


def _load_scalar(array: np.ndarray, key: str) -> float:
    if array.size != 1 or array.dtype.kind not in "iuf":
        raise ValueError(f"{key} must be a numeric scalar")
    value = float(array.item())
    if not np.isfinite(value) or abs(value) > float(np.finfo(np.float32).max):
        raise ValueError(f"{key} must be finite in float32")
    return value


def write_pack(
    path: Path,
    data: np.ndarray,
    mask: np.ndarray,
    mean: float,
    std: float,
    indices: dict[str, np.ndarray],
    metadata: dict,
) -> None:
    """Write a new pack, never replace an existing directory."""
    path.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(path / "his.npz", data=data, obs_mask=mask, mean=mean, std=std)
    for split in SPLITS:
        np.save(path / f"idx_{split}.npy", indices[split], allow_pickle=False)
    (path / "split_meta.json").write_text(
        json.dumps(metadata, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
