import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from rac.config import DEFAULTS
from rac.runtime import CHECKPOINT_FORMAT_VERSION, read_checkpoint

ROOT = Path(__file__).resolve().parents[1]


def cli(*args, ok=True):
    env = os.environ | {"OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"}
    proc = subprocess.run(
        [sys.executable, *map(str, args)],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=90,
    )
    if ok:
        assert proc.returncode == 0, proc.stdout + "\n" + proc.stderr
    else:
        assert proc.returncode != 0, proc.stdout
    return proc


@pytest.fixture(scope="module")
def toy_root(tmp_path_factory):
    root = tmp_path_factory.mktemp("toy")
    assert "synthetic fixture" in cli("scripts/make_toy_pack.py", "--data-root", root).stdout
    check = json.loads(cli("-m", "rac.data.check", "--data-root", root).stdout)
    assert check["signature"]["shape"] == [156, 5, 3]
    return root


def test_train_evaluate_and_check_fingerprint(toy_root, tmp_path):
    out = tmp_path / "run"
    cli(
        "-m",
        "rac.train",
        "--config",
        "configs/smoke.yaml",
        "--data-root",
        toy_root,
        "--device",
        "cpu",
        "--output-dir",
        out,
    )
    run = json.loads((out / "run.json").read_text())
    metrics = json.loads((out / "metrics.json").read_text())
    args = ("-m", "rac.eval", "--ckpt", out / "best.pt", "--data-root", toy_root, "--device", "cpu")
    evaluation = json.loads(cli(*args, "--batch-size", 3).stdout)
    assert metrics["best_epoch"] == 1
    assert metrics["test"]["horizons"].keys() == {f"h{h}" for h in range(1, 13)}
    assert evaluation["synthetic"] is True and run["synthetic"] is True
    assert evaluation["pack_signature"] == run["pack_signature"]
    assert "data_root" not in run["config"]
    ckpt = read_checkpoint(out / "best.pt")
    assert ckpt["format_version"] == CHECKPOINT_FORMAT_VERSION
    assert ckpt["config"] == run["config"]
    assert any(name.startswith("backbone.") for name in ckpt["model"])
    for h, ref in metrics["test"]["horizons"].items():
        for key in ("MAE", "RMSE", "MAPE"):
            assert evaluation["test"]["horizons"][h][key] == pytest.approx(ref[key], rel=2e-6)
        assert evaluation["test"]["horizons"][h]["n_valid"] == ref["n_valid"]
    # Change only the metadata bytes; even that changes the fingerprint.
    metadata = toy_root / "sd" / "s_clean" / "LATEST" / "split_meta.json"
    before = metadata.read_bytes()
    try:
        metadata.write_bytes(before + b"\n")
        assert "Pack signature differs" in cli(*args, ok=False).stderr
    finally:
        metadata.write_bytes(before)


@pytest.mark.parametrize(
    "overrides", [{"format_version": 1}, {"config": DEFAULTS | {"unsupported": True}}]
)
def test_checkpoint_rejects_unsupported_schema(tmp_path, overrides):
    path = tmp_path / "unsupported.pt"
    ckpt = dict(
        format_version=CHECKPOINT_FORMAT_VERSION, model={}, config=DEFAULTS, pack_signature={}
    )
    torch.save(ckpt | overrides, path)
    with pytest.raises(ValueError, match="checkpoint produced by this release"):
        read_checkpoint(path)


def test_old_checkpoint_structure_is_rejected(tmp_path):
    path = tmp_path / "old_format.pt"
    torch.save({"model": {"x": torch.zeros(2)}, "epoch": 2}, path)
    with pytest.raises(ValueError, match="checkpoint produced by this release"):
        read_checkpoint(path)
