import json

import numpy as np
import pytest

from rac.data.dataset import WindowDataset
from rac.data.pack import load_pack, pack_dir, write_pack


@pytest.fixture
def source_pack(tmp_path):
    path = tmp_path / "sd" / "s_clean" / "LATEST"
    data = np.empty((24, 2, 3), dtype=np.float32)
    data[..., 0] = np.arange(48).reshape(24, 2)
    data[..., 1] = (np.arange(24) / 96)[:, None]
    data[..., 2] = 3 / 7
    mask = np.ones((24, 2), dtype=bool)
    mask[0, 0] = False  # finite placeholder in history
    data[0, 0, 0] = 123.0
    mask[2, 1] = False
    data[2, 1, 0] = np.nan
    write_pack(
        path,
        data,
        mask,
        15.0,
        4.0,
        {"train": np.arange(1, 5), "val": np.arange(9, 11), "test": np.arange(17, 21)},
        {"lookback": 2, "horizon": 2, "n_nodes": 2, "subset": "sd", "scenario": "s_clean"},
    )
    return path


def test_slices_and_missing_flow(source_pack):
    pack = load_pack(source_pack, 2, 2)
    batch = WindowDataset(pack, "train", 2, 2)[0]
    np.testing.assert_array_equal(batch["x"][..., 0], [[0, 1], [2, 3]])
    np.testing.assert_array_equal(batch["x"][..., 1:], pack.data[:2, :, 1:])
    np.testing.assert_array_equal(batch["y"], [[4, 0], [6, 7]])
    np.testing.assert_array_equal(batch["obs_mask"], [[True, False], [True, True]])
    assert pack.data[0, 0, 0] == 123.0  # dataset copies before imputing
    assert pack.signature()["split_counts"] == {"train": 4, "val": 2, "test": 4}


def test_layout_precedence(source_pack, tmp_path, monkeypatch):
    monkeypatch.setenv("RAC_DATA_ROOT", str(tmp_path))
    assert pack_dir("sd", "s_clean") == source_pack
    direct = source_pack.parent
    (direct / "his.npz").touch()
    assert pack_dir("sd", "s_clean") == source_pack
    (source_pack / "his.npz").unlink()
    assert pack_dir("sd", "s_clean") == direct
    assert pack_dir("sd", "s_clean", tmp_path / "other") != direct


@pytest.mark.parametrize(
    ("split", "values", "message"),
    [
        ("val", [5, 7], "overlap"),  # distinct anchors, overlapping targets
        ("train", [1, 1], "strictly increasing"),
        ("train", [3, 1], "strictly increasing"),
        ("test", [22], "out-of-range"),
        ("train", [0], "out-of-range"),
        ("test", [17.0], "integer"),
        ("test", [], "nonempty"),
    ],
)
def test_invalid_anchors(source_pack, split, values, message):
    np.save(source_pack / f"idx_{split}.npy", values, allow_pickle=False)
    with pytest.raises(ValueError, match=message):
        load_pack(source_pack, 2, 2)


@pytest.mark.parametrize(
    ("key", "value", "message"),
    [
        ("obs_mask", np.full((24, 2), 2, dtype=np.uint8), "binary"),
        ("obs_mask", np.ones((24, 1), dtype=bool), "shape"),
        ("data", np.full((24, 2, 3), 1.0), "Calendar"),
        ("data", np.full((24, 2, 3), np.nan), "finite at observed"),
        ("std", 0.0, "positive std"),
        ("mean", "15", "numeric scalar"),
        ("data", np.full((24, 2, 3), None, dtype=object), "allow_pickle=False"),
    ],
)
def test_invalid_pack_arrays(source_pack, key, value, message):
    path = source_pack / "his.npz"
    with np.load(path, allow_pickle=False) as arrays:
        updated = dict(arrays)
    np.savez(path, **(updated | {key: value}))
    with pytest.raises(ValueError, match=message):
        load_pack(source_pack, 2, 2)


def test_anchors_need_observed_targets_not_just_history(source_pack):
    path = source_pack / "his.npz"
    with np.load(path, allow_pickle=False) as arrays:
        updated = dict(arrays)
    updated["obs_mask"][18:23] = False
    np.savez(path, **updated)
    with pytest.raises(ValueError, match="test windows contain no observed targets"):
        load_pack(source_pack, 2, 2)


def test_metadata_mismatch_and_optional_metadata(source_pack):
    with pytest.raises(ValueError, match="subset"):
        load_pack(source_pack, 2, 2, subset="gba")
    with pytest.raises(ValueError, match="lookback"):
        load_pack(source_pack, 3, 2)
    meta = source_pack / "split_meta.json"
    meta.write_text(json.dumps(["not a mapping"]), encoding="utf-8")
    with pytest.raises(ValueError, match="JSON object"):
        load_pack(source_pack, 2, 2)
    meta.unlink()
    assert load_pack(source_pack, 2, 2).metadata == {}
