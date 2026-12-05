import hashlib

import numpy as np
import pytest

import rac.data.prepare as prep
from rac.data.pack import load_pack

h5py = pytest.importorskip("h5py", reason="Install the prep extra for HDF tests")


def write_frame(path, ids, ticks, values):
    with h5py.File(path, "w") as store:
        frame = store.create_group("t")
        frame["axis0"] = ids
        frame["axis1"] = ticks
        frame["block0_values"] = values


def test_strict_15min_resampling_and_sensor_alignment(tmp_path, monkeypatch):
    path = tmp_path / "one_year.h5"
    first, _ = prep.year_bounds(2018)
    slots = np.array([0, 1, 2, 3, 5, 6, 7, 8, 9, 10, 11]) + first * 3
    values = np.array(
        [
            [2, 0],
            [4, 0],
            [6, 0],
            [7, 1],
            [8, 1],
            [999, 3],
            [9, 6],
            [10, 9],
            [4, 4],
            [5, 5],
            [6, np.inf],
        ]
    )
    write_frame(path, np.array([b"101", b"102"]), slots * prep.FIVE_MIN_NS, values)
    monkeypatch.setattr(prep, "BINS_PER_READ", 2)  # exercise multiple HDF reads
    flow = prep.read_year(path, 2018, np.array([102, 101]))
    np.testing.assert_allclose(flow[:4], [[0, 4], [np.nan, np.nan], [6, np.nan], [np.nan, 5]])
    assert np.isnan(flow[4:]).all()
    with pytest.raises(ValueError, match="Missing or duplicated sensor IDs"):
        prep.read_year(path, 2018, np.array([103]))
    with pytest.raises(ValueError, match="outside calendar year"):
        prep.read_year(path, 2019, np.array([101]))


def test_sparse_leap_year_preserves_calendar_bins(tmp_path):
    path = tmp_path / "leap_year.h5"
    start, end = prep.year_bounds(2020)
    last_bin = (end - start - 1) * 3
    # The year starts in a partial bin; even large gaps must not shift later data.
    slots = start * 3 + np.array([1, 2, 3, 4, 5, last_bin, last_bin + 1, last_bin + 2])
    values = np.array([[90], [90], [3], [6], [9], [12], [15], [18]], dtype=np.float32)
    write_frame(path, [101], slots * prep.FIVE_MIN_NS, values)
    flow = prep.read_year(path, 2020, np.array([101]))
    assert flow.shape == (366 * 96, 1)
    assert flow[1, 0] == 6
    assert flow[-1, 0] == 15
    np.testing.assert_array_equal(np.flatnonzero(np.isfinite(flow[:, 0])), [1, len(flow) - 1])


@pytest.mark.parametrize("minutes", [[], [0, 0, 5], [0, 10, 5], [0, 6]])
def test_malformed_hdf_clock_is_rejected(tmp_path, minutes):
    path = tmp_path / "bad_clock.h5"
    start, _ = prep.year_bounds(2018)
    timestamps = (start * 15 + np.array(minutes, dtype=np.int64)) * 60_000_000_000
    write_frame(path, [101], timestamps, np.zeros((len(minutes), 1)))
    with pytest.raises(ValueError, match="increasing unique 5-minute timestamps"):
        prep.read_year(path, 2018, np.array([101]))


def test_preparation_uses_only_source_training_stats_and_respects_gap(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    meta = raw / "ca_meta.csv"
    meta.write_text("ID,ID2,District\n102,2,11\n900,1,7\n101,0,11\n", encoding="utf-8")
    node_list = tmp_path / "node_order.txt"
    node_list.write_text("102\n101\n", encoding="utf-8")
    np.testing.assert_array_equal(prep.select_sensors(meta, "sd", None), [101, 102])
    np.testing.assert_array_equal(prep.select_sensors(meta, "sd", node_list), [102, 101])
    n_source = 365 * 2 * 96
    train_end = int(0.8 * n_source)
    observed_training = []
    for year in (2018, 2019, 2021):
        first, end = prep.year_bounds(year)
        # Source years have a short complete train span each, while 2019 also
        # has a complete validation span ending at the 2019/2021 boundary.
        quarter_hour = np.arange(48)
        if year == 2019:
            quarter_hour = np.r_[quarter_hour, np.arange(end - first - 48, end - first)]
        f = 10 + (year - 2018) * 100 + quarter_hour
        data = np.array([f, f + 5, f + 20], dtype=np.float32).T  # hdf column order: 102,900,101
        ticks = ((quarter_hour[:, None] + first) * 3 + np.arange(3)).reshape(-1)
        write_frame(
            raw / f"ca_his_raw_{year}.h5",
            [102, 900, 101],
            ticks * prep.FIVE_MIN_NS,
            data.repeat(3, axis=0),
        )
        if year != 2021:
            observed_training.extend(data[:48, [0, 2]].ravel())
    out = tmp_path / "pack"
    metadata = prep.prepare(raw, out, "sd", "s_large", sensor_list=node_list)
    pack = load_pack(out, subset="sd", scenario="s_large")
    assert pack.data.shape == (365 * 3 * 96, 2, 3)
    assert metadata["test_year"] == 2021
    assert metadata["source_years"] == [2018, 2019]
    assert metadata["normalization"]["end_exclusive"] == train_end
    assert (
        metadata["sensor_order_sha256"]
        == hashlib.sha256(np.array([102, 101], dtype="<i8").tobytes()).hexdigest()
    )
    assert pack.mean == pytest.approx(np.mean(observed_training))
    assert pack.std == pytest.approx(np.std(observed_training))
    np.testing.assert_allclose(pack.data[0, :, 0] * pack.std + pack.mean, [10, 30], atol=1e-5)
    np.testing.assert_allclose(
        pack.data[n_source, :, 0] * pack.std + pack.mean, [310, 330], atol=5e-5
    )
    np.testing.assert_allclose(pack.data[0, :, 2], [0, 0])  # 2018-01-01 was a Monday
    np.testing.assert_allclose(pack.data[n_source, :, 2], [4 / 7, 4 / 7])  # 2021-01-01 was Friday
    for split, (begin, end) in zip(
        ("train", "val", "test"),
        ((0, train_end), (train_end, n_source), (n_source, len(pack.data))),
    ):
        assert (pack.indices[split] - 11 >= begin).all()
        assert (pack.indices[split] + 12 < end).all()
    with pytest.raises(FileExistsError, match="already exists"):
        prep.prepare(raw, out, "sd", "s_large")
