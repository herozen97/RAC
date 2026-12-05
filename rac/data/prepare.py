# SPDX-License-Identifier: MIT
"""Build source-only regional packs from trusted LargeST HDF files."""

import argparse
import csv
import hashlib
from pathlib import Path

import numpy as np

from rac.config import DEFAULTS, SCENARIOS, SLOTS_PER_DAY, SUBSETS
from rac.data.pack import SPLITS, write_pack

DISTRICTS = {"sd": {11}, "gba": {4}, "gla": {7, 8, 12}}
FIVE_MIN_NS = 5 * 60 * 1_000_000_000
SAMPLES_PER_BIN = 3
MISSING_CODE = 999
BINS_PER_READ = 256
BLOCK = 1024


def select_sensors(meta_csv: Path, subset: str, sensor_list: Path | None) -> np.ndarray:
    """Resolve region membership and the output order, independently of HDF columns."""
    districts = DISTRICTS[subset]
    positions: dict[int, int] = {}
    with meta_csv.open(newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
        if not {"ID", "ID2", "District"}.issubset(reader.fieldnames or []):
            raise ValueError("ca_meta.csv must have ID, ID2 and District columns")
        for row in reader:
            if int(row["District"]) not in districts:
                continue
            sensor = int(row["ID"])
            if sensor in positions:
                raise ValueError(f"Duplicate sensor ID {sensor} in the selected LargeST region")
            positions[sensor] = int(row["ID2"])
    if sensor_list is None:
        nodes = sorted(positions, key=lambda sensor: (positions[sensor], sensor))
    else:
        with sensor_list.open(encoding="utf-8") as lines:
            nodes = [int(line) for line in lines if line.strip()]
        if any(sensor not in positions for sensor in nodes):
            raise ValueError("Sensor list contains IDs outside the selected LargeST region")
    if not nodes or len(nodes) != len(set(nodes)):
        raise ValueError("Expected a nonempty list of unique sensor IDs")
    return np.asarray(nodes, dtype=np.int64)


def year_bounds(year: int) -> tuple[int, int]:
    return tuple(int(np.datetime64(str(y), "m").astype(np.int64)) // 15 for y in (year, year + 1))


def read_year(path: Path, year: int, nodes: np.ndarray) -> np.ndarray:
    """Join the fixed-frame LargeST HDF rows to a calendar grid, then average each bin."""
    try:
        import h5py
    except ImportError as exc:
        raise ImportError("Install the 'prep' extra: python -m pip install '.[prep]'") from exc

    start, end = year_bounds(year)
    n_bins = end - start
    with h5py.File(path, "r") as hdf:
        frame = hdf["t"]
        labels = frame["axis0"][:]
        timestamps = frame["axis1"][:]
        samples = frame["block0_values"]
        if (
            labels.ndim != 1
            or timestamps.ndim != 1
            or timestamps.dtype.kind != "i"
            or samples.shape != (timestamps.size, labels.size)
            or samples.dtype.kind not in "iuf"
        ):
            raise ValueError(f"Unexpected fixed-frame HDF layout in {path.name}")
        columns = {int(label): col for col, label in enumerate(labels)}
        if len(columns) != labels.size or any(sensor not in columns for sensor in nodes):
            raise ValueError(f"Missing or duplicated sensor IDs in {path.name}")
        requested = np.array([columns[sensor] for sensor in nodes], dtype=np.intp)
        if (
            timestamps.size == 0
            or (timestamps[1:] <= timestamps[:-1]).any()
            or (timestamps % FIVE_MIN_NS != 0).any()
        ):
            raise ValueError(f"Expected increasing unique 5-minute timestamps in {path.name}")
        offsets = timestamps // FIVE_MIN_NS - start * SAMPLES_PER_BIN
        if offsets[0] < 0 or offsets[-1] >= n_bins * SAMPLES_PER_BIN:
            raise ValueError(f"Timestamps outside calendar year {year}")
        # Record which file row supplies each position of each calendar bin.
        bins, parts = np.divmod(offsets, SAMPLES_PER_BIN)
        row_index = np.full((n_bins, SAMPLES_PER_BIN), -1, dtype=np.intp)
        row_index[bins, parts] = np.arange(timestamps.size, dtype=np.intp)
        flow = np.full((n_bins, len(nodes)), np.nan, dtype=np.float32)
        for base in range(0, n_bins, BINS_PER_READ):
            rows = row_index[base : base + BINS_PER_READ]
            complete = np.flatnonzero((rows >= 0).all(axis=1))
            if not complete.size:
                continue
            gather = rows[complete]
            lo, hi = int(gather[0, 0]), int(gather[-1, -1]) + 1
            slab = samples[lo:hi, :]
            readings = slab[(gather - lo)[..., None], requested].astype(np.float32, copy=False)
            readings[(readings == MISSING_CODE) | ~np.isfinite(readings)] = np.nan
            flow[base + complete] = readings.mean(axis=1, dtype=np.float32)
    return flow


def training_stats(flow: np.ndarray) -> tuple[float, float]:
    count = 0
    total = total_squared = 0.0
    for start in range(0, len(flow), BLOCK):
        block = flow[start : start + BLOCK].astype(np.float64)
        valid = np.isfinite(block)
        count += np.count_nonzero(valid)
        total += np.sum(block, where=valid)
        total_squared += np.sum(block**2, where=valid)
    if not count:
        raise ValueError("No valid training flow observations")
    mean = total / count
    variance = total_squared / count - mean**2
    if not np.isfinite(variance) or variance <= 0:
        raise ValueError("Training flow must have positive finite variance")
    return float(mean), float(np.sqrt(variance))


def window_indices(
    mask: np.ndarray,
    edges: tuple[int, int, int, int],
    lookback: int,
    horizon: int,
    min_fraction: float = 0.8,
) -> dict[str, np.ndarray]:
    prefix = np.r_[0, np.count_nonzero(mask, axis=1).cumsum(dtype=np.int64)]
    min_cells = min_fraction * (lookback + horizon) * mask.shape[1]
    indices = {}
    for split, start, end in zip(SPLITS, edges, edges[1:]):
        t = np.arange(start + lookback - 1, end - horizon, dtype=np.int64)
        cells = prefix[t + horizon + 1] - prefix[t - lookback + 1]
        target_cells = prefix[t + horizon + 1] - prefix[t + 1]
        indices[split] = t[(cells >= min_cells) & (target_cells > 0)]
        if not indices[split].size:
            raise ValueError(f"No {split} windows pass the observation filter")
    return indices


def prepare(
    raw_dir: Path, out: Path, subset: str, scenario: str, sensor_list: Path | None = None
) -> dict:
    if out.exists():
        raise FileExistsError(f"{out} already exists; choose a new data root")
    nodes = select_sensors(raw_dir / "ca_meta.csv", subset, sensor_list)
    source, test = SCENARIOS[scenario]
    years = (*source, test)
    bounds = [year_bounds(y) for y in years]
    offsets = np.r_[0, np.cumsum([end - start for start, end in bounds])]
    n_source, n_total = int(offsets[-2]), int(offsets[-1])
    n_train = int(0.8 * n_source)
    lookback, horizon = DEFAULTS["seq_len"], DEFAULTS["horizon"]
    data = np.empty((n_total, len(nodes), 3), dtype=np.float32)
    mask = np.empty(data.shape[:2], dtype=bool)
    for i, year in enumerate(years):
        block = slice(offsets[i], offsets[i + 1])
        prior = data[block, :, 0]
        prior[:] = read_year(raw_dir / f"ca_his_raw_{year}.h5", year, nodes)
        np.isfinite(prior, out=mask[block])
        slots = np.arange(*bounds[i], dtype=np.int64)
        data[block, :, 1] = ((slots % SLOTS_PER_DAY) / SLOTS_PER_DAY)[:, None]
        data[block, :, 2] = (((slots // SLOTS_PER_DAY + 3) % 7) / 7)[:, None]

    mean, std = training_stats(data[:n_train, :, 0])
    data[..., 0] -= np.float32(mean)
    data[..., 0] /= np.float32(std)
    indices = window_indices(mask, (0, n_train, n_source, n_total), lookback, horizon)
    meta = {
        "preparation": "rac-source-only-v1",
        "subset": subset,
        "scenario": scenario,
        "source_years": list(source),
        "test_year": test,
        "lookback": lookback,
        "horizon": horizon,
        "n_nodes": len(nodes),
        "sensor_order_sha256": hashlib.sha256(
            nodes.astype("<i8", copy=False).tobytes()
        ).hexdigest(),
        "sensor_selection": "regional-metadata" if sensor_list is None else "supplied-order",
        "min_observed_fraction": 0.8,
        "normalization": {"source": "training-timestamps", "end_exclusive": n_train},
        "sample_counts": {split: len(idx) for split, idx in indices.items()},
    }
    write_pack(out, data, mask, mean, std, indices, meta)
    return meta


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--raw-dir", type=Path, required=True, help="Directory with LargeST HDF and metadata"
    )
    parser.add_argument("--data-root", type=Path, required=True, help="Writable local pack root")
    parser.add_argument("--subset", choices=SUBSETS, required=True)
    parser.add_argument("--scenario", choices=SCENARIOS, required=True)
    parser.add_argument("--sensor-ids", type=Path, help="Optional ordered sensor IDs, one per line")
    args = parser.parse_args()
    out = args.data_root / args.subset / args.scenario / "LATEST"
    metadata = prepare(args.raw_dir, out, args.subset, args.scenario, args.sensor_ids)
    print(f"Wrote {out}: {metadata['n_nodes']} sensors; windows {metadata['sample_counts']}")


if __name__ == "__main__":
    main()
