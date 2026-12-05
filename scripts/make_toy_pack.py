"""Generate a synthetic SD Adjacent fixture, not data for experiments."""

import argparse
from pathlib import Path

import numpy as np

from rac.data.pack import SPLITS, write_pack


def make_toy_pack(root: Path) -> Path:
    rng = np.random.default_rng(42)
    ticks, nodes, lookback, horizon = 156, 5, 12, 12
    t = np.arange(ticks)
    flow = (30 + rng.normal(size=(ticks, nodes)) + 9 * np.sin(t[:, None] / 10)).astype(np.float32)
    mask = rng.uniform(size=flow.shape) > 0.05
    flow[~mask] = np.nan
    train_end, val_end = 66, 110
    mean, std = float(np.nanmean(flow[:train_end])), float(np.nanstd(flow[:train_end]))
    data = np.empty((ticks, nodes, 3), dtype=np.float32)
    data[..., 0] = (flow - mean) / std
    data[..., 1] = ((t % 96) / 96)[:, None]
    data[..., 2] = (((t // 96) % 7) / 7)[:, None]
    edges = (0, train_end, val_end, ticks)
    idx = {
        split: np.arange(a + lookback - 1, b - horizon, dtype=np.int64)
        for split, a, b in zip(SPLITS, edges, edges[1:])
    }
    path = root / "sd" / "s_clean" / "LATEST"
    write_pack(
        path,
        data,
        mask,
        mean,
        std,
        idx,
        {
            "preparation": "synthetic-smoke-v1",
            "synthetic": True,
            "subset": "sd",
            "scenario": "s_clean",
            "lookback": lookback,
            "horizon": horizon,
            "n_nodes": nodes,
        },
    )
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    args = parser.parse_args()
    print(f"Wrote synthetic fixture: {make_toy_pack(args.data_root)}")


if __name__ == "__main__":
    main()
