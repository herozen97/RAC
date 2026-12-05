"""Sliding-window views over a shared LargeST protocol pack."""

import torch
from torch.utils.data import DataLoader, Dataset

from rac.data.pack import ProtocolPack


class WindowDataset(Dataset):
    def __init__(self, shared: ProtocolPack, split: str, lookback: int, horizon: int):
        self.shared = shared
        self.indices = shared.indices[split]
        self.lookback = lookback
        self.horizon = horizon

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        t = int(self.indices[index])
        past = slice(t - self.lookback + 1, t + 1)
        future = slice(t + 1, t + self.horizon + 1)
        x = self.shared.data[past].copy()
        y = self.shared.data[future, :, 0].copy()
        # Ignore missing source cells even if a pack uses finite placeholders.
        # Zero in normalized space represents the training mean in flow units.
        obs_mask = self.shared.mask[future].copy()
        x[..., 0][~self.shared.mask[past]] = 0.0
        y[~obs_mask] = 0.0
        return {
            "x": torch.from_numpy(x),
            "y": torch.from_numpy(y),
            "obs_mask": torch.from_numpy(obs_mask),
        }


def make_loader(pack: ProtocolPack, cfg: dict, split: str, num_workers: int = 0) -> DataLoader:
    return DataLoader(
        WindowDataset(pack, split, cfg["seq_len"], cfg["horizon"]),
        batch_size=cfg["batch_size"],
        shuffle=split == "train",
        drop_last=False,
        num_workers=num_workers,
    )
