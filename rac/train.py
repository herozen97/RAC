"""Train RAC on a LargeST protocol pack."""

import argparse
import platform
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch.optim.lr_scheduler import MultiStepLR

from rac import __version__
from rac.config import SCENARIOS, SUBSETS, build_config
from rac.data.dataset import make_loader
from rac.metrics.masked import evaluate, observed_mae
from rac.runtime import (
    build_model,
    open_pack,
    read_checkpoint,
    resolve_device,
    save_checkpoint,
    write_json,
)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def train(cfg: dict, device: torch.device, out: Path, *, workers: int, amp: bool) -> dict:
    set_seed(cfg["seed"])
    pack = open_pack(cfg)
    n_train = len(pack.indices["train"])
    batch_size = cfg["batch_size"]
    if pack.data.shape[1] == 1 and (batch_size == 1 or n_train % batch_size == 1):
        raise ValueError(
            "With one sensor, choose a batch size that leaves at least two windows per training batch"
        )
    train_loader = make_loader(pack, cfg, "train", workers)
    val_loader = make_loader(pack, cfg, "val", workers)
    model = build_model(cfg, device)
    optimizer = torch.optim.Adam(
        model.parameters(), lr=cfg["lrate"], weight_decay=cfg["wdecay"], eps=1e-8
    )
    epochs = cfg["epochs"]
    scheduler = MultiStepLR(
        optimizer, milestones=[max(1, epochs // 2), max(2, int(epochs * 0.8))], gamma=0.5
    )
    amp = amp and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    out.mkdir(parents=True, exist_ok=False)
    ckpt_path = out / "best.pt"
    portable_cfg = {k: v for k, v in cfg.items() if k != "data_root"}
    run = {
        "config": portable_cfg,
        "pack_signature": pack.signature(),
        "synthetic": bool(pack.metadata.get("synthetic", False)),
        "preparation": pack.metadata.get("preparation", "unspecified"),
        "environment": {
            "rac": __version__,
            "torch": str(torch.__version__),
            "numpy": np.__version__,
            "python": platform.python_version(),
            "device": str(device),
            "cuda": torch.version.cuda,
            "amp": amp,
            "num_workers": workers,
        },
    }
    write_json(out / "run.json", run)
    best_mae, best_epoch, history = float("inf"), None, []
    for epoch in range(1, epochs + 1):
        started = time.monotonic()
        model.train()
        losses = []
        for batch in train_loader:
            x, y = batch["x"].to(device), batch["y"].to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=amp):
                pred, mean_gate = model(x)
                pred_raw, target_raw = pred.float() * pack.std + pack.mean, y * pack.std + pack.mean
                data_loss = observed_mae(pred_raw, target_raw, batch["obs_mask"].to(device))
                loss = data_loss + cfg["balance_w"] * (mean_gate - cfg["g_init"]).abs()
            loss_value = float(loss.detach())
            if not np.isfinite(loss_value):
                raise ValueError(f"Non-finite training loss at epoch {epoch}")
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["clip_grad_value"])
            scaler.step(optimizer)
            scaler.update()
            losses.append(loss_value)
        scheduler.step()
        val = evaluate(model, val_loader, pack, cfg, device)
        mae = val["avg"]["MAE"]
        epoch_loss = sum(losses) / len(losses)
        history.append(
            {
                "epoch": epoch,
                "train_loss": epoch_loss,
                "val": val,
                "seconds": time.monotonic() - started,
            }
        )
        print(f"epoch {epoch}/{epochs}: loss={epoch_loss:.4f} val_MAE={mae:.4f}", flush=True)
        if mae < best_mae:
            best_mae, best_epoch = mae, epoch
            save_checkpoint(ckpt_path, model, portable_cfg, run["pack_signature"])

    model.load_state_dict(read_checkpoint(ckpt_path)["model"])
    test_loader = make_loader(pack, cfg, "test", workers)
    test = evaluate(model, test_loader, pack, cfg, device)
    results = {**run, "best_epoch": best_epoch, "test": test, "history": history}
    write_json(out / "metrics.json", results)
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--subset", choices=SUBSETS)
    parser.add_argument("--scenario", choices=SCENARIOS)
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda or cuda:N")
    parser.add_argument("--num-workers", default=0, type=int)
    parser.add_argument("--no-amp", action="store_true", help="Disable mixed precision on CUDA")
    parser.add_argument("--output-dir", required=True, type=Path, help="New directory for this run")
    for key in ("seed", "epochs", "batch-size"):
        parser.add_argument(f"--{key}", type=int)
    args = parser.parse_args()
    if args.num_workers < 0:
        parser.error("--num-workers must be nonnegative")
    if args.output_dir.exists():
        parser.error("--output-dir already exists; use a new directory")
    overrides = {
        k: v
        for k, v in vars(args).items()
        if k not in ("config", "output_dir", "num_workers", "device", "no_amp")
    }
    cfg = build_config(args.config, **overrides)
    train(
        cfg,
        resolve_device(args.device),
        args.output_dir,
        workers=args.num_workers,
        amp=not args.no_amp,
    )
    print(f"Wrote {args.output_dir / 'metrics.json'}")


if __name__ == "__main__":
    main()
