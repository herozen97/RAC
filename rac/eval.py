"""Evaluate a trusted RAC checkpoint on the test split of its training pack."""

import argparse
import json
from pathlib import Path

from rac.data.dataset import make_loader
from rac.metrics.masked import evaluate
from rac.runtime import build_model, open_pack, read_checkpoint, resolve_device, write_json


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ckpt", required=True, type=Path, help="Trusted RAC checkpoint")
    parser.add_argument(
        "--data-root", type=Path, help="Defaults to RAC_DATA_ROOT or ./data/largest"
    )
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda or cuda:N")
    parser.add_argument("--num-workers", default=0, type=int)
    parser.add_argument(
        "--batch-size", type=int, help="Override the saved batch size for evaluation"
    )
    parser.add_argument("--out-json", type=Path)
    args = parser.parse_args()
    if args.num_workers < 0 or (args.batch_size is not None and args.batch_size <= 0):
        parser.error("Require --num-workers >= 0 and --batch-size > 0")

    ckpt = read_checkpoint(args.ckpt)
    cfg = ckpt["config"]
    cfg["data_root"] = args.data_root
    if args.batch_size is not None:
        cfg["batch_size"] = args.batch_size
    pack = open_pack(cfg)
    if pack.signature() != ckpt["pack_signature"]:
        parser.error("Pack signature differs from the checkpoint; use the original pack files")
    device = resolve_device(args.device)
    model = build_model(cfg, device)
    model.load_state_dict(ckpt["model"])
    loader = make_loader(pack, cfg, "test", args.num_workers)
    out = {
        "model": "RAC",
        "subset": cfg["subset"],
        "scenario": cfg["scenario"],
        "seed": cfg["seed"],
        "synthetic": bool(pack.metadata.get("synthetic", False)),
        "preparation": pack.metadata.get("preparation", "unspecified"),
        "batch_size": cfg["batch_size"],
        "pack_signature": ckpt["pack_signature"],
        "test": evaluate(model, loader, pack, cfg, device),
    }
    if args.out_json:
        write_json(args.out_json, out)
    print(json.dumps(out, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
