"""Check a local protocol pack's layout, masks and chronological anchors."""

import argparse
import json
from pathlib import Path

from rac.config import DEFAULTS, SCENARIOS, SUBSETS
from rac.data.pack import load_pack, pack_dir


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, help="Overrides RAC_DATA_ROOT or ./data/largest")
    parser.add_argument("--subset", choices=SUBSETS, default=DEFAULTS["subset"])
    parser.add_argument("--scenario", choices=SCENARIOS, default=DEFAULTS["scenario"])
    parser.add_argument("--lookback", type=int, default=DEFAULTS["seq_len"])
    parser.add_argument("--horizon", type=int, default=DEFAULTS["horizon"])
    args = parser.parse_args()
    path = pack_dir(args.subset, args.scenario, args.data_root)
    pack = load_pack(path, args.lookback, args.horizon, subset=args.subset, scenario=args.scenario)
    print(json.dumps({"path": str(path), "signature": pack.signature()}, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
