# RAC: Robust Additive Correction

Research implementation for **RAC: Robust Additive Correction for Traffic
Forecasting under Temporal Distribution Shift** (AAAI-27), by Zongyuan Huang,
Jinming Yang, Weipeng Wang, Yaohui Jin, and Yanyan Xu.

RAC adds a learned residual prediction to a base traffic forecast. The backbone
branch produces the base forecast and a reconstruction residual representation.
The correction branch fuses that representation with per-sensor fitting features
from the same preprocessed window before decoding the residual prediction. A
monotone horizon gate weights the residual before addition: for each sensor, the
weights are nondecreasing across forecast steps. Both branches are trained
jointly on the source period, and the gate weights stay fixed at deployment.

The model takes input of shape `(batch, lookback, sensors, 3)` (normalized flow,
time of day, day of week) and forecasts normalized flow with shape
`(batch, horizon, sensors)`. The default lookback and horizon are both 12 steps
at 15-minute resolution.

> **Release scope.** This is a runnable implementation of Full RAC, with training,
> evaluation, and a LargeST preparation recipe. It does not reproduce the exact
> paper runs or ship baseline implementations or checkpoints. See the
> [reproducibility guide](docs/REPRODUCIBILITY.md).

## Install

Run from this repository's root. Python 3.12 is recommended. The CPU CI
workflow targets Python 3.11 and 3.12. Create and activate a virtual environment:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
```

On Linux, first install a [PyTorch build for CPU or your CUDA setup](https://pytorch.org/get-started/locally/).
For a Linux CPU-only environment, for example:

```bash
python -m pip install --index-url https://download.pytorch.org/whl/cpu 'torch>=2.15,<3'
```

Then install RAC:

```bash
python -m pip install .
```

## Quick start (CPU, no data download)

```bash
python scripts/make_toy_pack.py --data-root data/toy
python -m rac.data.check --data-root data/toy --subset sd --scenario s_clean
python -m rac.train --config configs/smoke.yaml --data-root data/toy \
  --device cpu --output-dir outputs/smoke
python -m rac.eval --ckpt outputs/smoke/best.pt --data-root data/toy --device cpu
```

Training writes `run.json` (configuration, environment and pack fingerprint),
`best.pt` (best source-validation checkpoint), and `metrics.json` (training
history and held-out metrics). `rac.eval` prints test metrics for the same pack;
`--out-json` also saves them to a file. Use a new data root or output directory
when rerunning commands that write a pack or train a model. The toy fixture is
synthetic and its metrics are **not** research results.

## Train on LargeST

Obtain the raw HDF and metadata from the [official LargeST release](https://github.com/liuxu77/LargeST#1-data-preparation)
and put them under `raw/largest/`. With a CUDA-enabled PyTorch build, for example:

```bash
python -m pip install '.[prep]'
python -m rac.data.prepare --raw-dir raw/largest --data-root data/largest \
  --subset sd --scenario s_clean
python -m rac.data.check --data-root data/largest --subset sd --scenario s_clean
python -m rac.train --config configs/default.yaml --data-root data/largest \
  --subset sd --scenario s_clean --seed 42 --device cuda:0 --output-dir outputs/sd-clean-42
python -m rac.eval --ckpt outputs/sd-clean-42/best.pt --data-root data/largest --device cuda:0
```

Use `--device cpu` for CPU execution. If GPU memory is limited, start with a
smaller `--batch-size` and record it as part of your run. Data and packs are
not distributed here. Load only raw HDF files, packs, and checkpoints from
trusted sources.
The [data guide](docs/DATA.md) describes the raw file layout, three regional
subsets, three cross-year splits, and how to supply an existing pack. Public
preparation does not reproduce the historical common-mask construction.

## Repository map

- `rac/models/`: calendar affine and temporal stem, fitting features, fusion,
  gate, and the Full RAC model.
- `rac/backbone/`: the backbone branch for the base forecast and reconstruction
  residual representation.
- `rac/data/`, `rac/metrics/`: local pack preparation/validation and masked metrics.
- `configs/`, `scripts/`, `tests/`: training profiles, synthetic fixture, and CPU tests.

## Citation and license

Cite RAC using [`CITATION.cff`](CITATION.cff) or [`CITATIONS.bib`](CITATIONS.bib).
If you use the LargeST data, also cite the dataset paper listed in the BibTeX
file. RAC's original code is [MIT-licensed](LICENSE). See [`NOTICE.md`](NOTICE.md)
for the sources and licenses of bundled code, including an Apache-2.0 portion
of the backbone. LargeST data have
[separate terms](docs/DATA.md#data-and-terms).
