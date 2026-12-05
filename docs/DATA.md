# Data guide

## Data and terms

Obtain `ca_meta.csv` and the relevant `ca_his_raw_YYYY.h5` files following the
[data preparation section of LargeST](https://github.com/liuxu77/LargeST#1-data-preparation).
LargeST [licenses](https://github.com/liuxu77/LargeST#4-license--acknowledgement)
its dataset under CC BY-NC 4.0 and its code under MIT. Cite LargeST if you use
its data. This repository ships neither raw data nor derived packs, ordered
sensor lists, or trained checkpoints. Use only trusted local files. The prep
command works offline once you have obtained the inputs and installed `.[prep]`.

The following names correspond to the paper's geographic regions and year splits.
The public recipe can produce different sensor and window counts.

| `--subset` | Region | Caltrans district(s) |
|---|---|---|
| `sd` | San Diego | 11 |
| `gba` | Greater Bay Area | 4 |
| `gla` | Greater Los Angeles | 7, 8, 12 |

| `--scenario` | Name | Source (train and validation) | Held-out test |
|---|---|---|---|
| `s_clean` | Adjacent | 2018 | 2019 |
| `s_large` | Distant | 2018–2019 | 2021 |
| `s_covid` | Pandemic | 2018–2019 | 2020 |

## Prepare a pack from raw files

For example, `s_clean` uses `raw/largest/ca_meta.csv`, `ca_his_raw_2018.h5`, and
`ca_his_raw_2019.h5` in the same directory. For other settings, place the files
for all listed years in that directory. Use the original **5-minute** files,
not the upstream resampled 15-minute files. The reader expects the fixed HDF
frame `t` containing `axis0` (sensor IDs), `axis1` (increasing integer nanosecond
timestamps), and `block0_values` (numeric flow, timestamps by sensors).

```bash
python -m pip install '.[prep]'
python -m rac.data.prepare --raw-dir raw/largest --data-root data/largest \
  --subset gba --scenario s_covid
python -m rac.data.check --data-root data/largest --subset gba --scenario s_covid
```

The public preparation recipe, `rac-source-only-v1`, does the following:

1. Select the region by `District` in `ca_meta.csv`, sort by `ID2`, and align HDF
   columns by sensor `ID`. Optionally pass `--sensor-ids` with unique sensor IDs
   from that region, one per line, in your required column order. Do not select
   that list using held-out target-year flows if testing source-only training.
2. Mark raw `999` and non-finite cells as missing. Form unrounded 15-minute
   means only where all three 5-minute values are present for the sensor; a
   missing timestamp invalidates the entire bin. Use the stored clock times
   as supplied, with no timezone conversion. Retain a full 15-minute grid for
   each included calendar year, including unobserved bins.
3. Split the source grid chronologically, first 80% for training and last 20%
   for validation. Compute one global flow mean and population standard
   deviation from observed cells in **training timestamps only**, then apply
   the same stats throughout. Calendar values are slot index / 96 and weekday
   index / 7 (Monday is 0).
4. Emit stride-one 12→12 windows within each split, requiring at least 80%
   observed cells across history and forecast together and at least one
   observed target cell. Windows cannot cross split boundaries; in particular
   `s_large` skips 2020 without joining windows across the 2019–2021 gap.

The preparation is **not** the historical cross-year common mask or fixed
reliable-sensor selection. It does not guarantee the paper's sensor counts or
sample counts. Packs are stored compressed but loaded into RAM; the larger
regions can use several GB of host memory before model training starts. Keep
`--num-workers 0` unless you have verified memory usage on your system.

## Load a pack you already have

By default the data root is `./data/largest` (relative to your working directory).
Override it via `--data-root` or `RAC_DATA_ROOT`. Training also accepts
`data_root` in YAML; an explicit CLI value takes precedence. The path layout is:

```text
<data-root>/sd/s_clean/LATEST/
    his.npz
    idx_train.npy
    idx_val.npy
    idx_test.npy
    split_meta.json  # optional
```

If no `LATEST/his.npz` is present, packs directly under `<data-root>/sd/s_clean/`
are also accepted. `LATEST` is a directory name, not a network lookup. Each region
and scenario has its own directory. No adjacency matrix is needed.

| `his.npz` key | Shape | Meaning |
|---|---|---|
| `data` | `(T, N, 3)` float | Channels: z-scored flow, fractional time of day, fractional day of week. Calendar channels must be in `[0, 1)`. |
| `obs_mask` | `(T, N)` bool or binary numeric | `1` marks observed flow, including a valid zero in raw units. `0` marks missing flow. Only missing cells may be NaN; no infinite values. |
| `mean`, `std` | Numeric scalars | Global training-flow statistics in raw units; `std` must be positive. |

`idx_*.npy` contains increasing, unique, zero-based integer anchor indices `t`.
History is `data[t-L+1:t+1]`; forecast targets are `data[t+1:t+H+1]`. Targets
must be chronologically disjoint between splits. The loader fills missing flow
with zero **after normalization**, i.e. the training mean in flow units; it will
ignore any finite placeholders at missing cells. Metrics still exclude those cells.
Each split must contain at least one observed forecast target across its windows.

`split_meta.json` can record `subset`, `scenario`, `lookback`, `horizon`,
`n_nodes`, and provenance (source/test years, split and mask recipe,
normalization span, optional `sensor_order_sha256`). Preserve the order across
years and when evaluating: the sensor-specific gate uses column positions.

`rac.data.check` validates structure, masks, and anchor bounds/ordering and
prints file SHA-256 fingerprints. It cannot certify that an external pack used
only training data for normalization or that its timeline, sensor order, and
mask match a reported experiment. Keep the original input versions, sensor
order, and preprocessing recipe. Do not edit or replace a pack during a run.
