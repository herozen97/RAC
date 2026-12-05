# Reproducibility and model versions

## What this release supports

- A CPU smoke run (synthetic pack → train → checkpoint → evaluation) and tests
  for pack validation, raw-file processing on synthetic HDF, inference, and
  masked metrics.
- Training and testing **Full RAC** using the public year splits in
  [DATA.md](DATA.md), or a compatible pack you already have. `configs/default.yaml`
  is a starting configuration, not a certified run manifest.
- Per-step JSON results, including `test.horizons.h6` and `test.horizons.h12`.
  MAE and RMSE are in original flow units, pooled over observed
  sample–sensor pairs for each step. `avg` pools observations over all steps;
  it is not the arithmetic mean of per-step RMSEs. MAPE is a fraction (multiply
  by 100 for percentages) and additionally excludes targets with absolute raw
  flow below 1. An empty metric is serialized as `null`; `n_valid` and `n_mape`
  give the respective counts.

The paper reports a three-seed main comparison (42, 43, 44). Independently
train each seed for your protocol and aggregate the *per-run* metrics; do not
pool predictions across seeds. The two full-horizon comparisons in the paper
are separate runs and should not be treated as exports of the main table. This
repository does not contain the baseline trainers, ablation runs, historical
packs, run manifests, or checkpoints needed to reproduce all tables and figures.
The release tests use synthetic data, including small HDF fixtures; they do not
validate full LargeST runs or CUDA training.
Do not compare a new pack or model version directly with historical table values
as if they shared an evaluation protocol.

## Training and inference

In evaluation mode, the release forecasts each window independently. Training
uses the pack's observation mask for MAE in original flow units, plus a penalty
on the deviation of the mean gate from its target. Pooled source-validation
MAE selects the checkpoint. Test metrics use the pack's observation mask.
Use a checkpoint trained with this release and evaluate it on the same pack.
Checkpoints from earlier research code are not supported.

## Save enough to reproduce your own run

1. Record the code tag or commit, input file versions and sensor order, protocol
   and pack fingerprint. Keep exact pack files where permitted; the SHA-256
   fingerprint describes identity, not provenance or licensing.
2. Preserve `run.json`, `metrics.json`, and the validation-selected checkpoint.
   Save the Python/package versions (for example `python -m pip freeze`), device,
   seed, batch size, AMP setting (`--no-amp` to disable it on CUDA) and worker
   count. The training seed is set but bitwise determinism across devices,
   library releases, or batch sizes is not promised.
