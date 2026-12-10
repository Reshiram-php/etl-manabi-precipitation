# etl-manabi-precipitation

Reproducible ETL pipeline for NASA GPM IMERG Final Run Daily V07 precipitation over Manabí, Ecuador. The pipeline acquires the historical daily record, validates and corrects it, computes frozen per-cell thresholds, builds binary extreme-precipitation labels, extracts seven-day histories, and produces the final train/validation/test datasets with train-only scaling.

This repository contains the ETL only. It does not train models, evaluate models, or include notebooks and scientific result reports.

## Pipeline

| Step | Entry point | Purpose |
| :--- | :--- | :--- |
| 1 | `src/01_acquire.py` | CMR preflight/manifest and Earthdata DAP4 acquisition |
| 2 | `src/02_consolidate.py` | Audit/correct yearly arrays and build the consolidated series |
| 3 | `src/03_thresholds.py` | Compute training-only `q95_all` thresholds and cell eligibility |
| 4 | `src/04_labels.py` | Build binary extreme-precipitation labels |
| 5 | `src/05_windows.py` | Build seven-day histories, sample index, and raw MLP inputs |
| 6 | `src/06_split_scale.py` | Fit train-only scaling, write final splits and class weights |

`run_etl.py` runs the steps in order and supports path overrides for staging.

## Requirements

```bash
python -m pip install -r requirements.txt
```

Earthdata authentication is read by `earthaccess` from `~/.netrc`. Do not commit credentials, `.netrc`, or `.env` files.

Acquisition step `01` reuses the validated Task 06 smoke-test cache in `data/task_06_smoke_test/`. The versioned download manifest is in `metadata/imerg_v07_manabi_download_manifest.csv`.

## Usage

```bash
# Optional: rebuild the CMR manifest first.
python src/01_acquire.py --mode manifest

# Pilot acquisition.
python run_etl.py --steps 1 --acquire-args -- --limit 5

# Full ETL.
python run_etl.py
```

A downstream rebuild from an existing corrected staging copy:

```bash
python run_etl.py --steps 2 --data-root data_etl_run/data --skip-audit --skip-correction
python run_etl.py --steps 3,4,5,6 --data-root data_etl_run/data
```

## Configuration

Path roots may be overridden with environment variables:

| Variable | Default |
| :--- | :--- |
| `MANABI_DATA_ROOT` | `data/` |
| `MANABI_GEO_ROOT` | `geo/` |
| `MANABI_METADATA_ROOT` | `metadata/` |
| `MANABI_REPORT_ROOT` | `data/qa_reports/` |

See `.env.example`. Deterministic metadata timestamps can be set with `MANABI_CORRECTION_CREATED_UTC` and `MANABI_CREATED_UTC`.

## Repository Layout

```text
run_etl.py                 # ETL orchestrator
src/01_acquire.py          # acquisition entry point
src/02_consolidate.py      # correction + consolidated series
src/03_thresholds.py       # threshold entry point
src/04_labels.py           # label entry point
src/05_windows.py          # window/sample entry point
src/06_split_scale.py      # split/scale entry point
src/lib/                   # ETL implementation modules
geo/                       # Versioned boundary, coordinates and masks
metadata/                  # Versioned IMERG download manifest
requirements.txt           # ETL dependencies
.env.example               # Path/timestamp overrides
```

## Main Outputs

```text
data/processed/imerg_v07_manabi_timeseries.npz
data/processed/imerg_v07_manabi_thresholds.npz
data/processed/imerg_v07_manabi_labels.npz
data/processed/task_10c/sample_index.npz
data/processed/task_10c/mlp_inputs_raw.npz
data/processed/task_10d/mlp/mlp_train.npz
data/processed/task_10d/mlp/mlp_validation.npz
data/processed/task_10d/mlp/mlp_test.npz
data/processed/task_10d/mlp/mlp_scaler.json
data/processed/task_10d/class_balance/train_class_weights.json
```

Diagnostic reports and intermediate evidence are written under `MANABI_REPORT_ROOT` and `MANABI_DATA_ROOT`.

## Reproducibility

The pipeline was verified in a local staging run. The consolidated series, thresholds, labels, sample index, raw inputs, final splits, scaler, and class weights reproduce the expected SHA-256 values, including:

```text
timeseries    157a004b076ef40714e4e5d64f51f108e5f61fb30e32fa9a6da6a1b959cfe017
thresholds    960f02baaeaf7e27a41c5d12ce4ddbb9f44357695dc18f9717d9303b1aa1014e
labels        fa38dc43655e3e2204d7ac10f1152c68070a62e7a6eb7dd1c4474dd9cae5cdc8
mlp_train     805b09e8360a32e2d2ebcd938a6facda704af047e7e2719714dde3a1711cea1e
mlp_validation b9a33eb7389b1a1d6942427aed1fe1dd8d01419ca605e482d75c18d080027985
mlp_test      59128a543f257cd84705d0e51fe668d494d1eefc040c2818d05ed87fb7e26b8c
scaler        29585c9bd5468e1458d9c6a94fc122ccbca05686a1d57048b676e360481c62e3
class_weights 727cd1544cbf89617a5a0b9e4d267229c0f4d4b3a48f458e9df888da56ac401c
```

Raw/interim data, local staging runs, and generated reports are excluded from Git.

## License

MIT. See `LICENSE`.
