# Task 12 EDA - Training-Only Data Review

## Scope

- Task 12 is a training-only exploratory data analysis for the Manabi flood dataset.
- Validation and test features, labels, precipitation values, and metrics were not inspected.
- The test-set protocol remains sealed; no validation/test payload bytes were decompressed.
- No derived NPZ dataset and no root notebook were created.

## Training inventory

- Training samples: **1,145,786**.
- Eligible target cells: **157**.
- Unique training label dates: **7,298**.
- Training history days: **7,304** (1998-01-01 to 2017-12-30).
- Training label dates: **1998-01-08** to **2017-12-31**.
- Positive training labels: **57,302**; negative: **1,088,484**.
- Overall training prevalence: **0.050011**.

## Label prevalence

- Per-cell prevalence ranges from **0.049877** (T16C05) to **0.050014** (T03C14).
- Lowest monthly prevalence: **0.000000** in **1998-11**.
- Highest monthly prevalence: **0.390021** in **1998-04**.
- Lowest yearly prevalence: **0.029376** in **2004**.
- Highest yearly prevalence: **0.116820** in **1998**.
- Full cell-level and temporal results are in `train_cell_summary.csv` and `train_temporal_summary.csv`.

## Precipitation and wet-day structure

- Target-cell training days analyzed: **1,146,728**.
- Daily precipitation minimum/maximum: **0.000** / **273.650** mm/day.
- Mean daily precipitation: **3.689** mm/day; p95: **20.765**; p99: **49.065**.
- Zero-precipitation share: **0.451838**; wet-day share: **0.548162**.
- Per-cell wet-day fraction ranges from **0.429354** to **0.789567**.
- Monthly mean climatology ranges from **0.400** to **10.151** mm/day.

## Raw seven-day MLP lag structure

- Lag rows: **1,145,786** training samples per lag; seven daily lags per sample.
- Zero-value fraction by lag ranges from **0.451815** to **0.452177**.
- Most recent lag (1 day before label) mean: **3.679** mm/day.
- Oldest lag (7 days before label) mean: **3.691** mm/day.
- All historical indices precede their label date, are consecutive, and lie inside the approved training history span.
- Raw values were derived from the training precipitation prefix and `history_indices`; scaled `mlp_train.npz` features were not used.

## Physical read isolation

- Analytical isolation: **PASS**; only train records were summarized.
- Physical read isolation: **PASS**.
- NPZ member reads recorded: **15**.
- Strict mixed-split prefix reads: **10**.
- Decompressed bytes: **138,264,760**.
- Member bytes left undecompressed: **53,386,947**.
- Test payload bytes decompressed: **0**.
- Validation payload bytes decompressed: **0**.
- `label_observation_valid`, `split`, validation/test fold members, and validation/test NPZ archives were not opened.
- The test-set protocol was not used for chart scales, bins, normalization, or any EDA decision.

## Inputs and byte ranges

| Input | SHA-256 | Scope | Read mode |
|---|---|---|---|
| `data/processed/task_10c/sample_index.npz` | `e9a629b377b7f60dd71025d1bdeae75612bd61c2cc88d829abaf398f97191da0` | train prefix only | DEFLATED C-order prefix |
| `data/processed/imerg_v07_manabi_timeseries.npz` | `157a004b076ef40714e4e5d64f51f108e5f61fb30e32fa9a6da6a1b959cfe017` | train history prefix only | DEFLATED C-order prefix/full static |
| `data/processed/imerg_v07_manabi_thresholds.npz` | `960f02baaeaf7e27a41c5d12ce4ddbb9f44357695dc18f9717d9303b1aa1014e` | static metadata | DEFLATED full train-independent metadata |
| `data/processed/task_10f/spatial_block_assignment.csv` | `1ec8950040135f6bbfbb5c0ac684aff37483aa45669c85b0c530bdcbc9603d83` | static metadata | standard CSV |
| `data/processed/task_10f/approved_configuration.json` | `a560d51a20d04c44ce35637bf02b58e5cf4a5d13c56ed5da617d2073f78c7532` | static metadata | standard JSON |

Exact member-level header and payload ranges are recorded in `train_read_isolation_audit.json`.

## Figures

- `figures/01_train_label_prevalence_by_cell.svg`
- `figures/02_train_label_monthly_prevalence.svg`
- `figures/03_train_daily_precipitation_distribution.svg`
- `figures/04_train_precipitation_monthly_climatology.svg`
- `figures/05_train_wet_day_fraction_by_cell.svg`
- `figures/06_train_mlp_lag_distribution.svg`

## Reproduction

```powershell
.\.venv\Scripts\python.exe reports\task_12_eda\scripts\build_task_12_eda.py
.\.venv\Scripts\python.exe reports\task_12_eda\scripts\validate_task_12_eda.py
.\.venv\Scripts\python.exe -m unittest discover -s reports\task_12_eda\tests -v
.\.venv\Scripts\python.exe reports\task_12_eda\scripts\finalize_task_12_eda.py
.\.venv\Scripts\python.exe reports\task_12_eda\scripts\validate_task_12_eda.py
```

Output checksums are stored in `checksums.sha256`. Input hashes and scopes are stored in `input_register.csv`.

## Limitations and warnings

- This EDA is descriptive; it does not train, benchmark, or select a model.
- The spatial grid is the IMERG 29 x 21 storage grid; non-target cells are not summarized.
- q95 thresholds are reused as static metadata and were not recalculated.
- Validation and test data remain unavailable to later reporting until a separately approved phase.
