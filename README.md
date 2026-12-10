# manabi-extreme-precipitation

Retrospective next-day **extreme daily precipitation** classification over **Manabí, Ecuador**, using seven days of satellite precipitation context from **NASA GPM IMERG Final Run Daily V07** (`GPM_3IMERGDF`).

> **Scope & Responsible-Use Disclaimer:** This research project predicts **extreme daily precipitation** (exceedance of a cell-specific training-period 95th percentile threshold), **NOT flooding, river discharge, inundation, or impact**. It is **not** an operational flood-warning system. All results reported in this repository are **preliminary validation-only research findings**. **No final production model has been declared, no production deployment has been completed, and both the 2022–2025 temporal test set and spatially held-out test blocks remain 100% SEALED.**

---

## 1. Scientific Problem & Target Definition

Manabí is a coastal province of Ecuador with a strong seasonal rainfall cycle and high spatial variability in wet-day frequency. For each eligible `0.1°` land grid cell $c$ and UTC label date $d$, the task is formulated as binary classification from the preceding seven daily precipitation observations (`d-7` through `d-1`):

- **Target label:** `1` if valid daily precipitation $P(d, c) > q95\_all(c)$, `0` if valid $P(d, c) \le q95\_all(c)$, and `-1` if invalid, purged, or ineligible.
- **Train-only frozen threshold (`q95_all`):** Computed strictly on the `1998–2017` training period for each cell (`11.62–29.65 mm/day` across the 158 Manabí polygon cells; median `20.13 mm/day`), producing a near-5% training base rate (~`19:1` class imbalance).
- **Geographic domain:** `29 × 21` IMERG crop (`609` cells) intersected with the official CONALI/SNGRE Manabí provincial polygon and Natural Earth 10m Land v5.1.1 mask, yielding **157 eligible land target cells** (one documented coastal conflict cell, `G13C08`/`T13C08`, is excluded from targets without altering cartographic geometry).

---

## 2. Evaluation Design (Sealed Test Protocol)

Two strictly separate evaluation tracks were frozen prior to training:

1. **Global Temporal Split (with 7-day purge windows):**
   - **Train:** `1998-01-08` to `2017-12-31` (`1,145,786` samples; `57,302` positives; `5.0011%` prevalence).
   - **Purge 1:** `2018-01-01` to `2018-01-07` (excluded from labels; input history only).
   - **Validation:** `2018-01-08` to `2021-12-31` (`228,278` samples; `8,508` positives; `3.7270%` prevalence).
   - **Purge 2:** `2022-01-01` to `2022-01-07` (excluded from labels).
   - **Test:** `2022-01-08` to `2025-09-30` — **SEALED** (not used for model selection; isolation is supported by script-level checks and audit counters, without operating-system syscall tracing to prove no external process accessed those files).
2. **Spatial Protocol C (`B1`–`B4`, Buffer Chebyshev 6):**
   - The `157` eligible land cells are partitioned into four contiguous latitudinal blocks (`44, 38, 39, 36` cells) separated by a **Chebyshev-6 exclusion buffer** (minimum center-to-center distance of 7 cells so that `7 × 7` patches of radius 3 have zero direct pixel overlap), with fold-specific scalers and class weights.
   - Under Protocol C, validation evaluates **permitted non-holdout, non-buffer cells** during `2018–2021`; the geographically held-out block is reserved exclusively for the sealed `2022–2025` test split. Accordingly, spatial validation results do **not** establish generalization to completely unseen geographic regions.

---

## 3. Verified Validation Results (2018–2021 Only)

All metrics below are **validation-only** results from the completed 23-experiment neural matrix (Task 13I) and deterministic baseline evaluation (Task 13J.2B), using **stepwise Average Precision (AP) with grouped ties** as the primary metric.

### 3.1 Global Temporal Validation (`N = 228,278`, Prevalence `3.7270%`)

| Model / Baseline | Pool | Input Representation | Global Val AP (Primary) |
| :--- | :---: | :--- | :---: |
| `T11-BLN-CLIM` (per-cell climatology) | P0 | Per-cell training prevalence | `0.037233` |
| `T11-BLN-PERSIST` (previous-day rainfall) | P0 | Raw $P(d-1, c)$ (`mm/day`) | `0.104463` |
| `T11-BLN-PERSIST-Q95` (normalized persistence) | P0 | $P(d-1, c) / q95\_all(c)$ | `0.106278` |
| **`T11-MLP-M`** (reference MLP, seed 42, `9,345` params) | P1 | `(B, 7)` `log1p` + z-score | **`0.114873`** |
| **`T11-CNN-M`** (reference CNN, seed 42, `72,289` params) | P1 | `(B, 14, 7, 7)` patch + validity mask | **`0.133344`** |

Using a descriptive moving-block temporal bootstrap (`B = 1,000`, block length `L = 28` days, common random numbers), the **paired AP difference (`T11-CNN-M − T11-MLP-M`)** has a descriptive 95% interval of **`[+0.007335, +0.031957]`** (observed difference `+0.018471`). This is a descriptive validation interval for the paired difference—not an individual model AP interval and not a formal statistical significance test.

![Paired AP difference CNN-M vs MLP-M](reports/task_13j_comparison/figures/paired_ap_difference_cnn_m_vs_mlp_m.svg)

### 3.2 Spatial Protocol C Validation (`B1`–`B4`, Permitted Non-Holdout Cells)

- **`MLP-SPAT` 4-fold mean AP:** `0.1196096` (beats all three P0 baselines on `4 / 4` folds, though its margin over `PERSIST-Q95` on fold `B3` is only `+0.000194`).
- **`CNN-SPAT` 4-fold mean AP:** `0.1346299` (beats all three P0 baselines on `4 / 4` folds).
- **Paired fold AP differences (`CNN-SPAT − MLP-SPAT`):** `B1: +0.0272141`, `B2: +0.0241567`, `B3: +0.0091322`, `B4: -0.0004218`.

Spatial validation performance varies substantially across blocks, and CNN's advantage over MLP is **not uniform** across all folds (CNN trails MLP slightly on fold `B4`).

![Validation AP by spatial block](reports/task_13j_comparison/figures/validation_ap_by_spatial_block.svg)

### 3.3 Provisional Candidate Shortlist (No Production Winner Declared)

Following the audited screening gates (Task 13J.3B–13J.3C), three provisional candidates advance for further research:
1. **`T11-MLP-M` (`P1 — SPATIALLY EVALUATED`):** Compact, fast, and highly stable across seeds (`42/43/44` AP SD `0.000473`).
2. **`T11-CNN-M` (`P1 — SPATIALLY EVALUATED`):** Strongest spatially evaluated discrimination (`7 × 7` spatial context consistent with center-only ablation), with higher seed dispersion (`SD 0.003062`) and higher training wall time (`~10.8×` MLP-M due to CPU patch extraction).
3. **`T11-MLP-S` (`P2 — CONDITIONAL — GLOBAL TEMPORAL EVIDENCE ONLY`):** Compact `2,625`-parameter MLP (`AP 0.116212` on seed `42`), advancing strictly as a conditional candidate; its marginal `L = 28` interval overlaps `MLP-M`, no paired bootstrap vs. `MLP-M` exists, and both multi-seed and spatial `B1`–`B4` validation remain outstanding.

---

## 4. Reproducible ETL Pipeline

The downstream ETL is versioned under `src/` and can be run without touching the original `data/` tree. Step `01` reuses the Task 06 smoke-test evidence (`data/task_06_smoke_test/` and `task_06_evidence.zip`) as a validated acquisition cache:

```text
src/01_acquire.py       # CMR manifest + Earthdata DAP4 acquisition
src/02_consolidate.py   # audit/correct yearly arrays + consolidated series
src/03_thresholds.py    # frozen q95 thresholds and eligibility
src/04_labels.py        # binary extreme-precipitation labels
src/05_windows.py       # 7-day histories, sample index, raw MLP inputs
src/06_split_scale.py   # train-only scaling, final split files, class weights
run_etl.py              # orchestrator
```

```bash
python -m pip install -r requirements.txt
python run_etl.py --steps 1 --acquire-args -- --limit 5   # pilot acquisition
python run_etl.py --steps 2,3,4,5,6                       # rebuild downstream artifacts
```

Path roots can be overridden with `MANABI_DATA_ROOT`, `MANABI_GEO_ROOT`, `MANABI_METADATA_ROOT`, and `MANABI_REPORT_ROOT` (see `.env.example`). A local staging run is:

```bash
# Reuse existing corrected arrays in the staging copy, then rebuild downstream artifacts.
python run_etl.py --steps 2 --data-root data_etl_run/data --skip-audit --skip-correction
python run_etl.py --steps 3,4,5,6 --data-root data_etl_run/data
```

The versioned lightweight inputs are under `geo/` and `metadata/`; `data_etl_run/` is ignored by Git. Final split/scaler hashes were verified bit-identical to the original pipeline.

---

## 5. Repository Structure & Navigating the Notebook

This repository reflects the audited project layout (keeping original report directories intact to preserve SHA-256 audit manifests):

```text
manabi-extreme-precipitation/
├── notebook.ipynb          # Primary 12-section public research notebook (pre-rendered outputs)
├── README.md               # Project overview, validation summary, and data/reproducibility guide
├── LICENSE                 # MIT License (code only)
├── pyproject.toml          # Python 3.11.15 project dependencies (Windows/CUDA 12.1 pinned)
├── uv.lock                 # Locked dependency manifest
├── .python-version         # Pinned Python 3.11.15
├── .gitignore              # Excludes .venv/, data/, checkpoints, logs, archives & local audits
├── docs/                   # Dataset design specification and data pipeline documentation
├── src/                    # Early data verification and geographic mask scripts (Tasks 01–07)
└── reports/                # Curated EDA, training matrix, audits, baselines & comparison scorecards
    ├── task_07_visualizations/      # Geographic land mask and G13C08 conflict SVGs
    ├── task_10e/                    # Spatial block and Protocol C design SVGs & report
    ├── task_12_eda/                 # Training-only EDA JSON summaries, report & 6 SVGs
    ├── task_13i_training_matrix/    # 23-run training script (task13i_matrix.py) & validation summaries
    ├── task_13j_audit/              # Independent read-only technical & bootstrap audits (13J.1A–1D)
    ├── task_13j_baselines/          # Baseline evaluation script (evaluate_baselines.py) & CSV/JSON metrics
    └── task_13j_comparison/         # Comparison script (build_comparison.py), scorecards & 2 SVG figures
```

*Note:* The main training, baseline, and comparison scripts (`task13i_matrix.py`, `evaluate_baselines.py`, `build_comparison.py`) currently reside in their respective `reports/` subdirectories rather than `src/` so that existing audit checksums remain valid.

### Navigating `notebook.ipynb`
Start with [`notebook.ipynb`](notebook.ipynb). It contains 12 ordered sections (18 Markdown cells and 5 lightweight Python standard-library code cells) with pre-rendered outputs covering training-only EDA, global temporal validation, spatial Protocol C validation, seed stability/ablations, calibration, measured compute cost, and the provisional shortlist. The code cells load curated aggregate JSON/CSV summaries under `reports/` without requiring GPU/PyTorch or accessing sealed test data; note that re-executing code cells 2 and 3 also regenerates and overwrites two SVG figures in `reports/task_13j_comparison/figures/` (`paired_ap_difference_cnn_m_vs_mlp_m.svg` and `validation_ap_by_spatial_block.svg`).

---

## 6. Environment & Reproducibility

- **Python version:** `3.11.15` (see `.python-version`).
- **Environment constraints (honest disclosure):** `pyproject.toml` and `uv.lock` currently pin `torch==2.5.1+cu121` and `environments = ["sys_platform == 'win32'"]`, matching the Windows + CUDA 12.1 workstation used for the 23 Task 13I training runs (`4.4905 h` total measured wall time). Linux/macOS or CPU-only users who wish to re-run training will need to install a platform-compatible PyTorch build manually.
- **Reading/re-running `notebook.ipynb`:** The 5 code cells in `notebook.ipynb` use only the Python 3.11 standard library (`pathlib`, `csv`, `json`, `xml.sax.saxutils`) and can be inspected or executed without PyTorch, raw datasets, or access to sealed test splits. Re-running code cells 2 and 3 overwrites `reports/task_13j_comparison/figures/paired_ap_difference_cnn_m_vs_mlp_m.svg` and `reports/task_13j_comparison/figures/validation_ap_by_spatial_block.svg`.

---

## 7. Data Access, Attribution & Citations

**Downloaded datasets are not included in this repository** (`data/` is excluded via `.gitignore`) and must be obtained separately from their original providers:

1. **NASA GPM IMERG Final Run Daily V07 (`GPM_3IMERGDF`):**
   - **DOI:** `10.5067/GPM/IMERGDF/DAY/07`
   - **Access:** Requires a free NASA Earthdata Login account. Store authentication credentials in a local `~/.netrc` file **outside** this repository (`.netrc` is excluded by `.gitignore`; never commit credentials or tokens).
2. **Geographic Masks & Administrative Boundaries:**
   - **Natural Earth:** 10m Land v5.1.1 (used as the land/ocean mask).
   - **CONALI / SNGRE (Ecuador):** Official Manabí provincial administrative polygon (used strictly as the target boundary, not as flood or impact labels).

Refer to `docs/dataset_design.md` and `docs/data_pipeline.md` for full data-engineering and preprocessing specifications.

---

## 8. Known Limitations & Planned Future Work

- **Uncalibrated neural probabilities:** Raw neural sigmoid outputs show substantially poorer Brier score and unweighted log loss than `T11-BLN-CLIM`. Positive class weighting (`pos_weight ≈ 19.0`) and train-to-validation prevalence shift (`5.00% → 3.73%`) may contribute, but causal attribution has not been isolated. Post-hoc calibration on validation is required before any probabilistic interpretation.
- **Pending verification for conditional P2 candidate:** `T11-MLP-S` requires multi-seed (`43/44`) and Spatial Protocol C (`B1`–`B4`) validation before any promotion beyond conditional status.
- **Sealed test evaluation:** Temporal test (`2022–2025`) and spatial holdout test blocks remain sealed until a final model configuration, calibration map, and operating threshold are frozen for a single, one-shot test evaluation.
- **No deployment implemented:** Serving latency, API packaging, and cloud/infrastructure costs have not been measured or implemented.

---

## 9. License

The project's source code and notebook are released under the **MIT License** (see [`LICENSE`](LICENSE)). The MIT License applies **only to this project's code** and does not replace or modify the terms, attribution requirements, or conditions of external datasets (NASA GPM IMERG, Natural Earth, CONALI/SNGRE).
