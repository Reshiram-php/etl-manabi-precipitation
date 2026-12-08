# Pre-Test Scientific Protocol Freeze Summary (Task 13J.9D)

> **Governance:** Temporal TEST (`2022-01-08` to `2025-09-30`) and reserved Spatial Protocol C holdout blocks remain **100% SEALED**. No final model winner or operational threshold has been selected. Separate explicit user authorization is required before any test access.

## 1. Frozen Models (Seed 42, `best.pt`)
- **Global primary:** `T11-CNN-M` (`112ed8c1...`), `T11-MLP-M` (`70bb162b...`).
- **Spatial Protocol C:** `T11-CNN-SPAT-B1..B4` and `T11-MLP-SPAT-B1..B4` (all 10 checkpoints SHA-256 verified before and after validation inference).

## 2. Frozen Platt Calibrators (`VAL-CAL-FIT`: `2018-01-08` to `2019-12-31`, unweighted)
| Model | `a` (slope) | `b` (intercept) | Fit `N` | Fit Pos. | Fit Prev. |
| :--- | :---: | :---: | ---: | ---: | :---: |
| `T11-CNN-M` | `0.949241` | `-3.120485` | `113,511` | `4,678` | `4.1212%` |
| `T11-MLP-M` | `0.835234` | `-2.916881` | `113,511` | `4,678` | `4.1212%` |
| `T11-CNN-SPAT-B1` | `1.131852` | `-3.163895` | `40,488` | `1,544` | `3.8135%` |
| `T11-CNN-SPAT-B2` | `1.142814` | `-3.008038` | `18,798` | `773` | `4.1121%` |
| `T11-CNN-SPAT-B3` | `0.798228` | `-2.705732` | `18,798` | `830` | `4.4154%` |
| `T11-CNN-SPAT-B4` | `0.775143` | `-2.760238` | `46,272` | `2,041` | `4.4109%` |
| `T11-MLP-SPAT-B1` | `0.760716` | `-2.846200` | `40,488` | `1,544` | `3.8135%` |
| `T11-MLP-SPAT-B2` | `0.776325` | `-2.813373` | `18,798` | `773` | `4.1121%` |
| `T11-MLP-SPAT-B3` | `0.810692` | `-2.903454` | `18,798` | `830` | `4.4154%` |
| `T11-MLP-SPAT-B4` | `0.884680` | `-2.916519` | `46,272` | `2,041` | `4.4109%` |

## 3. Frozen Evaluation Protocol
- **Discrimination:** Stepwise grouped-tie `AP` (primary), `ROC-AUC` (secondary).
- **Calibration:** `Brier`, unweighted `LogLoss`, quantile `ECE (M=15)`, reliability diagrams, mean probability vs. prevalence, upper-tail diagnostics.
- **Threshold sensitivity:** Fixed grid `t ∈ {0.05, 0.10, 0.15, 0.20, 0.30}` + FIT `F1`/`F2` descriptive references.
- **Bootstrap:** Circular Block Bootstrap (`B=1,000`, `L=28` days, `seed=42`, grouped dates, descriptive paired percentile 95% CIs).
- **Deterministic inference:** `model.eval()`, `torch.no_grad()`, `shuffle=False`, `num_workers=0`, `batch_size` `512` (MLP) / `256` (CNN).

## 4. Evaluation Tracks (Reported Separately)
- **Track 1 — Global Temporal (2022-01-08 to 2025-09-30):** T11-CNN-M vs. T11-MLP-M (seed = 42) and P0 baselines (CLIM, PERSIST, PERSIST-Q95), using frozen 2018-2019 global Platt parameters and paired CBB (B=1,000, L=28, seed=42).
- **Track 2 — Spatial Generalization (Protocol C, B1-B4):** T11-CNN-SPAT-B1..B4 vs. T11-MLP-SPAT-B1..B4 on reserved spatial holdout blocks using test_context_mask and frozen 2018-2019 fold-specific Platt parameters.
- **Separation rule:** Both tracks will be reported separately; metrics will **not** be combined into a composite score to choose a winner, and **no calibrators or thresholds will be refitted or adjusted after opening TEST**.

## 5. Environment & Script Provenance
- **Environment:** Python 3.11.15 | PyTorch 2.5.1+cu121 | NumPy 2.4.6 | scikit-learn: not installed in .venv (Platt/PAVA/metrics implemented directly in NumPy).
- Full SHA-256 and byte-size inventories for 15 input data/manifest files and 8 pipeline/calibration scripts are recorded in pretest_freeze_manifest.json (schema_version = 1.1).

## 6. Sealing Access Audit & Limitations
- **Observed evidence:** Script-level split guards, all_split_validation = True, holdout_cell_overlap = 0, buffer_cell_overlap = 0, unchanged checkpoint SHA-256 hashes, and zero access to mlp_test.npz or test_sample_index.
- **Governance declarations:** Temporal TEST and reserved spatial holdout remain sealed; separate explicit authorization is required for one-shot evaluation.
- **Audit limitations:** Script-level checks and checksums do **not** constitute OS-level syscall/I/O tracing proving that no external process read local files on disk; fold_manifest.npz archives were hashed in binary mode without reading sealed keys.

## 7. Calibration Artifact Provenance, Bootstrap Scope & Git Tracking (Task 13J.9F)
- **Calibration artifacts:** All 12 global and Protocol C calibration artifacts under reports/task_13j_calibration/ are inventoried with byte sizes and SHA-256 hashes in pretest_freeze_manifest.json (schema_version = 1.2).
- **Bootstrap scope by track:** CBB (B=1,000, L=28, seed=42) applies strictly to **Track 1** (global temporal comparison). **Track 2** (Protocol C) reports B1, B2, B3, and B4 separately without automatically applying global CBB, without combining metrics across tracks, and without selecting winners or operational thresholds from reserved results.
- **Git tracking status:** notebook.ipynb is tracked (modified locally from Tasks 13J.8B/8F, uncommitted); reports/task_13j_calibration/ and reports/task_13j_pretest_freeze/ are ignored by .gitignore line 41 (/reports/*; .gitignore unmodified).
