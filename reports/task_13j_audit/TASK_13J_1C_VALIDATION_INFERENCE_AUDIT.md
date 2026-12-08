# Task 13J.1C — Validation Diagnostics and Uncertainty Analysis Report

> **Mode:** Strictly read-only, validation-only evaluation (`python -B`, zero files created, edited, moved, or deleted; zero test data accessed).
> **Scope:** All **23 mandatory P1/P2 saved `best.pt` checkpoints** from Task 13I, evaluated strictly on their corresponding validation splits, keeping **Global Temporal (15 runs)** and **Spatial Protocol C (8 runs, folds `B1`–`B4`)** strictly separate.
> **Non-goals:** No model training/retraining, no test-set access, no threshold re-optimization, no probability recalibration, no P0 baseline execution, no final model selection or winner declaration, and no unapproved bootstrap CI computation.

---

## 1. Executive Summary

- **Preflight & Validation Isolation:** **PASS.** All 23 checkpoints were evaluated strictly on validation data (`2018-01-08` to `2021-12-31`; history windows strictly $\le$ `2021-12-30`). Zero test files (`mlp_test.npz`), zero test manifest keys (`test_sample_index`, `test_context_mask`), and zero `2022–2025` dates or labels were loaded.
- **Independent Metric Recomputation (`23 / 23` runs):** **PASS (with 1 minor float32 boundary-sample note).** Forward-pass recomputations from every saved `best.pt` match stored Task 13I `result.json` values to floating-point precision: $|\Delta\text{AP}| \le 3.14 \times 10^{-8}$, $|\Delta\text{ROC-AUC}| \le 1.18 \times 10^{-6}$, $|\Delta\text{Brier}| \le 1.93 \times 10^{-8}$, and $|\Delta\text{LogLoss}| \le 1.19 \times 10^{-7}$. Confusion matrices (`TP/FP/TN/FN`) and `F1` at the stored validation-F1 threshold match **identically (`[0, 0, 0, 0]`, $\Delta\text{F1} = 0.0$)** for **22 / 23** runs; `T11-MLP-SPAT-B2` differs by 1 boundary sample (`TP 600` vs. stored `601`, `FN 813` vs. `812`, $\Delta\text{F1} = -0.000328$) under batch size `4096` vs. training eval batch size `512`.
- **Per-Cell Average Precision:** **Zero undefined cells (`0` undefined)** across all 23 runs (`157/157` cells on Global Temporal; `56/56`, `26/26`, `26/26`, and `64/64` permitted validation cells on Spatial `B1`–`B4`), with `1,454` valid days and `42–68` positives per cell. Macro per-cell AP is consistently higher than pooled AP across every run (e.g., `T11-MLP-M`: `0.1309` macro vs. `0.1149` pooled; `T11-CNN-M`: `0.1470` macro vs. `0.1333` pooled).
- **Critical Protocol C Structural Clarification:** Under approved Protocol C ([TASK_10F_REPORT.md](file:///D:/manabi-flood-prediction/reports/task_10f/TASK_10F_REPORT.md)), each spatial fold's `validation_sample_index` evaluates the **permitted non-holdout, non-buffer (`train_cell_positions`) cells** (`56, 26, 26, 64` cells) during `2018–2021`, with **zero** samples from the held-out spatial block (`holdout_cell_positions`), which belongs exclusively to the sealed `2022–2025` test split. Accordingly, spatial per-cell AP in Task 13J.1C characterizes those approved validation cells, **not** unseen held-out geographic blocks.
- **F2 Sensitivity (`beta = 2` at stored validation-F1 threshold):** Because recall (`0.425–0.558`) is ~`3×–4.5×` higher than precision (`0.114–0.164`) at the stored F1-optimal thresholds, `F2` (`0.303–0.343`) is consistently `+0.10` to `+0.12` higher than `F1` (`0.187–0.241`), while preserving broad directional ordering across architectures.
- **Calibration Diagnostics:** All 23 models exhibit strong upward probability inflation caused by `BCEWithLogitsLoss(pos_weight ≈ 19.0)`: mean predicted probability ranges from `0.261` to `0.345` against actual validation prevalence of `0.0354–0.0409` (`~7.0×–9.1×` inflation). Raw outputs are **uncalibrated** and must not be interpreted as well-calibrated event probabilities.
- **Uncertainty / Bootstrap Gate Triggered:** [task_11_experimental_design.md](file:///D:/manabi-flood-prediction/reports/task_11_experimental_design.md#L137) specifies only high-level descriptive temporal block bootstrap parameters (`28`-day blocks, `1,000` replicates, sensitivity at `7` and `56` days) and omits resampling unit, block-sampling scheme, seed, CI estimator, zero-class handling, and threshold-handling rule. Per Task 13J.1C rules, **no unapproved CIs were computed**; a complete, justified bootstrap proposal is provided in Section 9 for explicit user approval.
- **Final Verdict:** **`PASS WITH WARNINGS`**.

---

## 2. Preflight and Validation-Isolation Verification

All preflight checks executed in read-only mode via `python -B` using the project virtual environment (`D:\manabi-flood-prediction\.venv\Scripts\python.exe`, Python `3.11.15`, PyTorch `2.5.1+cu121`, NumPy `2.4.6`, GPU `NVIDIA GeForce GTX 1050 Ti 4 GB`).

### 2.1 Global Temporal Validation Split Isolation
- **Tabular validation file:** [mlp_validation.npz](file:///D:/manabi-flood-prediction/data/processed/task_10d/mlp/mlp_validation.npz)
  - Samples: `228,278` (`8,508` positives, `219,770` negatives; prevalence = `0.03727035` / `3.7270%`).
  - `sample_index` range: `1,145,786 .. 1,374,063` (strictly monotonic, zero overlap with train or test indices).
- **Master index cross-check:** [sample_index.npz](file:///D:/manabi-flood-prediction/data/processed/task_10c/sample_index.npz) sliced **strictly** at `val_idx`:
  - Unique `split` labels: `{'validation'}` only.
  - Labels identical to `mlp_validation.npz['y']`.
  - Date range: `2018-01-08` to `2021-12-31` (`1,454` unique validation dates $\times$ `157` eligible target cells = `228,278` samples; `eligible_cell_ordinals` `0..156`).
- **IMERG time-series history slice:** [imerg_v07_manabi_timeseries.npz](file:///D:/manabi-flood-prediction/data/processed/imerg_v07_manabi_timeseries.npz) sliced **strictly** up to the maximum validation target date index (`max_hist_date = 2021-12-30`). Zero `2022–2025` frames were read into memory.

### 2.2 Spatial Protocol C Fold Manifest Isolation (`B1`–`B4`)
From [primary_4_blocks_buffer_6](file:///D:/manabi-flood-prediction/data/processed/task_10f/folds/primary_4_blocks_buffer_6) (`B1`–`B4` `fold_manifest.npz`), **only** `validation_sample_index`, `train_cell_positions`, `buffer_cell_positions`, `holdout_cell_positions`, and `train_context_mask` were read. Neither `test_sample_index` nor `test_context_mask` was accessed.

| Fold | Validation Samples ($N$) | Positives | Negatives | Prevalence | Validation Cells (= `train_cell_positions`) | Holdout Cells (`holdout_cell_positions`) | Val $\cap$ Holdout | Val $\cap$ Buffer | `train_context_mask` True Cells |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `B1` | `81,424` | `2,881` | `78,543` | `0.035383` | `56` | `44` | `0` | `0` | `128` |
| `B2` | `37,804` | `1,413` | `36,391` | `0.037377` | `26` | `38` | `0` | `0` | `108` |
| `B3` | `37,804` | `1,546` | `36,258` | `0.040895` | `26` | `39` | `0` | `0` | `108` |
| `B4` | `93,056` | `3,645` | `89,411` | `0.039170` | `64` | `36` | `0` | `0` | `139` |

- **Critical Protocol C Verification:** In every fold, `validation_sample_index` maps exclusively to `2018–2021` samples on `train_cell_positions` (permitted non-holdout, non-buffer cells). Holdout block cells exist **exclusively** in the sealed `2022–2025` test split.
- **Scaler Isolation:** All fold scalers (`mlp_scaler.json`: `transform=log1p`, `fit_split=train`; `spatial_scaler.json`: `transform=none`, `fit_split=train`) and global scalers were verified to be fitted on training data only.

---

## 3. Inference Implementation and Preprocessing Verification

- **Reference Code Audited:** [task13i_matrix.py](file:///D:/manabi-flood-prediction/reports/task_13i_training_matrix/task13i_matrix.py).
- **MLP Preprocessing:** Exact replication of `(np.log1p(np.maximum(X, 0.0)) - mean) / std` in `float32` using each run's corresponding global or fold-specific `mlp_scaler.json`.
- **CNN Patch Extraction & Preprocessing:** Vectorized `PatchExtractor` implementation verified directly against `task13i_matrix.py`'s reference `PatchExtractor.extract_center` across global and all four spatial folds (`B1`–`B4`), achieving **`vec_max_diff = 0.0`** (bit-identical `float32` tensors).
  - Standard CNN runs use `log1p`-transformed 7-day precipitation patches stacked with the valid-context mask channel (8 channels total, `13 × 13` spatial patch), respecting `train_context_mask` for `B1`–`B4`.
  - Ablation runs preserve their exact checkpoint-specified preprocessing: `T11-CNN-M-CENTER` (center-only patch) and `T11-CNN-M-NOMASK` (7 precipitation channels without mask channel).
- **Checkpoint Loading & Integrity:** All 23 `best.pt` files were loaded cleanly with `map_location='cpu'`, instantiated via `task13i_matrix.py`'s exact architecture definitions, moved to `cuda:0` in `model.eval()` with `torch.no_grad()`, and verified to produce finite logits and probabilities (`0` NaNs, `0` Infs). Total forward-pass + diagnostic runtime across all 23 checkpoints: `28.85 s`.
- **`min_delta = 1e-4` Preservation:** For the two runs flagged in Task 13J.1A/1B (`T11-MLP-SPAT-B2` and `T11-MLP-STAB-S43`), evaluation used the **actual saved `best.pt` weights** (`Epoch 1` and `Epoch 2`, respectively), not the unsaved later epochs (`Epoch 2` and `Epoch 4`).

---

## 4. Global Temporal Diagnostics

**Evaluation Track 1 — Global Temporal Validation Split:** `N = 228,278` samples (`8,508` positives, `219,770` negatives, prevalence = `0.037270`, `157` eligible land cells, `1,454` dates from `2018-01-08` to `2021-12-31`).

### 4.1 Independently Recomputed Metrics — All 15 Global Temporal Runs

| Run ID | Group | Seed | Best Ep | Recomputed AP | Stored AP | ROC-AUC | Stored Thr | Precision | Recall | F1 | F2 (@Thr) | Brier | LogLoss | Mean Prob | Macro Cell AP |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `T11-MLP-M` | P1 Ref | 42 | 1 | `0.114873` | `0.114873` | `0.814583` | `0.706057` | `0.127094` | `0.487776` | `0.201647` | `0.311164` | `0.168023` | `0.484458` | `0.322259` | `0.130887` |
| `T11-CNN-M` | P1 Ref | 42 | 3 | `0.133344` | `0.133344` | `0.835880` | `0.730101` | `0.138758` | `0.509285` | `0.218095` | `0.331985` | `0.175823` | `0.513537` | `0.340300` | `0.147005` |
| `T11-CNN-M-CENTER` | P2 Abl | 42 | 3 | `0.115502` | `0.115502` | `0.813420` | `0.704096` | `0.130879` | `0.458862` | `0.203667` | `0.305664` | `0.155116` | `0.455688` | `0.307575` | `0.130525` |
| `T11-CNN-M-NOMASK` | P2 Abl | 42 | 3 | `0.131136` | `0.131136` | `0.835888` | `0.738921` | `0.145428` | `0.463564` | `0.221399` | `0.322475` | `0.143957` | `0.409242` | `0.261066` | `0.145972` |
| `T11-MLP-S` | P2 Cap | 42 | 2 | `0.116212` | `0.116212` | `0.815181` | `0.708739` | `0.126374` | `0.511989` | `0.202713` | `0.317952` | `0.168445` | `0.478225` | `0.315544` | `0.133484` |
| `T11-MLP-D` | P2 Cap | 42 | 1 | `0.114598` | `0.114598` | `0.814310` | `0.715907` | `0.128809` | `0.459567` | `0.201220` | `0.303633` | `0.167371` | `0.486665` | `0.326139` | `0.130283` |
| `T11-CNN-S` | P2 Cap | 42 | 3 | `0.134794` | `0.134794` | `0.839281` | `0.715672` | `0.137525` | `0.528326` | `0.218241` | `0.336871` | `0.171909` | `0.500795` | `0.336419` | `0.151131` |
| `T11-MLP-M-LR3E4` | P2 LR | 42 | 3 | `0.114380` | `0.114380` | `0.815058` | `0.715427` | `0.128259` | `0.487424` | `0.203080` | `0.312439` | `0.162456` | `0.463683` | `0.302798` | `0.130151` |
| `T11-MLP-M-LR3E3` | P2 LR | 42 | 1 | `0.115541` | `0.115541` | `0.815254` | `0.710680` | `0.127223` | `0.488481` | `0.201870` | `0.311549` | `0.168787` | `0.486904` | `0.323300` | `0.131691` |
| `T11-CNN-M-LR3E4` | P2 LR | 42 | 2 | `0.128021` | `0.128021` | `0.832459` | `0.707928` | `0.138040` | `0.494593` | `0.215839` | `0.326121` | `0.155088` | `0.440973` | `0.290718` | `0.142591` |
| `T11-CNN-M-LR3E3` | P2 LR | 42 | 9 | `0.136782` | `0.136782` | `0.817979` | `0.714256` | `0.140888` | `0.475787` | `0.217401` | `0.322478` | `0.146119` | `0.424129` | `0.273628` | `0.153513` |
| `T11-MLP-STAB-S43` | P2 Seed | 43 | 2* | `0.115819` | `0.115819` | `0.815544` | `0.727521` | `0.126289` | `0.505289` | `0.202073` | `0.315764` | `0.166943` | `0.473940` | `0.301843` | `0.132163` |
| `T11-MLP-STAB-S44` | P2 Seed | 44 | 2 | `0.115330` | `0.115330` | `0.814958` | `0.725338` | `0.126387` | `0.496827` | `0.201511` | `0.313218` | `0.172515` | `0.494253` | `0.319403` | `0.130974` |
| `T11-CNN-STAB-S43` | P2 Seed | 43 | 3 | `0.129714` | `0.129714` | `0.836090` | `0.689000` | `0.144550` | `0.504584` | `0.224723` | `0.336806` | `0.139813` | `0.396037` | `0.263492` | `0.143807` |
| `T11-CNN-STAB-S44` | P2 Seed | 44 | 6 | `0.127257` | `0.127257` | `0.831570` | `0.753564` | `0.139489` | `0.447109` | `0.212639` | `0.310262` | `0.148856` | `0.425248` | `0.261730` | `0.142877` |

*\* `T11-MLP-STAB-S43` saved `best.pt` at Epoch 2 (`AP = 0.115819`) due to `min_delta = 1e-4`; Epoch 4 recorded `AP = 0.115845` without saving weights.*

### 4.2 Derived Global Temporal Comparisons (Descriptive Only)
- **P1 Reference Contrast (`T11-CNN-M` vs. `T11-MLP-M`, seed 42):** CNN-M exceeds MLP-M by `+0.018471` AP (`0.133344` vs. `0.114873`), `+0.021297` ROC-AUC, `+0.016448` F1, `+0.020820` F2, and `+0.016118` macro per-cell AP.
- **Spatial-Context Ablation (`T11-CNN-M-CENTER` vs. `T11-CNN-M` & `T11-MLP-M`):** Restricting the CNN to the center pixel drops AP from `0.133344` to `0.115502` (`-0.017842`), collapsing essentially to `T11-MLP-M` (`0.114873`, difference `+0.000628`). This confirms that the CNN's validation AP gain comes from the `13 × 13` spatial neighborhood rather than architectural overhead alone.
- **Mask-Channel Ablation (`T11-CNN-M-NOMASK` vs. `T11-CNN-M`):** Removing the valid-context mask reduces AP slightly (`-0.002209`, `0.131136` vs. `0.133344`) and lowers F2 (`-0.009510`), while slightly reducing mean predicted probability (`0.2611` vs. `0.3403`) and Brier/LogLoss.
- **Capacity & Learning-Rate Sensitivity:**
  - MLP variants (`S`, `M`, `D`, `LR3E4`, `LR3E3`) stay within a very narrow AP band (`0.114380–0.116212`, range `0.001832`).
  - CNN variants span a wider AP band (`0.128021–0.136782`, range `0.008761`). Notably, `T11-CNN-M-LR3E3` achieves the highest global validation AP (`0.136782`) and macro cell AP (`0.153513`) at Epoch 9, **but** its ROC-AUC (`0.817979`) is notably lower than `T11-CNN-S` (`0.839281`) and `T11-CNN-M` (`0.835880`), indicating sharper top-tail ranking at the expense of mid/lower-tail ranking.
- **Seed Stability (Seeds `42, 43, 44`, Derived Summary):**

| Family (3 Seeds) | Metric | Mean | Sample SD ($s$, `ddof=1`) | Pop SD ($\sigma$, `ddof=0`) | Min | Max | Range |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **MLP-M** (`42,43,44`) | AP | `0.115341` | `0.000473` | `0.000386` | `0.114873` | `0.115819` | `0.000946` |
| **MLP-M** (`42,43,44`) | ROC-AUC | `0.815029` | `0.000484` | `0.000395` | `0.814583` | `0.815544` | `0.000960` |
| **MLP-M** (`42,43,44`) | F1 | `0.201744` | `0.000293` | `0.000239` | `0.201511` | `0.202073` | `0.000562` |
| **MLP-M** (`42,43,44`) | F2 | `0.313382` | `0.002304` | `0.001881` | `0.311164` | `0.315764` | `0.004600` |
| **MLP-M** (`42,43,44`) | Macro Cell AP | `0.131341` | `0.000713` | `0.000582` | `0.130887` | `0.132163` | `0.001276` |
| **CNN-M** (`42,43,44`) | AP | `0.130105` | `0.003062` | `0.002500` | `0.127257` | `0.133344` | `0.006087` |
| **CNN-M** (`42,43,44`) | ROC-AUC | `0.834513` | `0.002551` | `0.002083` | `0.831570` | `0.836090` | `0.004520` |
| **CNN-M** (`42,43,44`) | F1 | `0.218486` | `0.006052` | `0.004941` | `0.212639` | `0.224723` | `0.012085` |
| **CNN-M** (`42,43,44`) | F2 | `0.326351` | `0.014140` | `0.011546` | `0.310262` | `0.336806` | `0.026544` |
| **CNN-M** (`42,43,44`) | Macro Cell AP | `0.144563` | `0.002165` | `0.001768` | `0.142877` | `0.147005` | `0.004127` |

MLP-M exhibits ~`6.5×` lower cross-seed AP variance than CNN-M (`s = 0.000473` vs. `0.003062`), while every CNN-M seed (`0.127257–0.133344`) remains above every MLP-M seed (`0.114873–0.115819`).

---

## 5. Spatial Protocol C Diagnostics

**Evaluation Track 2 — Spatial Protocol C Validation Folds (`B1`–`B4`, strictly separate from Global Temporal):**
Each fold evaluates the **approved validation cells (`train_cell_positions`: `56, 26, 26, 64` cells)** over `2018–2021` (`1,454` dates/cell). Held-out spatial block cells remain sealed in `2022–2025` test splits.

### 5.1 Independently Recomputed Metrics — All 8 Spatial Protocol C Runs

| Run ID | Fold | Val Cells | $N$ | Pos | Best Ep | Recomputed AP | Stored AP | ROC-AUC | Stored Thr | Precision | Recall | F1 | F2 (@Thr) | Brier | LogLoss | Mean Prob | Macro Cell AP |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `T11-MLP-SPAT-B1` | `B1` | 56 | 81,424 | 2,881 | 6 | `0.135043` | `0.135043` | `0.834876` | `0.739526` | `0.145700` | `0.457480` | `0.221011` | `0.320369` | `0.145100` | `0.421350` | `0.272741` | `0.152374` |
| `T11-MLP-SPAT-B2` | `B2` | 26 | 37,804 | 1,413 | 1* | `0.131964` | `0.131964` | `0.831953` | `0.754109` | `0.149589` | `0.424628` | `0.221239`† | `0.310463`† | `0.147032` | `0.432413` | `0.281230` | `0.148514` |
| `T11-MLP-SPAT-B3` | `B3` | 26 | 37,804 | 1,546 | 3 | `0.100918` | `0.100918` | `0.782863` | `0.677924` | `0.113784` | `0.520052` | `0.186716` | `0.303396` | `0.182556` | `0.522232` | `0.345017` | `0.109875` |
| `T11-MLP-SPAT-B4` | `B4` | 64 | 93,056 | 3,645 | 2 | `0.110514` | `0.110514` | `0.804869` | `0.683109` | `0.120056` | `0.544582` | `0.196739` | `0.318988` | `0.180665` | `0.512505` | `0.341766` | `0.119151` |
| `T11-CNN-SPAT-B1` | `B1` | 56 | 81,424 | 2,881 | 2 | `0.162257` | `0.162257` | `0.864389` | `0.743603` | `0.161647` | `0.476918` | `0.241455` | `0.343088` | `0.161529` | `0.470343` | `0.318064` | `0.176388` |
| `T11-CNN-SPAT-B2` | `B2` | 26 | 37,804 | 1,413 | 4 | `0.156121` | `0.156121` | `0.845046` | `0.707158` | `0.163575` | `0.449398` | `0.239849` | `0.333019` | `0.157673` | `0.468352` | `0.326972` | `0.170435` |
| `T11-CNN-SPAT-B3` | `B3` | 26 | 37,804 | 1,546 | 3 | `0.110050` | `0.110050` | `0.798439` | `0.643162` | `0.120956` | `0.500647` | `0.194840` | `0.307558` | `0.149241` | `0.439562` | `0.296936` | `0.117284` |
| `T11-CNN-SPAT-B4` | `B4` | 64 | 93,056 | 3,645 | 1 | `0.110092` | `0.110092` | `0.817763` | `0.662479` | `0.126485` | `0.557750` | `0.206208` | `0.331615` | `0.155393` | `0.442112` | `0.288227` | `0.117529` |

*\* `T11-MLP-SPAT-B2` saved `best.pt` at Epoch 1 (`AP = 0.131964`) due to `min_delta = 1e-4`; Epoch 2 recorded `AP = 0.132057` without saving weights.*
*† 1-sample threshold-boundary difference at eval batch size `4096` (`TP 600` vs. stored `601`; stored `F1 = 0.221567`; see Section 11).*

### 5.2 Derived 4-Fold Spatial Summary & Paired `CNN - MLP` Differences (Descriptive Only; No Spatial p-values)

| Group / Contrast | Metric | `B1` | `B2` | `B3` | `B4` | 4-Fold Mean | Sample SD ($s$, `ddof=1`) | Range |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Spatial MLP** | AP | `0.135043` | `0.131964` | `0.100918` | `0.110514` | `0.119610` | `0.016562` | `0.034125` |
| **Spatial CNN** | AP | `0.162257` | `0.156121` | `0.110050` | `0.110092` | `0.134630` | `0.028468` | `0.052207` |
| **Paired `CNN - MLP`** | **$\Delta$ AP** | **`+0.027214`** | **`+0.024157`** | **`+0.009132`** | **`-0.000422`** | **`+0.015020`** | **`0.012978`** | — |
| **Spatial MLP** | ROC-AUC | `0.834876` | `0.831953` | `0.782863` | `0.804869` | `0.813640` | `0.024566` | `0.052013` |
| **Spatial CNN** | ROC-AUC | `0.864389` | `0.845046` | `0.798439` | `0.817763` | `0.831409` | `0.029137` | `0.065950` |
| **Paired `CNN - MLP`** | **$\Delta$ ROC-AUC** | **`+0.029512`** | **`+0.013093`** | **`+0.015576`** | **`+0.012893`** | **`+0.017768`** | **`0.007924`** | — |
| **Paired `CNN - MLP`** | **$\Delta$ F1** | `+0.020444` | `+0.018610` | `+0.008123` | `+0.009468` | `+0.014161` | `0.006265` | — |
| **Paired `CNN - MLP`** | **$\Delta$ F2** | `+0.022719` | `+0.022556` | `+0.004162` | `+0.012627` | `+0.015516` | `0.008920` | — |
| **Paired `CNN - MLP`** | **$\Delta$ Macro Cell AP** | `+0.024014` | `+0.021921` | `+0.007409` | `-0.001622` | `+0.012931` | `0.012192` | — |

- **Key Heterogeneity Finding:** Spatial validation performance is strongly fold-dependent (`B1`/`B2` AP `~0.132–0.162` vs. `B3`/`B4` AP `~0.101–0.111`). CNN outperforms MLP on `3 / 4` folds in AP (`B1`, `B2`, `B3`) and `4 / 4` folds in ROC-AUC, F1, and F2, but is slightly below MLP on `B4` in AP (`-0.000422`) and macro cell AP (`-0.001622`). With only `4` spatial folds, formal spatial hypothesis testing is forbidden per Task 11.

---

## 6. Per-Cell AP Analysis

- **Coverage & Undefined Cells:** **Zero undefined cells (`0 / total`)** in every one of the 23 experiments.
  - Global Temporal (`157` cells): `1,454` samples/cell, `42–68` positives/cell (prevalence `2.89%–4.68%`).
  - Spatial `B1` (`56` val cells): `1,454` samples/cell, `42–58` positives/cell (`2.89%–3.99%`).
  - Spatial `B2` (`26` val cells): `1,454` samples/cell, `43–68` positives/cell (`2.96%–4.68%`).
  - Spatial `B3` (`26` val cells): `1,454` samples/cell, `50–68` positives/cell (`3.44%–4.68%`).
  - Spatial `B4` (`64` val cells): `1,454` samples/cell, `45–68` positives/cell (`3.09%–4.68%`).

### 6.1 Per-Cell AP Dispersion (All 23 Runs)

| Track | Run ID | Defined / Total | Pooled AP | Macro Cell Mean | Cell SD (`ddof=1`) | Min | Q25 | Median | Q75 | Max | Macro − Pooled |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Global | `T11-MLP-M` | `157 / 157` | `0.114873` | `0.130887` | `0.025266` | `0.092585` | `0.112213` | `0.127615` | `0.143244` | `0.235940` | `+0.016014` |
| Global | `T11-CNN-M` | `157 / 157` | `0.133344` | `0.147005` | `0.026251` | `0.098357` | `0.127231` | `0.143074` | `0.160505` | `0.244801` | `+0.013661` |
| Global | `T11-CNN-M-CENTER` | `157 / 157` | `0.115502` | `0.130525` | `0.021725` | `0.093062` | `0.115461` | `0.127512` | `0.143551` | `0.217889` | `+0.015023` |
| Global | `T11-CNN-M-NOMASK` | `157 / 157` | `0.131136` | `0.145972` | `0.023216` | `0.105178` | `0.131985` | `0.142911` | `0.158111` | `0.263108` | `+0.014836` |
| Global | `T11-MLP-S` | `157 / 157` | `0.116212` | `0.133484` | `0.025900` | `0.092240` | `0.114205` | `0.129020` | `0.149922` | `0.245101` | `+0.017271` |
| Global | `T11-MLP-D` | `157 / 157` | `0.114598` | `0.130283` | `0.024768` | `0.092095` | `0.112802` | `0.125707` | `0.142088` | `0.231074` | `+0.015685` |
| Global | `T11-CNN-S` | `157 / 157` | `0.134794` | `0.151131` | `0.026987` | `0.104518` | `0.131592` | `0.147791` | `0.164723` | `0.242146` | `+0.016336` |
| Global | `T11-MLP-M-LR3E4` | `157 / 157` | `0.114380` | `0.130151` | `0.023981` | `0.090303` | `0.112754` | `0.125260` | `0.143432` | `0.231586` | `+0.015772` |
| Global | `T11-MLP-M-LR3E3` | `157 / 157` | `0.115541` | `0.131691` | `0.026129` | `0.092152` | `0.113350` | `0.127112` | `0.143685` | `0.233765` | `+0.016150` |
| Global | `T11-CNN-M-LR3E4` | `157 / 157` | `0.128021` | `0.142591` | `0.018179` | `0.109043` | `0.129704` | `0.142060` | `0.154168` | `0.201435` | `+0.014570` |
| Global | `T11-CNN-M-LR3E3` | `157 / 157` | `0.136782` | `0.153513` | `0.031067` | `0.103782` | `0.130925` | `0.148653` | `0.171494` | `0.255360` | `+0.016730` |
| Global | `T11-MLP-STAB-S43` | `157 / 157` | `0.115819` | `0.132163` | `0.024808` | `0.090517` | `0.114137` | `0.128630` | `0.146448` | `0.238120` | `+0.016344` |
| Global | `T11-MLP-STAB-S44` | `157 / 157` | `0.115330` | `0.130974` | `0.024773` | `0.089677` | `0.114514` | `0.126802` | `0.143259` | `0.240907` | `+0.015644` |
| Global | `T11-CNN-STAB-S43` | `157 / 157` | `0.129714` | `0.143807` | `0.028747` | `0.091346` | `0.121586` | `0.140307` | `0.156546` | `0.235064` | `+0.014093` |
| Global | `T11-CNN-STAB-S44` | `157 / 157` | `0.127257` | `0.142877` | `0.027413` | `0.096650` | `0.124812` | `0.137773` | `0.152772` | `0.260641` | `+0.015621` |
| Spatial `B1` | `T11-MLP-SPAT-B1` | `56 / 56` | `0.135043` | `0.152374` | `0.026867` | `0.108450` | `0.131248` | `0.151096` | `0.168684` | `0.220992` | `+0.017332` |
| Spatial `B2` | `T11-MLP-SPAT-B2` | `26 / 26` | `0.131964` | `0.148514` | `0.031206` | `0.105160` | `0.115427` | `0.148312` | `0.170207` | `0.199224` | `+0.016550` |
| Spatial `B3` | `T11-MLP-SPAT-B3` | `26 / 26` | `0.100918` | `0.109875` | `0.017093` | `0.091374` | `0.100592` | `0.107279` | `0.110104` | `0.168061` | `+0.008957` |
| Spatial `B4` | `T11-MLP-SPAT-B4` | `64 / 64` | `0.110514` | `0.119151` | `0.014912` | `0.091501` | `0.106963` | `0.117745` | `0.132171` | `0.160752` | `+0.008637` |
| Spatial `B1` | `T11-CNN-SPAT-B1` | `56 / 56` | `0.162257` | `0.176388` | `0.029785` | `0.129495` | `0.154280` | `0.173623` | `0.193901` | `0.253398` | `+0.014132` |
| Spatial `B2` | `T11-CNN-SPAT-B2` | `26 / 26` | `0.156121` | `0.170435` | `0.040779` | `0.099328` | `0.141354` | `0.170829` | `0.205978` | `0.233929` | `+0.014314` |
| Spatial `B3` | `T11-CNN-SPAT-B3` | `26 / 26` | `0.110050` | `0.117284` | `0.013734` | `0.099202` | `0.106855` | `0.113621` | `0.128378` | `0.150786` | `+0.007234` |
| Spatial `B4` | `T11-CNN-SPAT-B4` | `64 / 64` | `0.110092` | `0.117529` | `0.014361` | `0.094043` | `0.105642` | `0.114056` | `0.127056` | `0.149012` | `+0.007437` |

- **Interpretation:** Macro cell AP exceeds pooled AP by `+0.007` to `+0.017` across all 23 runs, showing that within-cell temporal ranking is consistently easier than cross-cell pooled ranking (where inter-cell score scale differences introduce ranking noise across Manabí). Substantial spatial dispersion (`cell SD ≈ 0.014–0.041`, max–min spread up to `0.158`) confirms heterogeneous predictability across grid cells.

---

## 7. F2 Sensitivity Analysis

All `F2` values were computed strictly at each run's **already stored validation-F1 threshold** (`threshold` in `result.json`), with **no threshold re-optimization**, using:
$$F_2 = \frac{5 \cdot \text{Precision} \cdot \text{Recall}}{4 \cdot \text{Precision} + \text{Recall}}$$

- **Global Temporal Track (15 runs):**
  - `F2` spans `0.303633` (`T11-MLP-D`) to `0.336871` (`T11-CNN-S`), compared to `F1` spanning `0.201220` to `0.224723`.
  - Positive prediction rate (`(TP + FP) / N`) at the stored F1 thresholds ranges from `11.88%` (`T11-CNN-M-NOMASK`) to `15.10%` (`T11-MLP-S`), roughly `3.2×–4.1×` the actual `3.73%` prevalence.
  - Under F2 sensitivity, models with higher recall at their stored F1 threshold (`T11-CNN-S`: recall `0.5283`, `F2 = 0.336871`; `T11-CNN-STAB-S43`: recall `0.5046`, `F2 = 0.336806`; `T11-CNN-M`: recall `0.5093`, `F2 = 0.331985`) rank above higher-precision / lower-recall variants (`T11-CNN-M-NOMASK`: recall `0.4636`, `F2 = 0.322475`; `T11-CNN-M-LR3E3`: recall `0.4758`, `F2 = 0.322478`).
- **Spatial Protocol C Track (8 runs):**
  - Spatial MLP 4-fold mean `F2 = 0.313304` (`s = 0.007926`, range `0.303396–0.320369`).
  - Spatial CNN 4-fold mean `F2 = 0.328820` (`s = 0.015068`, range `0.307558–0.343088`).
  - Paired `CNN - MLP` $\Delta F_2$ is positive on all 4 folds (`+0.022719`, `+0.022556`, `+0.004162`, `+0.012627`; mean `+0.015516`).
- **Methodological Caution:** Because these `F2` values are evaluated at F1-optimal thresholds rather than F2-optimal thresholds, they serve strictly as a **fixed-threshold recall-weighted sensitivity diagnostic** and represent a lower bound on achievable validation F2.

---

## 8. Calibration Diagnostics

No post-hoc recalibration (Platt scaling, temperature scaling, isotonic regression) was performed.

| Track | Metric | Min Across Runs | Max Across Runs | Reference / Actual Prevalence |
| :--- | :--- | :---: | :---: | :---: |
| **Global Temporal (15 runs)** | Mean Predicted Prob | `0.261066` (`T11-CNN-M-NOMASK`) | `0.340300` (`T11-CNN-M`) | Actual prevalence = `0.037270` (`7.00×–9.13×` inflation) |
| **Global Temporal (15 runs)** | Brier Score | `0.139813` (`T11-CNN-STAB-S43`) | `0.175823` (`T11-CNN-M`) | Constant-prevalence Brier $\approx 0.03588$ |
| **Global Temporal (15 runs)** | Unweighted LogLoss | `0.396037` (`T11-CNN-STAB-S43`) | `0.513537` (`T11-CNN-M`) | Constant-prevalence LogLoss $\approx 0.1594$ |
| **Spatial Protocol C (8 runs)** | Mean Predicted Prob | `0.272741` (`T11-MLP-SPAT-B1`) | `0.345017` (`T11-MLP-SPAT-B3`) | Actual fold prevalence = `0.035383–0.040895` (`7.35×–8.99×` inflation) |
| **Spatial Protocol C (8 runs)** | Brier Score | `0.145100` (`T11-MLP-SPAT-B1`) | `0.182556` (`T11-MLP-SPAT-B3`) | Constant-prevalence Brier $\approx 0.0341–0.0392$ |
| **Spatial Protocol C (8 runs)** | Unweighted LogLoss | `0.421350` (`T11-MLP-SPAT-B1`) | `0.522232` (`T11-MLP-SPAT-B3`) | Constant-prevalence LogLoss $\approx 0.153–0.171$ |

- **Root Cause & Implication:** Training with `BCEWithLogitsLoss(pos_weight ≈ 19.0)` systematically shifts logits upward by roughly $\ln(\text{pos\_weight}) \approx +2.94$, inflating `sigmoid(logit)` by `7×–9×` relative to the `~3.7%` base rate. Consequently:
  1. Raw Brier (`0.140–0.183`) and unweighted log loss (`0.396–0.522`) are **worse** than a naive constant-prevalence predictor (`~0.036` Brier, `~0.159` log loss) despite strong ranking skill (`ROC-AUC 0.783–0.864`, `AP 3×–4.5×` base rate).
  2. Differences in Brier/LogLoss between models (e.g., `T11-CNN-STAB-S43` vs. `T11-CNN-M`) primarily reflect differences in mean predicted probability shift (`0.263` vs. `0.340`) rather than genuine discrimination superiority.
  3. Any operational probability interpretation would require a separately approved post-hoc calibration step fitted on validation data (not part of Task 13J.1C).

---

## 9. Uncertainty Analysis and Bootstrap Methodology

### 9.1 Review of Approved Task 11 Specification
Inspection of [task_11_experimental_design.md](file:///D:/manabi-flood-prediction/reports/task_11_experimental_design.md#L137) found the following exact specification:
> *"Para el track temporal se puede usar bootstrap de bloques temporales de 28 días, 1,000 réplicas, como intervalo descriptivo. Se repetirá con bloques de 7 y 56 días como sensibilidad. No se usa para cambiar la métrica primaria."*
> (And for Spatial Protocol C: formal p-values / strong spatial inference are explicitly prohibited because $K = 4$ folds is too small.)

### 9.2 Missing Specifications Identified (Phase 4 Gate Triggered)
The approved Task 11 design does **not** specify:
1. **Resampling unit:** whole calendar days across all `157` cells jointly (preserving cross-cell spatial correlation on each day) vs. independent per-cell time blocks.
2. **Block construction scheme:** moving/overlapping blocks vs. circular blocks vs. non-overlapping fixed blocks.
3. **Random seed / RNG generator** for exact reproducibility.
4. **Confidence interval estimator:** percentile (`2.5% / 97.5%`), basic/reverse percentile, or BCa.
5. **Handling of degenerate draws** (replicates with zero positives or zero negatives).
6. **Threshold handling for F1 / F2:** holding each run's stored validation-F1 threshold fixed vs. re-optimizing per replicate.
7. **Paired vs. marginal CIs:** whether to compute paired difference CIs (e.g., `CNN-M − MLP-M` on identical date-block draws) in addition to per-model CIs.

**Action Taken per Task 13J.1C Rules:** No unapproved bootstrap CIs were computed or reported. Deterministic point estimates are complete in Sections 4–8.

### 9.3 Proposed Bootstrap Protocol (Awaiting Explicit User Approval)
If approved for a follow-up execution, the recommended protocol for the **Global Temporal track only** (`15` runs; `1,454` ordered validation dates `2018-01-08 .. 2021-12-31`) is:

1. **Resampling unit:** **Whole calendar days** (`T = 1,454` date slices, each containing all `157` eligible land cells jointly). This preserves contemporaneous spatial correlation across Manabí on every sampled day.
2. **Block scheme:** **Moving (overlapping) temporal block bootstrap** with primary block length `L = 28` days (`ceil(1454 / 28) = 52` blocks drawn with replacement, truncated to `1,454` days), plus sensitivity runs at `L = 7` and `L = 56` days.
3. **Replicates:** `B = 1,000` replicates (matching Task 11), using **common random numbers** across all 15 global temporal models so paired differences (`ΔAP`, `ΔROC-AUC`) share identical date draws.
4. **RNG & Seed:** `numpy.random.default_rng(20261301)` (fixed, documented PCG64 seed).
5. **CI Estimator:** **95% Percentile CI** (`2.5th` and `97.5th` percentiles) reported alongside bootstrap mean and SE; explicitly labeled as **descriptive only** (never used to alter the primary metric or ranking).
6. **Threshold & Metric Rules:** Compute `AP`, `ROC-AUC`, `Brier`, `LogLoss`, `F1`, and `F2` per replicate; for `F1` and `F2`, hold each run's **frozen stored validation-F1 threshold fixed** (no per-replicate threshold re-optimization).
7. **Degenerate-Draw Guard:** If any replicate has `0` positives or `0` negatives (expected probability $\approx 0$ given `8,508` positives across `1,454` days), log the count and exclude degenerate replicates from `AP`/`ROC-AUC` quantiles rather than crashing or imputing.
8. **Spatial Protocol C (`B1`–`B4`):** **No bootstrap CIs across the 4 folds** and **no spatial p-values** (strictly honoring Task 11). Report fold-wise metrics, 4-fold mean, sample SD, range, and paired fold differences only.

---

## 10. Frozen Validation Registry (In-Memory Only — Not Written to Disk)

The complete 23-run frozen validation registry (distinguishing checkpoint provenance, stored metrics, and independently recomputed validation diagnostics) is summarized below:

| Run ID | Track | Ep | Seed | `best.pt` SHA-256 (8) | $N$ | Pos | Recomp AP | Recomp AUC | Stored Thr | TP | FP | TN | FN | F1 | F2 | Brier | LogLoss | Mean Prob | Macro Cell AP |
| :--- | :--- | :-: | :-: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `T11-MLP-M` | Global | 1 | 42 | `70bb162b` | 228,278 | 8,508 | `0.114873` | `0.814583` | `0.706057` | 4,150 | 28,503 | 191,267 | 4,358 | `0.201647` | `0.311164` | `0.168023` | `0.484458` | `0.322259` | `0.130887` |
| `T11-CNN-M` | Global | 3 | 42 | `112ed8c1` | 228,278 | 8,508 | `0.133344` | `0.835880` | `0.730101` | 4,333 | 26,894 | 192,876 | 4,175 | `0.218095` | `0.331985` | `0.175823` | `0.513537` | `0.340300` | `0.147005` |
| `T11-CNN-M-CENTER` | Global | 3 | 42 | `aff770af` | 228,278 | 8,508 | `0.115502` | `0.813420` | `0.704096` | 3,904 | 25,925 | 193,845 | 4,604 | `0.203667` | `0.305664` | `0.155116` | `0.455688` | `0.307575` | `0.130525` |
| `T11-CNN-M-NOMASK` | Global | 3 | 42 | `0ac01756` | 228,278 | 8,508 | `0.131136` | `0.835888` | `0.738921` | 3,944 | 23,176 | 196,594 | 4,564 | `0.221399` | `0.322475` | `0.143957` | `0.409242` | `0.261066` | `0.145972` |
| `T11-MLP-S` | Global | 2 | 42 | `2fcb3018` | 228,278 | 8,508 | `0.116212` | `0.815181` | `0.708739` | 4,356 | 30,113 | 189,657 | 4,152 | `0.202713` | `0.317952` | `0.168445` | `0.478225` | `0.315544` | `0.133484` |
| `T11-MLP-D` | Global | 1 | 42 | `137714c6` | 228,278 | 8,508 | `0.114598` | `0.814310` | `0.715907` | 3,910 | 26,445 | 193,325 | 4,598 | `0.201220` | `0.303633` | `0.167371` | `0.486665` | `0.326139` | `0.130283` |
| `T11-CNN-S` | Global | 3 | 42 | `f78afae9` | 228,278 | 8,508 | `0.134794` | `0.839281` | `0.715672` | 4,495 | 28,190 | 191,580 | 4,013 | `0.218241` | `0.336871` | `0.171909` | `0.500795` | `0.336419` | `0.151131` |
| `T11-MLP-M-LR3E4` | Global | 3 | 42 | `f611d732` | 228,278 | 8,508 | `0.114380` | `0.815058` | `0.715427` | 4,147 | 28,186 | 191,584 | 4,361 | `0.203080` | `0.312439` | `0.162456` | `0.463683` | `0.302798` | `0.130151` |
| `T11-MLP-M-LR3E3` | Global | 1 | 42 | `314fdfaa` | 228,278 | 8,508 | `0.115541` | `0.815254` | `0.710680` | 4,156 | 28,511 | 191,259 | 4,352 | `0.201870` | `0.311549` | `0.168787` | `0.486904` | `0.323300` | `0.131691` |
| `T11-CNN-M-LR3E4` | Global | 2 | 42 | `250794f5` | 228,278 | 8,508 | `0.128021` | `0.832459` | `0.707928` | 4,208 | 26,276 | 193,494 | 4,300 | `0.215839` | `0.326121` | `0.155088` | `0.440973` | `0.290718` | `0.142591` |
| `T11-CNN-M-LR3E3` | Global | 9 | 42 | `6c4bb351` | 228,278 | 8,508 | `0.136782` | `0.817979` | `0.714256` | 4,048 | 24,684 | 195,086 | 4,460 | `0.217401` | `0.322478` | `0.146119` | `0.424129` | `0.273628` | `0.153513` |
| `T11-MLP-STAB-S43` | Global | 2* | 43 | `d1b7c53f` | 228,278 | 8,508 | `0.115819` | `0.815544` | `0.727521` | 4,299 | 29,742 | 190,028 | 4,209 | `0.202073` | `0.315764` | `0.166943` | `0.473940` | `0.301843` | `0.132163` |
| `T11-MLP-STAB-S44` | Global | 2 | 44 | `82f95da4` | 228,278 | 8,508 | `0.115330` | `0.814958` | `0.725338` | 4,227 | 29,218 | 190,552 | 4,281 | `0.201511` | `0.313218` | `0.172515` | `0.494253` | `0.319403` | `0.130974` |
| `T11-CNN-STAB-S43` | Global | 3 | 43 | `b7bc544b` | 228,278 | 8,508 | `0.129714` | `0.836090` | `0.689000` | 4,293 | 25,406 | 194,364 | 4,215 | `0.224723` | `0.336806` | `0.139813` | `0.396037` | `0.263492` | `0.143807` |
| `T11-CNN-STAB-S44` | Global | 6 | 44 | `4e9ec0b7` | 228,278 | 8,508 | `0.127257` | `0.831570` | `0.753564` | 3,804 | 23,467 | 196,303 | 4,704 | `0.212639` | `0.310262` | `0.148856` | `0.425248` | `0.261730` | `0.142877` |
| `T11-MLP-SPAT-B1` | Spat B1 | 6 | 42 | `37298149` | 81,424 | 2,881 | `0.135043` | `0.834876` | `0.739526` | 1,318 | 7,728 | 70,815 | 1,563 | `0.221011` | `0.320369` | `0.145100` | `0.421350` | `0.272741` | `0.152374` |
| `T11-MLP-SPAT-B2` | Spat B2 | 1* | 42 | `4a1d246c` | 37,804 | 1,413 | `0.131964` | `0.831953` | `0.754109` | 600† | 3,411 | 32,980 | 813† | `0.221239`† | `0.310463`† | `0.147032` | `0.432413` | `0.281230` | `0.148514` |
| `T11-MLP-SPAT-B3` | Spat B3 | 3 | 42 | `19a3f17a` | 37,804 | 1,546 | `0.100918` | `0.782863` | `0.677924` | 804 | 6,262 | 29,996 | 742 | `0.186716` | `0.303396` | `0.182556` | `0.522232` | `0.345017` | `0.109875` |
| `T11-MLP-SPAT-B4` | Spat B4 | 2 | 42 | `d17a3598` | 93,056 | 3,645 | `0.110514` | `0.804869` | `0.683109` | 1,985 | 14,549 | 74,862 | 1,660 | `0.196739` | `0.318988` | `0.180665` | `0.512505` | `0.341766` | `0.119151` |
| `T11-CNN-SPAT-B1` | Spat B1 | 2 | 42 | `1f06911f` | 81,424 | 2,881 | `0.162257` | `0.864389` | `0.743603` | 1,374 | 7,126 | 71,417 | 1,507 | `0.241455` | `0.343088` | `0.161529` | `0.470343` | `0.318064` | `0.176388` |
| `T11-CNN-SPAT-B2` | Spat B2 | 4 | 42 | `7f61d80e` | 37,804 | 1,413 | `0.156121` | `0.845046` | `0.707158` | 635 | 3,247 | 33,144 | 778 | `0.239849` | `0.333019` | `0.157673` | `0.468352` | `0.326972` | `0.170435` |
| `T11-CNN-SPAT-B3` | Spat B3 | 3 | 42 | `fbc51151` | 37,804 | 1,546 | `0.110050` | `0.798439` | `0.643162` | 774 | 5,625 | 30,633 | 772 | `0.194840` | `0.307558` | `0.149241` | `0.439562` | `0.296936` | `0.117284` |
| `T11-CNN-SPAT-B4` | Spat B4 | 1 | 42 | `89c5467a` | 93,056 | 3,645 | `0.110092` | `0.817763` | `0.662479` | 2,033 | 14,040 | 75,371 | 1,612 | `0.206208` | `0.331615` | `0.155393` | `0.442112` | `0.288227` | `0.117529` |

---

## 11. Discrepancies Against Task 13I and Task 13J.1B

1. **Floating-Point Agreement (`23 / 23` runs):** Across all 23 checkpoints, independent recomputation matches [matrix_results.json](file:///D:/manabi-flood-prediction/reports/task_13i_training_matrix/matrix_results.json) and each run's `result.json` within `float32` / `cuBLAS` precision:
   - $\max |\Delta\text{AP}| = 3.14 \times 10^{-8}$ (`T11-CNN-M-NOMASK`).
   - $\max |\Delta\text{ROC-AUC}| = 1.18 \times 10^{-6}$ (`T11-MLP-SPAT-B2`; all other 22 runs $\le 1.94 \times 10^{-8}$).
   - $\max |\Delta\text{Brier}| = 1.93 \times 10^{-8}$ (`T11-CNN-M-LR3E3`).
   - $\max |\Delta\text{LogLoss}| = 1.19 \times 10^{-7}$ (`T11-MLP-SPAT-B3`).
2. **1-Sample Boundary Flip in `T11-MLP-SPAT-B2` (Batch Size `4096` vs. `512`):**
   - For **22 / 23** runs, `TP, FP, TN, FN` and `F1` at the stored threshold match **identically** (`dcm = [0, 0, 0, 0]`, `df1 = 0.0`).
   - For `T11-MLP-SPAT-B2`, evaluating at batch size `4096` (vs. training/validation batch size `512`) shifted one positive sample sitting directly on the stored F1 threshold (`0.7541088461875916`, which is itself an observed sample probability from `find_best_f1_threshold`) by ~1 ULP in `float32` cuBLAS matmul accumulation, producing `TP = 600, FN = 813` (`F1 = 0.221239`) vs. stored `TP = 601, FN = 812` (`F1 = 0.221567`, $\Delta\text{F1} = -0.000328$). This is a benign `float32` boundary-rounding artifact with zero impact on `AP` (`|\Delta\text{AP}| = 1.65 \times 10^{-9}`).
3. **Consistency with Task 13J.1A / 13J.1B `min_delta = 1e-4` Findings:** Confirmed that `T11-MLP-SPAT-B2` (`best.pt` = Epoch 1, `AP = 0.131964`) and `T11-MLP-STAB-S43` (`best.pt` = Epoch 2, `AP = 0.115819`) faithfully reproduce the exact metrics stored in `result.json` for their saved checkpoints.

---

## 12. Limitations and Unverifiable Claims

1. **Spatial Protocol C Validation Does Not Measure Held-Out Block Generalization:** Because approved Protocol C (`fold_B*_validation`) evaluates `train_cell_positions` (`56/26/26/64` permitted cells) in `2018–2021` and reserves `holdout_cell_positions` strictly for the sealed `2022–2025` test split, Task 13J.1C **cannot** verify true out-of-block geographic generalization.
2. **No Bootstrap Confidence Intervals Yet:** Because Task 11 leaves key bootstrap mechanics underspecified, uncertainty intervals for the Global Temporal track are deferred pending explicit approval of the Section 9.3 protocol.
3. **Uncalibrated Probabilities:** Raw `Brier` and `LogLoss` reflect severe `pos_weight ≈ 19.0` inflation and cannot be interpreted as operational probability accuracy without a separate, approved calibration stage.
4. **Fixed-Threshold F2 Only:** `F2` values were computed at F1-optimal thresholds; true F2-optimal thresholds and their precision-recall trade-offs were intentionally not estimated.
5. **Single-Seed Coverage for Most P2 Variants & Spatial Folds:** Only `MLP-M` and `CNN-M` have 3 seeds (`42, 43, 44`); capacity, LR, ablation, and spatial runs are single-seed (`42`).
6. **No P0 Baselines Included:** Persistence, climatology, and logistic-regression P0 baselines were outside Task 13J.1C scope and remain to be evaluated separately when authorized.

---

## 13. Risk Classification

| Finding | Severity | Rationale |
| :--- | :---: | :--- |
| Validation isolation, test-set sealing, and independent `best.pt` metric reproduction (`23/23` runs) | **`NONE`** | Zero test access; bit-exact patch extraction (`vec_max_diff = 0.0`); AP matches to $\le 3.14 \times 10^{-8}$. |
| 1-sample `float32` boundary rounding in `T11-MLP-SPAT-B2` (`TP 600` vs. `601` at batch size `4096`) | **`LOW`** | Benign 1-ULP cuBLAS rounding on a sample equal to the stored threshold; `|\Delta\text{AP}| = 1.65 \times 10^{-9}`. |
| Two `min_delta = 1e-4` runs (`T11-MLP-SPAT-B2`, `T11-MLP-STAB-S43`) retaining slightly sub-max epochs | **`LOW`** | Already documented in Task 13J.1A/1B; AP delta $< 10^{-4}$; saved checkpoints match `result.json` exactly. |
| Underspecified temporal block bootstrap protocol in Task 11 (CIs deferred) | **`MEDIUM`** | Prevents immediate uncertainty quantification until the 8-point proposal in Section 9.3 is approved. |
| Severe raw probability miscalibration (`7×–9×` base-rate inflation from `pos_weight ≈ 19.0`) | **`MEDIUM`** | Safe for ranking (`AP`/`ROC-AUC`), but raw probabilities and unweighted Brier/LogLoss are unsuitable for direct probabilistic interpretation without post-hoc calibration. |
| Protocol C validation splits evaluate permitted (`train_cell_positions`) cells, not held-out spatial blocks | **`MEDIUM`** | Methodologically sound for sealing test blocks, but means out-of-block spatial generalization remains unmeasured until the final, authorized test evaluation. |
| High cross-fold spatial heterogeneity (`B1/B2` vs. `B3/B4`) and CNN cross-seed variance (`6.5×` MLP) | **`MEDIUM`** | Must be accounted for in future model-selection / configuration-freezing decisions rather than relying on a single seed or fold. |

No **`CRITICAL`** or **`HIGH`** risks were detected.

---

## 14. Final Verdict

**Verdict: `PASS WITH WARNINGS`**

All 23 mandatory P1/P2 `best.pt` checkpoints from Task 13I have been independently verified on strictly isolated validation data, with zero test-set access and zero disk modifications. Stored `AP`, `ROC-AUC`, `Brier`, `LogLoss`, and thresholded confusion metrics are reproducible, and the newly computed per-cell AP, fixed-threshold F2 sensitivity, and calibration diagnostics are complete for both tracks separately.

The **`WITH WARNINGS`** qualification reflects:
1. The **underspecified Task 11 temporal bootstrap protocol** (CIs intentionally withheld pending your explicit approval of Section 9.3).
2. **Severe raw probability inflation (`7×–9×`)** from `pos_weight ≈ 19.0`.
3. The **Protocol C validation scope** (permitted non-holdout cells in `2018–2021`, not held-out spatial blocks).
4. The minor `float32` 1-sample threshold-boundary sensitivity on `T11-MLP-SPAT-B2` and the two previously documented `min_delta = 1e-4` runs.

---

### Stopping Point — Awaiting Your Decision
Per collaboration rules, I am stopping here without writing files, computing unapproved bootstrap CIs, selecting a model, or advancing to another task. Please let me know if you approve the **Section 9.3 temporal block bootstrap specification** (or wish to adjust any parameter) before running uncertainty intervals.
