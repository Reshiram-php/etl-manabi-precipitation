# Task 13J.2B — Baseline Implementation and Deterministic Validation Evaluation Report

**Project:** Manabí Extreme Rainfall Prediction (`D:\manabi-flood-prediction`)  
**Authorization:** Option 2 — Deterministic validation evaluation only for the three approved Phase-0 (`P0`) baselines (`T11-BLN-CLIM`, `T11-BLN-PERSIST`, `T11-BLN-PERSIST-Q95`), following Task 13J.2A decisions `D-BLN-1` through `D-BLN-6`.  
**Bootstrap Status:** **OMITTED BY EXPLICIT USER AUTHORIZATION (Option 2).** No bootstrap draws were executed, no bootstrap matrices were reconstructed, and no bootstrap results file was created.  
**Test-Set Isolation:** **100% SEALED.** Zero test files (`mlp_test.npz`), zero test manifest keys (`test_sample_index`, `test_context_mask`), and zero `2022–2025` labels, predictions, or metrics were accessed.

---

## 1. Executive Summary

- **Scope Executed:** Deterministic validation evaluation of `T11-BLN-CLIM`, `T11-BLN-PERSIST`, and `T11-BLN-PERSIST-Q95` on two strictly separated tracks:
  1. **Global Temporal Validation:** `N = 228,278` samples (`8,508` positives, `219,770` negatives, prevalence `0.037270`, `1,454` label dates `2018-01-08` through `2021-12-31`, `157` eligible land cells).
  2. **Spatial Protocol C Validation (`primary_4_blocks_buffer_6`, folds `B1`–`B4`):** `81,424`, `37,804`, `37,804`, and `93,056` samples across `56`, `26`, `26`, and `64` permitted `train_cell_positions` respectively (`2018–2021`).
- **Key Global Temporal Findings (Primary Metric: Stepwise AP with Grouped Ties):**
  - `T11-BLN-CLIM` (per-cell training prevalence): **`AP = 0.037233`**, `ROC-AUC = 0.499486`, `Brier = 0.036044`, `LogLoss = 0.161037`.
  - `T11-BLN-PERSIST` (raw previous-day precipitation, `mm/day`): **`AP = 0.104463`**, `ROC-AUC = 0.778432`, `F1 = 0.190410` (`thr = 5.450 mm/day`), `F2 = 0.291301`, `Brier = N/A`, `LogLoss = N/A`.
  - `T11-BLN-PERSIST-Q95` (`P(d-1, c) / q95_all(c)`): **`AP = 0.106278`**, `ROC-AUC = 0.779516`, `F1 = 0.192697` (`thr = 0.242535`), `F2 = 0.300046`, `Brier = N/A`, `LogLoss = N/A`.
  - Auxiliary fixed physical diagnostic `PERSIST-Q95 > 1.0` (exact binary previous-day extreme-event persistence): `TP = 1,172`, `FP = 7,336`, `TN = 212,434`, `FN = 7,336`, `Precision = Recall = F1 = F2 = 0.137753`, `Accuracy = 0.935727`.
  - **Comparison vs. Reference Neural Models (Task 13I):** `T11-MLP-M` (`AP = 0.114873`) exceeds `T11-BLN-PERSIST-Q95` by **`+0.008595` AP** (`+8.1%` relative) and `T11-BLN-CLIM` by `+0.077640` AP; `T11-CNN-M` (`AP = 0.133344`) exceeds `T11-BLN-PERSIST-Q95` by **`+0.027066` AP** (`+25.5%` relative) and `T11-BLN-CLIM` by `+0.096111` AP.
- **Key Spatial Protocol C Findings (4-Fold Unweighted Mean AP):**
  - `T11-BLN-CLIM`: `0.038204 ± 0.002369` (`B1: 0.035383`, `B2: 0.037377`, `B3: 0.040907`, `B4: 0.039148`).
  - `T11-BLN-PERSIST`: `0.107438 ± 0.007479` (`B1: 0.110569`, `B2: 0.116299`, `B3: 0.099492`, `B4: 0.103393`).
  - `T11-BLN-PERSIST-Q95`: `0.108642 ± 0.007855` (`B1: 0.111344`, `B2: 0.118374`, `B3: 0.100724`, `B4: 0.104125`).
  - Both `T11-MLP-SPAT` (4-fold mean `0.119610`) and `T11-CNN-SPAT` (4-fold mean `0.134630`) exceed all three baselines on **`4 / 4` folds**, though the margin over `T11-BLN-PERSIST-Q95` narrows sharply on folds `B3` (`MLP +0.000194`, `CNN +0.009326`) and `B4` (`MLP +0.006389`, `CNN +0.005968`).

---

## 2. Preflight Verification and Implementation Details

All calculations were executed in `4.267 s` via `python -B` (`Python 3.11.15`, `NumPy 2.4.6`, Windows) using [evaluate_baselines.py](evaluate_baselines.py), reusing `group_ends`, `average_precision`, `roc_auc`, and `best_f1_threshold` unmodified from `reports/task_13i_training_matrix/task13i_matrix.py`. Full provenance and SHA-256 source hashes are recorded in [execution_audit.json](execution_audit.json).

### 2.1 Verified Preflight Invariants
- **Frozen Thresholds:** `data/processed/imerg_v07_manabi_thresholds.npz` verified against canonical SHA-256 `960f02baaeaf7e27a41c5d12ce4ddbb9f44357695dc18f9717d9303b1aa1014e` (`158` columns, `157` eligible, `T13C08`/`G13C08` excluded at 0-based index `65`, all `157` eligible `q95_all` strictly positive in `[11.624501, 29.646248]` mm/day).
- **Split & Lag Isolation:** Global train (`1,145,786` rows, `57,302` positives, `split == {'train'}`) and global validation (`228,278` rows, `8,508` positives, `219,770` negatives, `split == {'validation'}`, `1,454` dates `2018-01-08 .. 2021-12-31`, `157` eligible cells) verified exact. Verified `history_indices[:, 6] == sample_date_indices == label_date_indices - 1` (`max sample_date = 2021-12-30`).
- **Raw Precipitation & Cell Alignment:** `T11-BLN-PERSIST` and `T11-BLN-PERSIST-Q95` read unscaled `mm/day` strictly from `data/processed/task_10c/mlp_inputs_raw.npz['X'][:, 6]` (never scaled `mlp_validation.npz['X']`), with exact 158-column `target_cell_indices` alignment asserted against `imerg_v07_manabi_thresholds.npz['target_cell_id']`.
- **Spatial Fold Isolation (`B1`–`B4`):** Only `train_sample_index`, `validation_sample_index`, `train_cell_positions`, `buffer_cell_positions`, and `holdout_cell_positions` were read from each `fold_manifest.npz` (`test_sample_index` and `test_context_mask` never accessed). Verified `validation_sample_index` counts (`81,424 / 37,804 / 37,804 / 93,056`) and zero overlap with buffer or holdout cells.
- **Test-Isolation Evidence Boundary:** Test isolation was verified through static inspection of the evaluation script and its data-access paths, together with the execution audit and source artifact checksums. No OS-level runtime file-access trace was collected; therefore, this audit does not claim OS-level proof of file-access isolation.

---

## 3. Global Temporal Validation Results (`N = 228,278`)

### 3.1 Approved Baselines & Supporting Diagnostics

| Baseline / Reference | Type | AP (Primary) | ROC-AUC | Brier | LogLoss (Unw.) | Mean Prob | Val-F1 Thr | TP | FP | TN | FN | Prec | Rec | F1 | F2 (@Thr) | Acc | Pred Prev |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`T11-BLN-CLIM`** | Approved P0 | `0.037233` | `0.499486` | `0.036044` | `0.161037` | `0.050011` | `0.049877`† | 8,508 | 219,770 | 0 | 0 | `0.037270` | `1.000000` | `0.071862` | `0.162175` | `0.037270` | `1.000000` |
| **`T11-BLN-PERSIST`** | Approved P0 | `0.104463` | `0.778432` | `N/A` | `N/A` | `N/A` | `5.450000` mm/d | 3,832 | 27,910 | 191,860 | 4,676 | `0.120723` | `0.450400` | `0.190410` | `0.291301` | `0.857253` | `0.139050` |
| **`T11-BLN-PERSIST-Q95`** | Approved P0 | `0.106278` | `0.779516` | `N/A` | `N/A` | `N/A` | `0.242535` | 4,061 | 29,580 | 190,190 | 4,447 | `0.120716` | `0.477315` | `0.192697` | `0.300046` | `0.850941` | `0.147369` |
| *`PERSIST-Q95 > 1.0` (fixed)* | Aux. Physical Diag. | `N/A` | `N/A` | `N/A` | `N/A` | `N/A` | `> 1.0` (fixed) | 1,172 | 7,336 | 212,434 | 7,336 | `0.137753` | `0.137753` | `0.137753` | `0.137753` | `0.935727` | `0.037270` |
| *Global Constant CLIM* | Analytical Ref. | `0.037270` | `0.500000` | `0.036044` | `0.161037` | `0.050011` | `0.050011`† | 8,508 | 219,770 | 0 | 0 | `0.037270` | `1.000000` | `0.071862` | `0.162175` | `0.037270` | `1.000000` |
| *All-Negative Reference* | Trivial Ref. | `N/A` | `N/A` | `N/A` | `N/A` | `N/A` | `> max(s)` | 0 | 0 | 219,770 | 8,508 | `0.000000` | `0.000000` | `0.000000` | `0.000000` | `0.962730` | `0.000000` |

*† Degenerate all-positive operating point under canonical `best_f1_threshold` (see Section 3.2).*

### 3.2 Mandatory `T11-BLN-CLIM` Mathematical Correction & Degeneracy Explanation
- **Two-Group Pooled Score Structure:** Across the `157` eligible cells over `7,298` training days (`1998-01-08 .. 2017-12-31`), per-cell training prevalence takes **two distinct values**:
  - `364 / 7298 = 0.04987668` on `3` cells (`4,362` validation samples), and
  - `365 / 7298 = 0.05001370` on `154` cells (`223,916` validation samples).
- **Actual Pooled Metrics vs. Analytical Single-Constant Reference:** Because pooled evaluation distinguishes these two groups, `T11-BLN-CLIM` does **not** have pooled `ROC-AUC == 0.5` or pooled `AP == validation prevalence`: its actual grouped-tie pooled metrics are **`AP = 0.037233`** (slightly below `0.037270`) and **`ROC-AUC = 0.499486`** (slightly below `0.500000`). By contrast, the supporting analytical single-constant global training-prevalence reference (`p = 57,302 / 1,145,786 = 0.05001108` everywhere) yields **exact** `AP = 0.03727035` (`== actual_prevalence`) and **exact** `ROC-AUC = 0.500000`.
- **Threshold Degeneracy:** Because canonical `best_f1_threshold` evaluates `p >= threshold` strictly over observed unique scores without injecting an artificial `> max(s)` candidate, `T11-BLN-CLIM` selects `threshold = 0.049877`, predicting `100%` of samples positive (`Recall = 1.0`, `Precision = 0.037270`, `F1 = 0.071862`). The trivial all-negative reference (`TP = 0, FP = 0, Recall = 0, F1 = 0, Accuracy = 0.962730`) is reported separately alongside it without altering `best_f1_threshold`.

### 3.3 Per-Cell AP Diagnostics — Global Temporal (`157 / 157` Cells Defined, `0` Undefined)

| Baseline | Pooled AP | Macro Cell Mean | Sample SD (`ddof=1`) | Min | Q25 | Median | Q75 | Max | Macro − Pooled |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `T11-BLN-CLIM` | `0.037233` | `0.037270` | `0.003576` | `0.028886` | `0.035076` | `0.037139` | `0.039202` | `0.046768` | `+0.000037` |
| `T11-BLN-PERSIST` | `0.104463` | `0.116477` | `0.018165` | `0.082358` | `0.105107` | `0.113118` | `0.123524` | `0.183204` | `+0.012014` |
| `T11-BLN-PERSIST-Q95` | `0.106278` | `0.116477` | `0.018165` | `0.082358` | `0.105107` | `0.113118` | `0.123524` | `0.183204` | `+0.010199` |

Within every single cell $c$, $1/q_{95,\text{all}}(c) > 0$ is a positive constant, so `T11-BLN-PERSIST` and `T11-BLN-PERSIST-Q95` have **mathematically identical** per-cell AP distributions (`0.116477 ± 0.018165`). Dividing by `q95_all(c)` improves **pooled** cross-cell ranking (`+0.001815` AP, `+0.001084` ROC-AUC, `+0.002287` F1, `+0.008745` F2) by aligning dry coastal and wetter inland cells onto a shared local-extremity scale.

---

## 4. Spatial Protocol C Validation Results (`B1`–`B4`, Buffer 6 — Strictly Separate Track)

### 4.1 Per-Fold Baseline Metrics

| Baseline | Fold | Cells | $N$ | Pos | AP | ROC-AUC | Brier | LogLoss | Thr | Prec | Rec | F1 | F2 (@Thr) | Macro Cell AP ± SD |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `T11-BLN-CLIM` | `B1` | 56 | 81,424 | 2,881 | `0.035383` | `0.500000` | `0.034345` | `0.155480` | `0.050014` | `0.035383` | `1.000000` | `0.068347` | `0.154979` | `0.035383 ± 0.002979` |
| `T11-BLN-CLIM` | `B2` | 26 | 37,804 | 1,413 | `0.037377` | `0.500000` | `0.036140` | `0.161351` | `0.050014` | `0.037377` | `1.000000` | `0.072061` | `0.162578` | `0.037377 ± 0.004533` |
| `T11-BLN-CLIM` | `B3` | 26 | 37,804 | 1,546 | `0.040907` | `0.500156` | `0.039306` | `0.171708` | `0.049877` | `0.040895` | `1.000000` | `0.078577` | `0.175730` | `0.040895 ± 0.003707` |
| `T11-BLN-CLIM` | `B4` | 64 | 93,056 | 3,645 | `0.039148` | `0.499708` | `0.037753` | `0.166630` | `0.049877` | `0.039170` | `1.000000` | `0.075387` | `0.169321` | `0.039170 ± 0.003597` |
| `T11-BLN-PERSIST` | `B1` | 56 | 81,424 | 2,881 | `0.110569` | `0.795868` | `N/A` | `N/A` | `4.040` | `0.131223` | `0.464769` | `0.204662` | `0.308128` | `0.122151 ± 0.021990` |
| `T11-BLN-PERSIST` | `B2` | 26 | 37,804 | 1,413 | `0.116299` | `0.796038` | `N/A` | `N/A` | `3.515` | `0.131508` | `0.516631` | `0.209650` | `0.325806` | `0.128411 ± 0.023783` |
| `T11-BLN-PERSIST` | `B3` | 26 | 37,804 | 1,546 | `0.099492` | `0.759276` | `N/A` | `N/A` | `4.635` | `0.108026` | `0.505821` | `0.178031` | `0.291291` | `0.107492 ± 0.012435` |
| `T11-BLN-PERSIST` | `B4` | 64 | 93,056 | 3,645 | `0.103393` | `0.767900` | `N/A` | `N/A` | `5.310` | `0.113855` | `0.505898` | `0.185878` | `0.299584` | `0.113349 ± 0.013995` |
| `T11-BLN-PERSIST-Q95` | `B1` | 56 | 81,424 | 2,881 | `0.111344` | `0.795398` | `N/A` | `N/A` | `0.236071` | `0.130525` | `0.479695` | `0.205212` | `0.312500` | `0.122151 ± 0.021990` |
| `T11-BLN-PERSIST-Q95` | `B2` | 26 | 37,804 | 1,413 | `0.118374` | `0.796149` | `N/A` | `N/A` | `0.279270` | `0.135520` | `0.444444` | `0.207706` | `0.305269` | `0.128411 ± 0.023783` |
| `T11-BLN-PERSIST-Q95` | `B3` | 26 | 37,804 | 1,546 | `0.100724` | `0.760361` | `N/A` | `N/A` | `0.171821` | `0.106792` | `0.542044` | `0.178431` | `0.298624` | `0.107492 ± 0.012435` |
| `T11-BLN-PERSIST-Q95` | `B4` | 64 | 93,056 | 3,645 | `0.104125` | `0.768162` | `N/A` | `N/A` | `0.243902` | `0.116425` | `0.494925` | `0.188506` | `0.299917` | `0.113349 ± 0.013995` |

*Note on Spatial `T11-BLN-CLIM`:* Folds `B1` (`56` cells) and `B2` (`26` cells) contain only `365/7298` cells (`1` unique score, hence `ROC-AUC == 0.500000` and `AP == prevalence`), whereas `B3` (`25` vs. `1` cell) and `B4` (`63` vs. `1` cell) contain two score groups, producing slight non-`0.5` ROC-AUC (`0.500156` and `0.499708`) and slight AP offset from prevalence (`0.040907` vs. `0.040895`; `0.039148` vs. `0.039170`).  
*Auxiliary fixed `PERSIST-Q95 > 1.0` F1 by fold:* `B1 = 0.143353`, `B2 = 0.155697`, `B3 = 0.130660`, `B4 = 0.131962`.

### 4.2 Unweighted 4-Fold Spatial Summary & Paired Fold-Level AP Differences vs. `MLP-SPAT` and `CNN-SPAT`

| Baseline / Paired Contrast | `B1` | `B2` | `B3` | `B4` | 4-Fold Mean | Sample SD (`ddof=1`) | Min | Max | Range |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`T11-BLN-CLIM` AP** | `0.035383` | `0.037377` | `0.040907` | `0.039148` | `0.038204` | `0.002369` | `0.035383` | `0.040907` | `0.005525` |
| **`T11-BLN-PERSIST` AP** | `0.110569` | `0.116299` | `0.099492` | `0.103393` | `0.107438` | `0.007479` | `0.099492` | `0.116299` | `0.016806` |
| **`T11-BLN-PERSIST-Q95` AP** | `0.111344` | `0.118374` | `0.100724` | `0.104125` | `0.108642` | `0.007855` | `0.100724` | `0.118374` | `0.017650` |
| `MLP-SPAT − CLIM` ($\Delta\text{AP}$) | `+0.099660` | `+0.094587` | `+0.060011` | `+0.071366` | `+0.081406` | `0.018846` | `+0.060011` | `+0.099660` | `0.039649` |
| `CNN-SPAT − CLIM` ($\Delta\text{AP}$) | `+0.126874` | `+0.118744` | `+0.069143` | `+0.070944` | `+0.096426` | `0.030653` | `+0.069143` | `+0.126874` | `0.057731` |
| `MLP-SPAT − PERSIST` ($\Delta\text{AP}$) | `+0.024473` | `+0.015665` | `+0.001426` | `+0.007121` | `+0.012171` | `0.010075` | `+0.001426` | `+0.024473` | `0.023047` |
| `CNN-SPAT − PERSIST` ($\Delta\text{AP}$) | `+0.051687` | `+0.039822` | `+0.010558` | `+0.006699` | `+0.027192` | `0.022032` | `+0.006699` | `+0.051687` | `0.044988` |
| `MLP-SPAT − PERSIST-Q95` ($\Delta\text{AP}$) | `+0.023699` | `+0.013590` | `+0.000194` | `+0.006389` | `+0.010968` | `0.010099` | `+0.000194` | `+0.023699` | `0.023505` |
| `CNN-SPAT − PERSIST-Q95` ($\Delta\text{AP}$) | `+0.050913` | `+0.037747` | `+0.009326` | `+0.005968` | `+0.025988` | `0.021893` | `+0.005968` | `+0.050913` | `0.044945` |

---

## 5. Comparison with Task 13I Neural Models and Scientific Interpretation

### 5.1 Global Temporal Comparison (`N = 228,278`)

| Model / Baseline | AP | $\Delta\text{AP}$ vs `CLIM` | $\Delta\text{AP}$ vs `PERSIST-Q95` | ROC-AUC | F1 (@Val-F1 Thr) | F2 (@Val-F1 Thr) | Brier | LogLoss (Unw.) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `T11-BLN-CLIM` | `0.037233` | `0.000000` | `-0.069045` | `0.499486` | `0.071862`† | `0.162175`† | `0.036044` | `0.161037` |
| `T11-BLN-PERSIST` | `0.104463` | `+0.067230` | `-0.001815` | `0.778432` | `0.190410` | `0.291301` | `N/A` | `N/A` |
| `T11-BLN-PERSIST-Q95` | `0.106278` | `+0.069045` | `0.000000` | `0.779516` | `0.192697` | `0.300046` | `N/A` | `N/A` |
| `T11-MLP-M` (Task 13I) | `0.114873` | `+0.077640` | `+0.008595` | `0.814583` | `0.201647` | `0.311164` | `0.168023` | `0.484458` |
| `T11-CNN-M-CENTER` (Task 13I) | `0.115502` | `+0.078269` | `+0.009224` | `0.813420` | `0.203667` | `0.305664` | `0.155116` | `0.455688` |
| `T11-CNN-M` (Task 13I) | `0.133344` | `+0.096111` | `+0.027066` | `0.835880` | `0.218095` | `0.331985` | `0.175823` | `0.513537` |
| `T11-CNN-S` (Task 13I) | `0.134794` | `+0.097561` | `+0.028516` | `0.839281` | `0.218241` | `0.336871` | `0.171909` | `0.500795` |
| `T11-CNN-M-LR3E3` (Task 13I) | `0.136782` | `+0.099549` | `+0.030504` | `0.817979` | `0.217401` | `0.322478` | `0.146119` | `0.424129` |

*Provenance note:* Secondary metrics for the Task 13I neural models are reproduced from the Task 13I / Task 13J.1C audit records; they are not all stored in the Task13J.2B baseline results JSON.

### 5.2 Key Interpretive Takeaways (No Final Model Selection Declared)
1. **Substantial Day-to-Day Physical Persistence in Manabí:** Raw 1-day persistence (`T11-BLN-PERSIST`, `AP = 0.104463`, `ROC-AUC = 0.7784`) and `q95`-normalized persistence (`T11-BLN-PERSIST-Q95`, `AP = 0.106278`, `ROC-AUC = 0.7795`) nearly **triple** the climatological no-skill AP floor (`0.037233`). Notably, optimizing the continuous persistence cutoff (`thr = 0.2425 × q95`, i.e. moderate prior-day rain) yields much higher `F1` (`0.1927`) than strict binary extreme-event persistence (`PERSIST-Q95 > 1.0`, `F1 = 0.1378`), showing that wet synoptic precursors below the 95th percentile carry strong next-day signal.
2. **Decomposition of Learned Neural Gains (Global Temporal):**
   - Adding nonlinear 7-day single-cell history (`T11-MLP-M` and `T11-CNN-M-CENTER`) adds **`+0.0086` to `+0.0092` AP** (`+0.034` to `+0.035` ROC-AUC) over 1-day `PERSIST-Q95`.
   - Adding `7 × 7` spatial neighborhood context (`T11-CNN-M`) adds an additional **`+0.0185` AP** (`+0.021` ROC-AUC) on top of `MLP-M`, reaching **`+0.0271` AP** above `PERSIST-Q95`.
3. **Strong Spatial Fold Dispersion:** Across folds `B1`–`B4`, `PERSIST-Q95` itself exhibits substantial regional variation (`0.1007` in `B3` to `0.1184` in `B2`), and the learned advantage over `PERSIST-Q95` is much larger in `B1`/`B2` (`MLP +0.0237/+0.0136`, `CNN +0.0509/+0.0377`) than in `B3`/`B4` (`MLP +0.0002/+0.0064`, `CNN +0.0093/+0.0060`). Notably, in fold `B3`, `T11-MLP-SPAT-B3` (`0.100918`) is virtually tied with 1-day `T11-BLN-PERSIST-Q95` (`0.100724`).
4. **Calibration contrast:** `T11-BLN-CLIM` achieves `Brier = 0.036044` and `LogLoss = 0.161037` (mean predicted probability `0.0500` vs. actual validation prevalence `0.0373`), whereas raw `T11-MLP-M` (`Brier = 0.1680`, `LogLoss = 0.4845`) and `T11-CNN-M` (`Brier = 0.1758`, `LogLoss = 0.5135`) exhibit substantially poorer raw probability calibration than the climatological reference. The use of `pos_weight ≈ 19.0` may contribute to this behavior, but its causal contribution has not been isolated. Other factors, including the train-to-validation prevalence shift, may also contribute. Therefore, raw neural outputs must not be interpreted as calibrated real-world event probabilities. Conversely, `T11-BLN-PERSIST` and `T11-BLN-PERSIST-Q95` remain uncalibrated physical/ratio ranking scores whose `Brier` and `LogLoss` are mathematically undefined (`N/A`).
5. **Limitations:** (a) Bootstrap uncertainty intervals were omitted by Option 2 authorization, so differences vs. baselines are deterministic point estimates only; (b) Protocol C validation evaluates permitted `train_cell_positions` in `2018–2021`, not unseen held-out spatial blocks; (c) validation-F1 thresholds are evaluated in-sample on validation; and (d) the temporal and spatial test sets remain sealed.

---

## 6. Deliverables & Integrity

All outputs were written exclusively inside `reports/task_13j_baselines/` and verified via [checksums.sha256](checksums.sha256):
- [evaluate_baselines.py](evaluate_baselines.py) — Reproducible evaluation script (`python -B`).
- [baseline_results.json](baseline_results.json) — Complete structured Global Temporal and Spatial Protocol C results.
- [baseline_validation_metrics.csv](baseline_validation_metrics.csv) — Global Temporal summary table (3 approved baselines + auxiliary `PERSIST-Q95 > 1.0` + 2 supporting references).
- [baseline_per_cell_metrics.csv](baseline_per_cell_metrics.csv) — Per-cell AP rows across Global Temporal (`157 × 3 = 471` rows) and Spatial `B1`–`B4` (`(56+26+26+64) × 3 = 516` rows; total `987` rows).
- [baseline_spatial_fold_metrics.csv](baseline_spatial_fold_metrics.csv) — Spatial Protocol C fold-wise metrics and paired differences vs. `MLP-SPAT` and `CNN-SPAT`.
- [execution_audit.json](execution_audit.json) — Preflight assertions, source SHA-256 hashes, environment versions, and restriction compliance record.
- [TASK_13J_2B_BASELINE_EVALUATION_REPORT.md](TASK_13J_2B_BASELINE_EVALUATION_REPORT.md) — This report.
- [checksums.sha256](checksums.sha256) — SHA-256 manifest of all deliverables in this directory.
