# Task 13J.1D — Temporal Block Bootstrap and CNN Input-Dimension Audit Report

> **Mode:** Strictly read-only, validation-only, in-memory execution (`python -B`; zero files created, edited, moved, or deleted in `D:\manabi-flood-prediction`; zero test data accessed).
> **Scope:** (1) Resolve the CNN input-dimension discrepancy from Task 13J.1C before inference; (2) reproduce global temporal validation predictions for all **15 global temporal `best.pt` checkpoints** using exact original evaluation batch sizes (`512` MLP, `256` CNN); (3) execute the user-approved moving-block temporal bootstrap (`L = 28` primary; `L = 7` and `L = 56` sensitivity; `B = 1,000` replicates; `seed = 20261301`; whole-day resampling across `157` cells; common random numbers; fixed validation-F1 thresholds; 95% percentile descriptive CIs); and (4) retain Spatial Protocol C (`B1`–`B4`) strictly separate with zero spatial bootstrap CIs or p-values.
> **Non-goals:** No model training/retraining, no test access, no threshold re-optimization, no final model selection or winner declaration, no P0 baselines, and no Task 13J.1E execution.

---

## 1. Executive Summary

- **Phase 1 Gate (CNN Input-Dimension Audit): `PASS — PROCEED`.** All approved design documents ([TASK_10D_REPORT.md](file:///D:/manabi-flood-prediction/reports/task_10d/TASK_10D_REPORT.md), [TASK_10F_REPORT.md](file:///D:/manabi-flood-prediction/reports/task_10f/TASK_10F_REPORT.md), [task_11_experimental_design.md](file:///D:/manabi-flood-prediction/reports/task_11_experimental_design.md)), implementation scripts ([patch_extractor.py](file:///D:/manabi-flood-prediction/reports/task_10c/scripts/patch_extractor.py), [task13i_matrix.py](file:///D:/manabi-flood-prediction/reports/task_13i_training_matrix/task13i_matrix.py)), and all **12 saved CNN `best.pt` checkpoints** confirm the exact approved tensor format: **`(B, 14, 7, 7)`** for standard and center-only CNNs (`7` linearly scaled precipitation channels interleaved with `7` binary valid-context mask channels) and **`(B, 7, 7, 7)`** for `T11-CNN-M-NOMASK`. The Task 13J.1C Section 3 prose statement (`"log1p-transformed 7-day precipitation patches stacked with the valid-context mask channel (8 channels total, 13 × 13 spatial patch)"`) was strictly a **report-writing documentation error**; the actual code and checkpoints conform 100% to the approved design.
- **Phase 2 (Original-Batch-Size Validation Reproduction): `PASS (BIT-EXACT)`.** Evaluating all **15 global temporal `best.pt` checkpoints** on `N = 228,278` validation samples (`2018-01-08` to `2021-12-31`, `8,508` positives) with original batch sizes (`512` MLP, `256` CNN) reproduced stored `AP`, `ROC-AUC`, `Brier`, and all confusion matrices (`TP, FP, TN, FN`) with **exact `0.0` difference** (`dap = 0.0`, `dauc = 0.0`, `dbrier = 0.0`, `dcm = [0, 0, 0, 0]`) across all **15 / 15** models, and $|\Delta\text{LogLoss}| \le 6.35 \times 10^{-8}$.
- **Phase 3 (Moving-Block Temporal Bootstrap, `B = 1,000`, `seed = 20261301`):**
  - Weighted-sample implementation verified mathematically equivalent to explicit day-slice expansion on a tied synthetic test (`AP` diff `5.55e-17`, `ROC-AUC`, `Brier`, `LogLoss` diff `0.0`, exact confusion counts).
  - **Zero degenerate replicates (`0 / 45,000` model-block-replicate draws)** across all 15 models, 3 block lengths, and all metrics.
  - **Paired `T11-CNN-M − T11-MLP-M` Descriptive Intervals (Common Random Numbers):**
    - Primary **`L = 28`**: $\Delta\text{AP}$ mean `+0.018426` (`SE 0.006136`), 95% CI **`[+0.007335, +0.031957]`**; $\Delta\text{ROC-AUC}$ mean `+0.019891` (`SE 0.007638`), 95% CI **`[+0.005172, +0.034272]`**.
    - Sensitivity **`L = 7`**: $\Delta\text{AP}$ 95% CI **`[+0.008177, +0.031959]`**; $\Delta\text{ROC-AUC}$ 95% CI **`[+0.008609, +0.034462]`**.
    - Sensitivity **`L = 56`**: $\Delta\text{AP}$ 95% CI **`[+0.007223, +0.028870]`**; $\Delta\text{ROC-AUC}$ 95% CI **`[+0.004133, +0.035523]`**.
  - **Block-Length Dependence:** `ROC-AUC`, `Brier`, and `LogLoss` intervals widen substantially with block length (`L = 28` vs. `L = 7` width ratios: `1.43×` for `ROC-AUC`, `1.86×` for `Brier`, `1.84×` for `LogLoss`; `L = 56` widens another `1.22×–1.29×`), reflecting strong multi-week/seasonal autocorrelation in Manabí's rainfall regime. By contrast, `AP`, `F1`, and `F2` widen only modestly from `L = 7` to `L = 28` (`1.04×–1.08×`) and narrow slightly at `L = 56` (`0.83×–0.90×` of `L = 28`), reflecting ratio-metric cancellation of seasonal base-rate swings plus finite-sample non-circular moving-block edge down-weighting ($L/T \approx 3.9\%$).
- **Phase 4 (Spatial Protocol C):** Strictly separated; **no** spatial bootstrap CIs or p-values computed.
- **Final Verdict:** **`PASS WITH WARNINGS`**.

---

## 2. CNN Input-Dimension Discrepancy Audit (Phase 1)

### 2.1 Primary Sources Audited (Strictly Read-Only)
1. [task_11_experimental_design.md](file:///D:/manabi-flood-prediction/reports/task_11_experimental_design.md#L214-L233): Declares logical input `(B, 7, 2, 7, 7)` reshaped in C-order to `(B, 14, 7, 7)` with axis-1 index `time * 2 + channel`, `Conv2d 3×3, 14 → 32`, center `(3, 3)` as target cell, and `no_mask` changing only `Conv2d` to `7` input channels.
2. [TASK_10D_REPORT.md](file:///D:/manabi-flood-prediction/reports/task_10d/TASK_10D_REPORT.md#L61-L81): Confirms sample patch `(7, 2, 7, 7)`, CNN reshape `(B, 7, 2, 7, 7) → (B, 14, 7, 7)`, and linear spatial precipitation scaling (`transform = "none"`, `std = 10.598497`, no `log1p`).
3. [TASK_10F_REPORT.md](file:///D:/manabi-flood-prediction/reports/task_10f/TASK_10F_REPORT.md#L19-L21): Confirms `7 × 7` spatial context windows intersected with land mask minus holdout/buffer.
4. [patch_extractor.py](file:///D:/manabi-flood-prediction/reports/task_10c/scripts/patch_extractor.py#L8-L10): `PATCH_RADIUS = 3`, `PATCH_SIZE = 7`, `HISTORY_DAYS = 7`; `extract_center` returns `(7, 2, 7, 7)` (L68–L71); `reshape_for_cnn` reshapes to `(..., 14, 7, 7)` (L85–L89).
5. [task13i_matrix.py](file:///D:/manabi-flood-prediction/reports/task_13i_training_matrix/task13i_matrix.py#L198-L234) & [L780–L820](file:///D:/manabi-flood-prediction/reports/task_13i_training_matrix/task13i_matrix.py#L780-L820):
   - `build_model`: `in_channels = 7 if spec["input_mode"] == "no_mask" else 14`.
   - `CNNModel.forward`: extracts center feature `features[:, :, PATCH_SIZE // 2, PATCH_SIZE // 2]` (`(3, 3)`).
   - `CNNDataset.__getitem__`: applies `self._scaler.transform(precipitation)` (linear z-score from `spatial_scaler.json`), zeros invalid context, and produces:
     - `normal`: `np.stack([scaled, allowed_context.astype(np.float32)], axis=1).reshape(14, 7, 7)` → `(14, 7, 7)`.
     - `center`: starts from `(14, 7, 7)` and zeros all positions except `[:, 3, 3]` → `(14, 7, 7)`.
     - `no_mask`: returns `scaled` directly → `(7, 7, 7)`.

### 2.2 Verification of All 7 Required Dimensions & All 12 Saved CNN Checkpoints

| CNN Experiment Family | Runs Verified (`best.pt`) | `encoder.0.weight` Shape | Precip Ch | Mask Ch | Total In Ch | Spatial `(H, W)` | Channel Layout | Param Count | Matches Approved Design? |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- | :---: | :---: |
| Standard CNN-M (Global + Spatial) | `T11-CNN-M`, `LR3E4`, `LR3E3`, `STAB-S43`, `STAB-S44`, `SPAT-B1..B4` (9 runs) | `[32, 14, 3, 3]` | `7` | `7` | `14` | `(7, 7)` | Interleaved C-order `time*2 + ch` (`(B,7,2,7,7)→(B,14,7,7)`) | `72,289` | **YES** |
| Standard CNN-S | `T11-CNN-S` (1 run) | `[24, 14, 3, 3]` | `7` | `7` | `14` | `(7, 7)` | Interleaved C-order `time*2 + ch` | `43,113` | **YES** |
| Center-only Ablation | `T11-CNN-M-CENTER` (1 run) | `[32, 14, 3, 3]` | `7` | `7` | `14` | `(7, 7)` | Same `(B,14,7,7)` shape; all pixels except `(3, 3)` zeroed across all 14 channels | `72,289` | **YES** |
| No-mask Ablation | `T11-CNN-M-NOMASK` (1 run) | `[32, 7, 3, 3]` | `7` | `0` | `7` | `(7, 7)` | Precipitation-only `(B, 7, 7, 7)`; removes exactly the 7 mask channels (`-2,016` params) | `70,273` | **YES** |

### 2.3 Root Cause & Gate Resolution
- **Root Cause:** The Task 13J.1C Section 3 prose incorrectly wrote `"log1p-transformed 7-day precipitation patches stacked with the valid-context mask channel (8 channels total, 13 × 13 spatial patch)"`. In reality, the Task 13J.1C execution script itself used `(B, 14, 7, 7)` / `(B, 7, 7, 7)` and linear `spatial_scaler.json` (which is why its `vec_max_diff` was `0.0` and all CNN metrics matched stored values to $\le 3.14 \times 10^{-8}$).
- **Gate Verdict:** **DOCUMENTATION ERROR ONLY — PROCEED TO PHASE 2.** Zero conflict exists between the approved design and the actual implementation or saved checkpoints.

---

## 3. Validation Inference and Batch-Size Verification (Phase 2)

All **15 global temporal `best.pt` checkpoints** were evaluated on the global validation split (`N = 228,278` samples, `8,508` positives, `219,770` negatives, `1,454` dates from `2018-01-08` to `2021-12-31`, `157` eligible cells/day) using each family's **exact original evaluation batch size** (`512` for MLP, `256` for CNN). Runtime: `41.06 s` on `cuda:0` (GTX 1050 Ti).

| Run ID | Family | Eval Batch Size | Observed AP | $|\Delta\text{AP}|$ vs Stored | Observed ROC-AUC | $|\Delta\text{AUC}|$ vs Stored | $|\Delta\text{Brier}|$ vs Stored | $|\Delta\text{LogLoss}|$ vs Stored | $\Delta[\text{TP,FP,TN,FN}]$ | Stored Thr | Obs F1 | Obs F2 (@Thr) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `T11-MLP-M` | MLP | `512` | `0.114873` | `0.0` | `0.814583` | `0.0` | `0.0` | `2.16e-8` | `[0,0,0,0]` | `0.706057` | `0.201647` | `0.311164` |
| `T11-CNN-M` | CNN | `256` | `0.133344` | `0.0` | `0.835880` | `0.0` | `0.0` | `6.35e-8` | `[0,0,0,0]` | `0.730101` | `0.218095` | `0.331985` |
| `T11-MLP-S` | MLP | `512` | `0.116212` | `0.0` | `0.815181` | `0.0` | `0.0` | `3.89e-8` | `[0,0,0,0]` | `0.708739` | `0.202713` | `0.317952` |
| `T11-MLP-D` | MLP | `512` | `0.114598` | `0.0` | `0.814310` | `0.0` | `0.0` | `3.39e-9` | `[0,0,0,0]` | `0.715907` | `0.201220` | `0.303633` |
| `T11-CNN-S` | CNN | `256` | `0.134794` | `0.0` | `0.839281` | `0.0` | `0.0` | `3.99e-9` | `[0,0,0,0]` | `0.715672` | `0.218241` | `0.336871` |
| `T11-CNN-M-CENTER` | CNN | `256` | `0.115502` | `0.0` | `0.813420` | `0.0` | `0.0` | `1.62e-8` | `[0,0,0,0]` | `0.704096` | `0.203667` | `0.305664` |
| `T11-CNN-M-NOMASK` | CNN | `256` | `0.131136` | `0.0` | `0.835888` | `0.0` | `0.0` | `4.06e-10` | `[0,0,0,0]` | `0.738921` | `0.221399` | `0.322475` |
| `T11-MLP-M-LR3E4` | MLP | `512` | `0.114380` | `0.0` | `0.815058` | `0.0` | `0.0` | `2.09e-8` | `[0,0,0,0]` | `0.715427` | `0.203080` | `0.312439` |
| `T11-MLP-M-LR3E3` | MLP | `512` | `0.115541` | `0.0` | `0.815254` | `0.0` | `0.0` | `2.19e-8` | `[0,0,0,0]` | `0.710680` | `0.201870` | `0.311549` |
| `T11-CNN-M-LR3E4` | CNN | `256` | `0.128021` | `0.0` | `0.832459` | `0.0` | `0.0` | `5.38e-9` | `[0,0,0,0]` | `0.707928` | `0.215839` | `0.326121` |
| `T11-CNN-M-LR3E3` | CNN | `256` | `0.136782` | `0.0` | `0.817979` | `0.0` | `0.0` | `4.38e-8` | `[0,0,0,0]` | `0.714256` | `0.217401` | `0.322478` |
| `T11-MLP-STAB-S43` | MLP | `512` | `0.115819` | `0.0` | `0.815544` | `0.0` | `0.0` | `7.12e-9` | `[0,0,0,0]` | `0.727521` | `0.202073` | `0.315764` |
| `T11-MLP-STAB-S44` | MLP | `512` | `0.115330` | `0.0` | `0.814958` | `0.0` | `0.0` | `2.76e-8` | `[0,0,0,0]` | `0.725338` | `0.201511` | `0.313218` |
| `T11-CNN-STAB-S43` | CNN | `256` | `0.129714` | `0.0` | `0.836090` | `0.0` | `0.0` | `1.46e-8` | `[0,0,0,0]` | `0.689000` | `0.224723` | `0.336806` |
| `T11-CNN-STAB-S44` | CNN | `256` | `0.127257` | `0.0` | `0.831570` | `0.0` | `0.0` | `7.06e-9` | `[0,0,0,0]` | `0.753564` | `0.212639` | `0.310262` |

Using exact original batch sizes eliminated all `1e-8` AP/AUC/Brier rounding drift observed under batch size `4096` in Task 13J.1C, yielding **bit-exact `0.0`** agreement across all 15 models on `AP`, `ROC-AUC`, `Brier`, and confusion counts.

---

## 4. Bootstrap Implementation and Reproducibility Details

- **Environment & RNG:** NumPy `2.4.6`, `numpy.random.default_rng(20261301)`, bit generator **`PCG64`**.
- **Scope:** 15 global temporal models only (`T = 1,454` ordered validation dates `2018-01-08 .. 2021-12-31`, `157` target cells per day, `228,278` observations).
- **Resampling Scheme (Moving / Overlapping Temporal Block Bootstrap):**
  - Generated sequentially from the single `rng` instance in order `L = 28` (primary), `L = 7`, `L = 56`, with `B = 1,000` replicates per block length:
    - `L = 28`: `1,427` valid starting positions (`0..1426`), `ceil(1454 / 28) = 52` blocks drawn uniformly with replacement, truncated to `1,454` days.
    - `L = 7`: `1,448` valid starting positions (`0..1447`), `ceil(1454 / 7) = 208` blocks, truncated to `1,454` days.
    - `L = 56`: `1,399` valid starting positions (`0..1398`), `ceil(1454 / 56) = 26` blocks, truncated to `1,454` days.
  - **Common Random Numbers (CRN):** All 15 models share the exact same `(1000, 1454)` integer day-multiplicity matrix `W_by_L[L]` (verified `W_mat.sum(axis=1) == 1454` for all replicates). Every sampled day multiplies all `157` cells jointly.
- **Exact Weighted-Sample Computation & Synthetic Verification:**
  - Each model's scores were sorted once (`argsort(-probs, kind='mergesort')`) and tie-grouped via `task13i_matrix.group_ends`. Weighted stepwise AP and tie-aware weighted ROC-AUC were computed from cumulative positive/total weights at tie-group endpoints. Weighted Brier, unweighted `binary_cross_entropy_with_logits` log loss, and fixed-threshold `TP/FP/TN/FN` (`F1`, `F2`, `Precision`, `Recall`) were computed via exact day-sum matrix multiplication `W_mat @ day_vec`.
  - **Synthetic Equivalence Test (10 days $\times$ 4 cells, intentional score ties, day multiplicities `{0,1,2,3}`):** Verified against explicit array expansion using `task13i_matrix.average_precision` and `task13i_matrix.roc_auc`:
    - $|\Delta\text{AP}| = 5.55 \times 10^{-17}$, $|\Delta\text{ROC-AUC}| = 0.0$, $|\Delta\text{Brier}| = 0.0$, $|\Delta\text{LogLoss}| = 0.0$, confusion counts exact (`True`).
- **Confidence Intervals:** 95% percentile intervals (`np.percentile(valid, [2.5, 97.5])`), sample bootstrap SE (`ddof=1`), and bootstrap mean. All intervals are **descriptive uncertainty intervals**, not formal hypothesis tests. Total runtime (Phase 2 + Phase 3): `617.52 s` (`10m 18s`).

---

## 5. Primary 28-Day Results (`L = 28`, `B = 1,000`, `n_valid = 1,000`, `n_deg = 0` for all models & metrics)

All entries below are **observed bootstrap statistics** (mean, SE, `[2.5th, 97.5th]` percentile descriptive CI) computed with fixed validation-F1 thresholds.

### 5.1 Discrimination & Thresholded Metrics (`L = 28`)

| Run ID | AP Mean (SE) `[2.5%, 97.5%]` | ROC-AUC Mean (SE) `[2.5%, 97.5%]` | F1 Mean (SE) `[2.5%, 97.5%]` | F2 Mean (SE) `[2.5%, 97.5%]` |
| :--- | :---: | :---: | :---: | :---: |
| `T11-MLP-M` | `0.116493` (`0.014212`) `[0.088780, 0.143932]` | `0.816314` (`0.022156`) `[0.770788, 0.858049]` | `0.204075` (`0.020618`) `[0.162298, 0.244664]` | `0.314549` (`0.028103`) `[0.255252, 0.368032]` |
| `T11-CNN-M` | `0.134919` (`0.017108`) `[0.102600, 0.169841]` | `0.836206` (`0.020411`) `[0.793525, 0.875931]` | `0.219887` (`0.021280`) `[0.175265, 0.261987]` | `0.333995` (`0.029257`) `[0.272581, 0.390842]` |
| `T11-MLP-S` | `0.117891` (`0.015085`) `[0.088750, 0.147479]` | `0.816918` (`0.022047`) `[0.771544, 0.858673]` | `0.205100` (`0.020920`) `[0.162415, 0.246385]` | `0.321236` (`0.028551`) `[0.263080, 0.377205]` |
| `T11-MLP-D` | `0.116221` (`0.014377`) `[0.088445, 0.144040]` | `0.816009` (`0.022286`) `[0.770221, 0.858368]` | `0.203589` (`0.021180`) `[0.161577, 0.244202]` | `0.306934` (`0.028535`) `[0.247680, 0.360934]` |
| `T11-CNN-S` | `0.136478` (`0.016903`) `[0.104011, 0.170758]` | `0.839986` (`0.020596`) `[0.798022, 0.879637]` | `0.220238` (`0.021993`) `[0.174884, 0.264456]` | `0.339459` (`0.030638`) `[0.274981, 0.399129]` |
| `T11-CNN-M-CENTER` | `0.117272` (`0.014321`) `[0.089127, 0.145577]` | `0.814973` (`0.021120`) `[0.771978, 0.856074]` | `0.205530` (`0.020577`) `[0.163404, 0.245877]` | `0.308138` (`0.027226`) `[0.249774, 0.358838]` |
| `T11-CNN-M-NOMASK` | `0.133018` (`0.015442`) `[0.101877, 0.163868]` | `0.836339` (`0.020497`) `[0.794515, 0.873481]` | `0.222781` (`0.021741`) `[0.178531, 0.265735]` | `0.324180` (`0.029672`) `[0.262565, 0.379651]` |
| `T11-MLP-M-LR3E4` | `0.115984` (`0.014268`) `[0.088281, 0.143782]` | `0.816743` (`0.022017`) `[0.771347, 0.858173]` | `0.205360` (`0.020896`) `[0.164317, 0.246546]` | `0.315569` (`0.028411`) `[0.256025, 0.370094]` |
| `T11-MLP-M-LR3E3` | `0.117158` (`0.014173`) `[0.088931, 0.143985]` | `0.816948` (`0.022063`) `[0.771638, 0.858283]` | `0.204193` (`0.020945`) `[0.161817, 0.244052]` | `0.314793` (`0.028407`) `[0.256504, 0.367940]` |
| `T11-CNN-M-LR3E4` | `0.129790` (`0.016836`) `[0.098164, 0.165694]` | `0.833247` (`0.021068`) `[0.790784, 0.873079]` | `0.217399` (`0.020427`) `[0.176953, 0.257023]` | `0.327885` (`0.028453`) `[0.265525, 0.381143]` |
| `T11-CNN-M-LR3E3` | `0.139382` (`0.019122`) `[0.101546, 0.177879]` | `0.818964` (`0.020853`) `[0.776211, 0.860010]` | `0.219515` (`0.020155`) `[0.180164, 0.257519]` | `0.324990` (`0.026914`) `[0.268855, 0.374804]` |
| `T11-MLP-STAB-S43` | `0.117457` (`0.014725`) `[0.088623, 0.146866]` | `0.817247` (`0.021920`) `[0.771451, 0.858555]` | `0.204281` (`0.020688`) `[0.162259, 0.244033]` | `0.318753` (`0.028036`) `[0.260968, 0.370080]` |
| `T11-MLP-STAB-S44` | `0.117035` (`0.014145`) `[0.088976, 0.144004]` | `0.816708` (`0.021898`) `[0.771605, 0.858482]` | `0.203899` (`0.020701`) `[0.162023, 0.243652]` | `0.316460` (`0.027949`) `[0.258918, 0.369040]` |
| `T11-CNN-STAB-S43` | `0.131424` (`0.016327`) `[0.099729, 0.163182]` | `0.836556` (`0.020490`) `[0.796238, 0.875754]` | `0.226621` (`0.021954`) `[0.184092, 0.268655]` | `0.339184` (`0.030238`) `[0.275340, 0.395376]` |
| `T11-CNN-STAB-S44` | `0.129093` (`0.014416`) `[0.100189, 0.156610]` | `0.832080` (`0.021005`) `[0.790612, 0.872695]` | `0.214105` (`0.020218`) `[0.174054, 0.252426]` | `0.311933` (`0.027515`) `[0.254144, 0.362263]` |

### 5.2 Calibration & Supporting Precision / Recall Metrics (`L = 28`)

| Run ID | Brier Mean (SE) `[2.5%, 97.5%]` | LogLoss Mean (SE) `[2.5%, 97.5%]` | Precision Mean (SE) `[2.5%, 97.5%]` | Recall Mean (SE) `[2.5%, 97.5%]` |
| :--- | :---: | :---: | :---: | :---: |
| `T11-MLP-M` | `0.168167` (`0.020093`) `[0.128414, 0.210386]` | `0.484633` (`0.048936`) `[0.388965, 0.586316]` | `0.128788` (`0.014228`) `[0.101132, 0.156846]` | `0.493053` (`0.038662`) `[0.406519, 0.563840]` |
| `T11-CNN-M` | `0.175560` (`0.020307`) `[0.135942, 0.215901]` | `0.512950` (`0.049410`) `[0.417006, 0.611263]` | `0.140159` (`0.014640`) `[0.109876, 0.169077]` | `0.511290` (`0.040414`) `[0.423613, 0.586911]` |
| `T11-MLP-S` | `0.168520` (`0.020180`) `[0.128863, 0.211241]` | `0.478171` (`0.049415`) `[0.380930, 0.580378]` | `0.128042` (`0.014323`) `[0.099423, 0.156626]` | `0.517002` (`0.038364`) `[0.433758, 0.587808]` |
| `T11-MLP-D` | `0.167541` (`0.019875`) `[0.128253, 0.209488]` | `0.486913` (`0.048134`) `[0.393121, 0.587069]` | `0.130481` (`0.014833`) `[0.101764, 0.159527]` | `0.464774` (`0.039117`) `[0.382963, 0.535828]` |
| `T11-CNN-S` | `0.171748` (`0.020536`) `[0.131783, 0.213954]` | `0.500359` (`0.049536`) `[0.404220, 0.601763]` | `0.138980` (`0.014995`) `[0.108564, 0.168885]` | `0.531984` (`0.043721`) `[0.437638, 0.614195]` |
| `T11-CNN-M-CENTER` | `0.155279` (`0.018188`) `[0.119255, 0.193930]` | `0.455927` (`0.044017`) `[0.368799, 0.548356]` | `0.132238` (`0.014533`) `[0.102814, 0.160583]` | `0.462532` (`0.035568`) `[0.386557, 0.528815]` |
| `T11-CNN-M-NOMASK` | `0.144074` (`0.019861`) `[0.105281, 0.185211]` | `0.409362` (`0.050781`) `[0.310883, 0.513123]` | `0.146490` (`0.015173`) `[0.116185, 0.176112]` | `0.465796` (`0.040698`) `[0.380272, 0.540596]` |
| `T11-MLP-M-LR3E4` | `0.162646` (`0.020232`) `[0.122334, 0.205539]` | `0.463929` (`0.050010`) `[0.365673, 0.568497]` | `0.129868` (`0.014446`) `[0.101487, 0.158335]` | `0.492236` (`0.038840`) `[0.408506, 0.563049]` |
| `T11-MLP-M-LR3E3` | `0.168956` (`0.020115`) `[0.129032, 0.211341]` | `0.487153` (`0.049031`) `[0.391200, 0.589226]` | `0.128849` (`0.014497`) `[0.100215, 0.157122]` | `0.493668` (`0.038874`) `[0.409416, 0.564516]` |
| `T11-CNN-M-LR3E4` | `0.154996` (`0.020171`) `[0.115590, 0.195860]` | `0.440574` (`0.050344`) `[0.341866, 0.542376]` | `0.139265` (`0.014003`) `[0.112189, 0.167089]` | `0.496468` (`0.040615`) `[0.407143, 0.573425]` |
| `T11-CNN-M-LR3E3` | `0.145915` (`0.019539`) `[0.108518, 0.185087]` | `0.423600` (`0.049186`) `[0.328842, 0.522420]` | `0.142527` (`0.014298`) `[0.115602, 0.169655]` | `0.478814` (`0.036855`) `[0.398292, 0.546333]` |
| `T11-MLP-STAB-S43` | `0.167138` (`0.021034`) `[0.125267, 0.211917]` | `0.474220` (`0.052753`) `[0.370562, 0.585450]` | `0.127851` (`0.014235`) `[0.099682, 0.155607]` | `0.509805` (`0.037325`) `[0.428027, 0.578513]` |
| `T11-MLP-STAB-S44` | `0.172666` (`0.020880`) `[0.131300, 0.217024]` | `0.494489` (`0.051785`) `[0.392999, 0.603582]` | `0.128071` (`0.014292`) `[0.099430, 0.156221]` | `0.501655` (`0.036970`) `[0.421390, 0.569564]` |
| `T11-CNN-STAB-S43` | `0.139800` (`0.018822`) `[0.103431, 0.177739]` | `0.395794` (`0.047127`) `[0.303393, 0.489026]` | `0.145969` (`0.015161`) `[0.116422, 0.175205]` | `0.507678` (`0.042236`) `[0.417477, 0.586782]` |
| `T11-CNN-STAB-S44` | `0.148893` (`0.021102`) `[0.107408, 0.192442]` | `0.425357` (`0.055234`) `[0.317035, 0.538610]` | `0.140699` (`0.014349`) `[0.113201, 0.168116]` | `0.449305` (`0.039665`) `[0.363795, 0.521093]` |

---

## 6. 7-Day Sensitivity Results (`L = 7`, `B = 1,000`, `n_valid = 1,000`, `n_deg = 0` for all models & metrics)

| Run ID | AP Mean (SE) `[2.5%, 97.5%]` | ROC-AUC Mean (SE) `[2.5%, 97.5%]` | Brier Mean (SE) `[2.5%, 97.5%]` | LogLoss Mean (SE) `[2.5%, 97.5%]` | F1 Mean (SE) `[2.5%, 97.5%]` | F2 Mean (SE) `[2.5%, 97.5%]` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `T11-MLP-M` | `0.114685` (`0.013920`) `[0.088881, 0.142095]` | `0.813653` (`0.015638`) `[0.784617, 0.845167]` | `0.168286` (`0.011526`) `[0.147310, 0.190553]` | `0.484913` (`0.027964`) `[0.433181, 0.539344]` | `0.200905` (`0.019946`) `[0.162709, 0.238850]` | `0.309772` (`0.026771`) `[0.257147, 0.358482]` |
| `T11-CNN-M` | `0.133627` (`0.016041`) `[0.102553, 0.163581]` | `0.835130` (`0.014483`) `[0.806613, 0.862139]` | `0.175981` (`0.011537`) `[0.153948, 0.198034]` | `0.513823` (`0.028078`) `[0.459441, 0.568480]` | `0.217303` (`0.021356`) `[0.175530, 0.258029]` | `0.330538` (`0.028420`) `[0.272143, 0.382794]` |
| `T11-MLP-S` | `0.115986` (`0.014583`) `[0.089481, 0.144135]` | `0.814240` (`0.015528`) `[0.785165, 0.844989]` | `0.168681` (`0.011550`) `[0.147337, 0.191115]` | `0.478606` (`0.028151`) `[0.425562, 0.532834]` | `0.201925` (`0.020242`) `[0.161661, 0.241001]` | `0.316407` (`0.027158`) `[0.263228, 0.366675]` |
| `T11-MLP-D` | `0.114408` (`0.013930`) `[0.088413, 0.141992]` | `0.813377` (`0.015692`) `[0.784366, 0.845068]` | `0.167635` (`0.011405`) `[0.147025, 0.189381]` | `0.487128` (`0.027526`) `[0.436789, 0.540203]` | `0.200362` (`0.020241`) `[0.162257, 0.239110]` | `0.302089` (`0.026944`) `[0.251548, 0.351962]` |
| `T11-CNN-S` | `0.134905` (`0.016277`) `[0.104379, 0.167227]` | `0.838442` (`0.014487`) `[0.809781, 0.866561]` | `0.172107` (`0.011761`) `[0.150258, 0.194850]` | `0.501145` (`0.028316`) `[0.448170, 0.555509]` | `0.217526` (`0.021789`) `[0.176109, 0.258580]` | `0.335478` (`0.029452`) `[0.276795, 0.389884]` |
| `T11-CNN-M-CENTER` | `0.115483` (`0.014085`) `[0.090019, 0.142993]` | `0.812466` (`0.015185`) `[0.783466, 0.842067]` | `0.155342` (`0.010619`) `[0.135770, 0.176420]` | `0.456094` (`0.025593`) `[0.408235, 0.506752]` | `0.202844` (`0.020249`) `[0.164400, 0.242349]` | `0.304163` (`0.026408`) `[0.252223, 0.354793]` |
| `T11-CNN-M-NOMASK` | `0.131295` (`0.015756`) `[0.100458, 0.162452]` | `0.834831` (`0.014565`) `[0.804324, 0.861583]` | `0.144368` (`0.011468`) `[0.122311, 0.166436]` | `0.410127` (`0.029096`) `[0.353850, 0.466082]` | `0.220396` (`0.022800`) `[0.177342, 0.263640]` | `0.320892` (`0.030103`) `[0.263129, 0.379299]` |
| `T11-MLP-M-LR3E4` | `0.114195` (`0.013921`) `[0.088609, 0.141496]` | `0.814097` (`0.015533`) `[0.784851, 0.844823]` | `0.162752` (`0.011665`) `[0.141492, 0.185377]` | `0.464215` (`0.028693`) `[0.411187, 0.519457]` | `0.202236` (`0.020127`) `[0.163650, 0.241971]` | `0.310879` (`0.026947`) `[0.258529, 0.360681]` |
| `T11-MLP-M-LR3E3` | `0.115356` (`0.013895`) `[0.089398, 0.142297]` | `0.814340` (`0.015559`) `[0.785056, 0.845721]` | `0.169047` (`0.011558`) `[0.148088, 0.191216]` | `0.487359` (`0.028070`) `[0.435904, 0.541549]` | `0.201099` (`0.020105`) `[0.162444, 0.240584]` | `0.310079` (`0.026954`) `[0.258475, 0.359566]` |
| `T11-CNN-M-LR3E4` | `0.127920` (`0.015580`) `[0.099582, 0.159228]` | `0.831473` (`0.014716`) `[0.801894, 0.858723]` | `0.155416` (`0.011573`) `[0.133260, 0.177831]` | `0.441606` (`0.028678`) `[0.386577, 0.497924]` | `0.214806` (`0.020729`) `[0.174932, 0.256237]` | `0.324416` (`0.027616`) `[0.270303, 0.375664]` |
| `T11-CNN-M-LR3E3` | `0.137322` (`0.017496`) `[0.103302, 0.172929]` | `0.817453` (`0.015448`) `[0.787345, 0.846941]` | `0.146465` (`0.011039`) `[0.126331, 0.168196]` | `0.424909` (`0.027718`) `[0.374248, 0.479663]` | `0.216644` (`0.020989`) `[0.175696, 0.257700]` | `0.321106` (`0.027083`) `[0.265814, 0.372643]` |
| `T11-MLP-STAB-S43` | `0.115641` (`0.014419`) `[0.088893, 0.143416]` | `0.814594` (`0.015463`) `[0.785414, 0.844759]` | `0.167240` (`0.012090`) `[0.144931, 0.190579]` | `0.474484` (`0.030191`) `[0.419005, 0.533141]` | `0.201241` (`0.020236`) `[0.161419, 0.240387]` | `0.314158` (`0.027086`) `[0.261212, 0.363900]` |
| `T11-MLP-STAB-S44` | `0.115160` (`0.013848`) `[0.089025, 0.142591]` | `0.814036` (`0.015481`) `[0.784757, 0.844580]` | `0.172784` (`0.011984`) `[0.150465, 0.196250]` | `0.494740` (`0.029634`) `[0.439197, 0.552193]` | `0.200746` (`0.020153`) `[0.161833, 0.239523]` | `0.311747` (`0.026827`) `[0.258187, 0.360735]` |
| `T11-CNN-STAB-S43` | `0.129787` (`0.015680`) `[0.099058, 0.160296]` | `0.835008` (`0.014865`) `[0.804274, 0.863668]` | `0.140135` (`0.010786`) `[0.119145, 0.160542]` | `0.396656` (`0.026822`) `[0.344313, 0.447080]` | `0.223657` (`0.022160`) `[0.180811, 0.267187]` | `0.334936` (`0.029487`) `[0.280115, 0.391133]` |
| `T11-CNN-STAB-S44` | `0.127760` (`0.014348`) `[0.101346, 0.156623]` | `0.830908` (`0.014514`) `[0.801700, 0.859210]` | `0.149278` (`0.012112`) `[0.126361, 0.172906]` | `0.426184` (`0.031528`) `[0.367386, 0.487317]` | `0.211776` (`0.019962`) `[0.175100, 0.250659]` | `0.308778` (`0.026350`) `[0.258586, 0.358455]` |

---

## 7. 56-Day Sensitivity Results (`L = 56`, `B = 1,000`, `n_valid = 1,000`, `n_deg = 0` for all models & metrics)

| Run ID | AP Mean (SE) `[2.5%, 97.5%]` | ROC-AUC Mean (SE) `[2.5%, 97.5%]` | Brier Mean (SE) `[2.5%, 97.5%]` | LogLoss Mean (SE) `[2.5%, 97.5%]` | F1 Mean (SE) `[2.5%, 97.5%]` | F2 Mean (SE) `[2.5%, 97.5%]` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `T11-MLP-M` | `0.113309` (`0.012598`) `[0.087477, 0.136977]` | `0.815502` (`0.027664`) `[0.760485, 0.866007]` | `0.167286` (`0.026952`) `[0.115566, 0.218741]` | `0.482332` (`0.065700`) `[0.356596, 0.608286]` | `0.200224` (`0.017784`) `[0.164546, 0.232417]` | `0.309780` (`0.023951`) `[0.261166, 0.351468]` |
| `T11-CNN-M` | `0.130992` (`0.015894`) `[0.098473, 0.160917]` | `0.835154` (`0.025777`) `[0.785171, 0.884287]` | `0.174269` (`0.027390`) `[0.119868, 0.226405]` | `0.509705` (`0.066554`) `[0.375337, 0.635393]` | `0.215749` (`0.018523`) `[0.177633, 0.250062]` | `0.328332` (`0.025607`) `[0.276521, 0.374888]` |
| `T11-MLP-S` | `0.114559` (`0.013437`) `[0.086855, 0.140774]` | `0.816214` (`0.027468`) `[0.762099, 0.866384]` | `0.167622` (`0.027099`) `[0.115738, 0.219846]` | `0.475823` (`0.066442`) `[0.348620, 0.604519]` | `0.201440` (`0.018112`) `[0.165430, 0.235626]` | `0.316735` (`0.024408`) `[0.267012, 0.359939]` |
| `T11-MLP-D` | `0.112947` (`0.012819`) `[0.086871, 0.137136]` | `0.815127` (`0.027822`) `[0.759663, 0.866234]` | `0.166689` (`0.026638`) `[0.115541, 0.217499]` | `0.484699` (`0.064563`) `[0.361036, 0.608821]` | `0.199490` (`0.018316`) `[0.162118, 0.232690]` | `0.301936` (`0.024446`) `[0.252503, 0.345448]` |
| `T11-CNN-S` | `0.132627` (`0.015433`) `[0.100547, 0.161714]` | `0.838796` (`0.025956`) `[0.787798, 0.888338]` | `0.170671` (`0.027660`) `[0.115305, 0.223643]` | `0.497607` (`0.066655`) `[0.364398, 0.624951]` | `0.215872` (`0.019145`) `[0.175145, 0.251620]` | `0.333639` (`0.026760`) `[0.277544, 0.381233]` |
| `T11-CNN-M-CENTER` | `0.113973` (`0.013057`) `[0.088055, 0.138728]` | `0.814169` (`0.026259`) `[0.762436, 0.862257]` | `0.154438` (`0.024349`) `[0.107352, 0.200673]` | `0.453775` (`0.058982`) `[0.340696, 0.566524]` | `0.201751` (`0.017883`) `[0.166168, 0.233677]` | `0.303626` (`0.023520`) `[0.255244, 0.344651]` |
| `T11-CNN-M-NOMASK` | `0.129420` (`0.014348`) `[0.098734, 0.154997]` | `0.835183` (`0.026119`) `[0.784887, 0.885021]` | `0.142988` (`0.026741`) `[0.090820, 0.193211]` | `0.406465` (`0.068466`) `[0.273259, 0.534025]` | `0.218247` (`0.019145`) `[0.178992, 0.252519]` | `0.318196` (`0.026627`) `[0.264583, 0.366683]` |
| `T11-MLP-M-LR3E4` | `0.112713` (`0.012849`) `[0.086770, 0.137154]` | `0.815955` (`0.027492`) `[0.761976, 0.866374]` | `0.161772` (`0.027105`) `[0.109234, 0.213282]` | `0.461608` (`0.067095`) `[0.333047, 0.590173]` | `0.201347` (`0.018014`) `[0.166173, 0.233892]` | `0.310581` (`0.024206`) `[0.262084, 0.353466]` |
| `T11-MLP-M-LR3E3` | `0.113985` (`0.012603`) `[0.087943, 0.137529]` | `0.816106` (`0.027534`) `[0.760899, 0.866879]` | `0.168073` (`0.026935`) `[0.116234, 0.219718]` | `0.484845` (`0.065715`) `[0.358835, 0.611340]` | `0.200087` (`0.018245`) `[0.163400, 0.232803]` | `0.309642` (`0.024476`) `[0.259097, 0.352401]` |
| `T11-CNN-M-LR3E4` | `0.126129` (`0.014641`) `[0.095683, 0.152931]` | `0.832039` (`0.026664`) `[0.780279, 0.883179]` | `0.153952` (`0.027239`) `[0.100676, 0.205162]` | `0.437819` (`0.068025`) `[0.304897, 0.566981]` | `0.213271` (`0.016616`) `[0.179196, 0.244114]` | `0.322452` (`0.023533`) `[0.270058, 0.363911]` |
| `T11-CNN-M-LR3E3` | `0.135484` (`0.017131`) `[0.100118, 0.167489]` | `0.817452` (`0.025633`) `[0.766607, 0.865962]` | `0.144873` (`0.026349`) `[0.092048, 0.194599]` | `0.420912` (`0.066351`) `[0.286899, 0.545966]` | `0.215228` (`0.017778`) `[0.179100, 0.248348]` | `0.319294` (`0.023782`) `[0.271056, 0.361811]` |
| `T11-MLP-STAB-S43` | `0.114262` (`0.013119`) `[0.088113, 0.140330]` | `0.816575` (`0.027480`) `[0.762049, 0.867217]` | `0.166224` (`0.028179`) `[0.111708, 0.219993]` | `0.471775` (`0.070767`) `[0.336272, 0.607146]` | `0.200650` (`0.018067`) `[0.164482, 0.233449]` | `0.314263` (`0.024140`) `[0.264937, 0.356750]` |
| `T11-MLP-STAB-S44` | `0.113989` (`0.012549`) `[0.087532, 0.137026]` | `0.815999` (`0.027363`) `[0.761405, 0.866494]` | `0.171741` (`0.027998`) `[0.117674, 0.225442]` | `0.492033` (`0.069494`) `[0.359213, 0.625411]` | `0.200087` (`0.018074`) `[0.164249, 0.232732]` | `0.311725` (`0.024134`) `[0.261114, 0.354083]` |
| `T11-CNN-STAB-S43` | `0.128003` (`0.014715`) `[0.097035, 0.155148]` | `0.835469` (`0.025888`) `[0.784481, 0.886591]` | `0.138720` (`0.025477`) `[0.088402, 0.187480]` | `0.392934` (`0.063858`) `[0.266712, 0.514256]` | `0.222631` (`0.019144`) `[0.183725, 0.257289]` | `0.333902` (`0.026692`) `[0.278130, 0.381587]` |
| `T11-CNN-STAB-S44` | `0.125774` (`0.013076`) `[0.099565, 0.150174]` | `0.830908` (`0.027024`) `[0.777357, 0.880299]` | `0.147619` (`0.028414`) `[0.091595, 0.201130]` | `0.421920` (`0.074340`) `[0.274194, 0.562949]` | `0.210107` (`0.018123`) `[0.174270, 0.242380]` | `0.306536` (`0.024584`) `[0.258656, 0.349774]` |

---

## 8. Paired `T11-CNN-M − T11-MLP-M` Descriptive Intervals (Common Random Numbers)

Computed from identical day-block draws (`B = 1,000`, `n_valid = 1,000`, `n_deg = 0`). These are **descriptive paired uncertainty intervals**, not p-values or formal proof of statistical significance.

| Contrast | Block Length | Observed Point Diff | Bootstrap Mean | Bootstrap SE | 95% Percentile CI `[2.5%, 97.5%]` | CI Width | Strictly Above 0? |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`T11-CNN-M − T11-MLP-M` ($\Delta\text{AP}$)** | **`L = 28` (Primary)** | `+0.018471` | `+0.018426` | `0.006136` | **`[+0.007335, +0.031957]`** | `0.024622` | Yes |
| **`T11-CNN-M − T11-MLP-M` ($\Delta\text{AP}$)** | `L = 7` (Sensitivity) | `+0.018471` | `+0.018942` | `0.006149` | `[+0.008177, +0.031959]` | `0.023782` | Yes |
| **`T11-CNN-M − T11-MLP-M` ($\Delta\text{AP}$)** | `L = 56` (Sensitivity) | `+0.018471` | `+0.017682` | `0.005536` | `[+0.007223, +0.028870]` | `0.021647` | Yes |
| **`T11-CNN-M − T11-MLP-M` ($\Delta\text{ROC-AUC}$)** | **`L = 28` (Primary)** | `+0.021297` | `+0.019891` | `0.007638` | **`[+0.005172, +0.034272]`** | `0.029100` | Yes |
| **`T11-CNN-M − T11-MLP-M` ($\Delta\text{ROC-AUC}$)** | `L = 7` (Sensitivity) | `+0.021297` | `+0.021477` | `0.006657` | `[+0.008609, +0.034462]` | `0.025853` | Yes |
| **`T11-CNN-M − T11-MLP-M` ($\Delta\text{ROC-AUC}$)** | `L = 56` (Sensitivity) | `+0.021297` | `+0.019652` | `0.008002` | `[+0.004133, +0.035523]` | `0.031390` | Yes |

Notice how CRN pairing cancels shared temporal variability: although the marginal `L = 28` AP CIs of `T11-MLP-M` (`[0.0888, 0.1439]`) and `T11-CNN-M` (`[0.1026, 0.1698]`) overlap substantially, their **paired** $\Delta\text{AP}$ SE (`0.0061`) is ~`2.5×` smaller than either marginal SE (`0.0142` / `0.0171`), keeping the entire 95% paired interval strictly positive across all three block lengths.

---

## 9. Degenerate Replicate Counts

- **Total draws audited:** `15` models $\times$ `3` block lengths $\times$ `1,000` replicates = `45,000` replicate evaluations across `8` metrics (`AP`, `ROC-AUC`, `Brier`, `LogLoss`, `F1`, `F2`, `Precision`, `Recall`).
- **Degenerate replicates observed:** **`0`** (`n_valid = 1,000`, `n_deg = 0` for every model, block length, and metric, including paired contrasts). No replicate contained zero positives or zero negatives.

---

## 10. Spatial Protocol C Treatment (Phase 4 — Strictly Separate Track)

Per Task 11 and Task 13J.1D restrictions, **no bootstrap confidence intervals and no spatial p-values** were computed for the 4 spatial folds (`B1`–`B4`). Approved descriptive summaries from Task 13J.1C (evaluated on each fold's permitted validation cells `train_cell_positions`: `56, 26, 26, 64` cells during `2018–2021`) are retained unchanged and strictly separate from the Global Temporal track:

| Group / Contrast | Metric | `B1` (56 cells) | `B2` (26 cells) | `B3` (26 cells) | `B4` (64 cells) | 4-Fold Mean | Sample SD ($s$, `ddof=1`) | Range |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Spatial MLP** | AP | `0.135043` | `0.131964` | `0.100918` | `0.110514` | `0.119610` | `0.016562` | `0.034125` |
| **Spatial CNN** | AP | `0.162257` | `0.156121` | `0.110050` | `0.110092` | `0.134630` | `0.028468` | `0.052207` |
| **Paired `CNN − MLP`** | **$\Delta\text{AP}$** | `+0.027214` | `+0.024157` | `+0.009132` | `-0.000422` | `+0.015020` | `0.012978` | `0.027636` |
| **Spatial MLP** | ROC-AUC | `0.834876` | `0.831953` | `0.782863` | `0.804869` | `0.813640` | `0.024566` | `0.052013` |
| **Spatial CNN** | ROC-AUC | `0.864389` | `0.845046` | `0.798439` | `0.817763` | `0.831409` | `0.029137` | `0.065950` |
| **Paired `CNN − MLP`** | **$\Delta\text{ROC-AUC}$** | `+0.029512` | `+0.013093` | `+0.015576` | `+0.012893` | `+0.017768` | `0.007924` | `0.016619` |

---

## 11. Interpretation and Limitations (Phase 5)

### 11.1 Derived CI-Width Sensitivity Across Block Lengths (15 Global Models)

| Metric | Mean CI Width (`L = 7`) | Mean CI Width (`L = 28`) | Mean CI Width (`L = 56`) | Mean Ratio `L=28 / L=7` (Min–Max) | Mean Ratio `L=56 / L=28` (Min–Max) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **AP** | `0.057330` | `0.060631` | `0.054617` | `1.057×` (`1.000–1.132×`) | `0.901×` (`0.848–0.929×`) |
| **ROC-AUC** | `0.058825` | `0.084318` | `0.102929` | **`1.433×`** (`1.339–1.484×`) | **`1.221×`** (`1.186–1.284×`) |
| **Brier** | `0.043710` | `0.081093` | `0.103938` | **`1.855×`** (`1.795–1.918×`) | **`1.282×`** (`1.250–1.339×`) |
| **LogLoss** | `0.108299` | `0.199464` | `0.257782` | **`1.842×`** (`1.782–1.883×`) | **`1.293×`** (`1.258–1.339×`) |
| **F1** | `0.079994` | `0.082877` | `0.069933` | `1.037×` (`0.943–1.086×`) | `0.844×` (`0.811–0.895×`) |
| **F2** | `0.105282` | `0.113545` | `0.094559` | `1.079×` (`0.992–1.128×`) | `0.833×` (`0.801–0.872×`) |

### 11.2 Addressing All 7 Interpretive Questions
1. **How intervals change with block length:** Uncertainty behavior splits sharply into two metric families. Full-distribution / base-rate-sensitive metrics (`ROC-AUC`, `Brier`, `LogLoss`) widen monotonically and strongly from `L = 7` to `L = 28` to `L = 56`. Top-tail / positive-conditioned ratio metrics (`AP`, `F1`, `F2`) widen slightly from `L = 7` to `L = 28` and narrow slightly at `L = 56`.
2. **Are primary 28-day intervals materially wider than 7-day intervals?** **Yes for `ROC-AUC` (`+43%`), `Brier` (`+86%`), and `LogLoss` (`+84%`)**, demonstrating that `7`-day blocks substantially underestimate temporal uncertainty on full-distribution metrics. For `AP` (`+5.7%`), `F1` (`+3.7%`), and `F2` (`+7.9%`), `L = 28` is only modestly wider than `L = 7`.
3. **Does the 56-day sensitivity reveal stronger temporal dependence?** **Yes for `ROC-AUC` (`+22%` over `L = 28`), `Brier` (`+28%`), and `LogLoss` (`+29%`)**, confirming multi-month/seasonal persistence in Manabí's wet/dry precipitation cycle (Jan–May wet vs. Jun–Dec dry). For `AP`, `F1`, and `F2`, `L = 56` narrows (`0.83×–0.90×` of `L = 28`) and shifts bootstrap means slightly downward (e.g., `T11-CNN-M` AP mean `0.130992` vs. observed `0.133344`), reflecting two effects: (a) ratio-metric cancellation when wet-season episodes shift numerator and denominator together, and (b) finite-sample non-circular moving-block boundary under-weighting of the first/last `55` days (`L/T ≈ 3.9%`).
4. **Does the paired `T11-CNN-M − T11-MLP-M` interval support a consistently positive validation difference?** **Descriptively, yes:** across all three block lengths (`L = 28, 7, 56`), both $\Delta\text{AP}$ (`[+0.0073, +0.0320]` at `L = 28`) and $\Delta\text{ROC-AUC}$ (`[+0.0052, +0.0343]` at `L = 28`) remain strictly positive above zero. However, this is a **single-seed (`seed = 42`) validation-period descriptive contrast** — not a formal hypothesis test, not proof of statistical significance, and not a model-selection decision.
5. **Why these intervals do not establish out-of-block geographic generalization:** Global temporal bootstrap resamples time blocks across the **same 157 cells** used during training (`1998–2017`). It measures temporal sampling variability over `2018–2021`, not transfer to geographically held-out spatial blocks (which remain sealed in Protocol C `test_sample_index`).
6. **Why these intervals do not replace the final sealed test evaluation:** All 15 checkpoints were early-stopped and threshold-tuned on this exact `2018–2021` validation period. Resampling validation dates cannot eliminate validation selection optimism or account for post-2021 climate/ENSO regime shifts (`2022–2025` test period).
7. **Why Brier and LogLoss remain difficult to interpret as calibrated event probabilities:** Because all models were trained with `BCEWithLogitsLoss(pos_weight ≈ 19.0)`, raw probabilities are inflated `7×–9×` above the `3.73%` validation prevalence (`mean prob 0.261–0.340`). Even their wide `L = 28` / `L = 56` CIs (`Brier ≈ 0.10–0.23`, `LogLoss ≈ 0.27–0.64`) fluctuate primarily with seasonal swings in false-positive probability mass rather than true probabilistic calibration accuracy.

---

## 12. Validation-Isolation Confirmation

- **Strict validation slicing verified:** `mlp_validation.npz` (`228,278` samples, `8,508` positives), `sample_index.npz` (`split == {'validation'}` only), `1,454` dates `2018-01-08` through `2021-12-31`, `157` cells/day.
- **IMERG history slice:** `imerg_v07_manabi_timeseries.npz` sliced strictly up to `max_hist_date = 2021-12-30`; zero `2022–2025` frames loaded.
- **Zero test access:** `mlp_test.npz`, `test_sample_index`, `test_context_mask`, and test labels/predictions were never opened.
- **Zero project modifications:** Executed entirely in memory with `python -B`; zero files created, modified, or deleted in `D:\manabi-flood-prediction`.

---

## 13. Risk Classification

| Finding | Severity | Rationale |
| :--- | :---: | :--- |
| CNN input-dimension discrepancy (`8ch / 13×13 / log1p` in Task 13J.1C prose vs. actual `(B,14,7,7)` / `(B,7,7,7)` linear-scaled tensors) | **`LOW`** | Resolved as a Task 13J.1C report-writing error only; all code, manifests, and 12 CNN checkpoints conform 100% to approved Task 10D/10F/11 design. |
| Original-batch-size (`512`/`256`) validation reproduction & synthetic weighted-bootstrap equivalence | **`NONE`** | Bit-exact `0.0` diff on `AP`, `ROC-AUC`, `Brier`, and confusion counts across all `15/15` global runs; synthetic equivalence diff $\le 5.55 \times 10^{-17}$. |
| Strong seasonal/multi-week temporal autocorrelation (`L = 28` and `L = 56` widen `ROC-AUC`/`Brier`/`LogLoss` CIs by `1.43×–2.38×` vs. `L = 7`) | **`MEDIUM`** | Confirms that naive i.i.d. or short-block (`7`-day) CIs substantially understate temporal uncertainty; `L = 56` also introduces mild non-circular edge down-weighting on `AP`/`F1`/`F2`. |
| Severe raw probability inflation (`7×–9×` base rate from `pos_weight ≈ 19.0`) | **`MEDIUM`** | Raw `Brier` and `LogLoss` (and their bootstrap CIs) reflect uncalibrated score scaling rather than operational probability reliability. |
| Validation-only scope (no held-out spatial block generalization; no sealed `2022–2025` test data; single-seed paired contrast) | **`MEDIUM`** | Descriptive intervals cannot substitute for sealed test evaluation or multi-seed/Protocol-C generalization evidence. |

No **`CRITICAL`** or **`HIGH`** risks were detected.

---

## 14. Final Verdict

**Verdict: `PASS WITH WARNINGS`**

- **Phase 1 Gate:** Passed — the Task 13J.1C `8-channel / 13×13 / log1p` statement is confirmed as a documentation-only error; all CNN implementations and saved checkpoints match the approved `(B, 14, 7, 7)` / `(B, 7, 7, 7)` specification.
- **Phase 2 & Phase 3:** Passed — all 15 global temporal models reproduced bit-exactly at original evaluation batch sizes (`512`/`256`), and the approved moving-block bootstrap (`L = 28, 7, 56`, `B = 1,000`, `seed = 20261301`, CRN, `0` degenerate replicates) completed in memory with zero disk writes and zero test access.
- **`WITH WARNINGS` Qualification:** Retained due to (1) strong seasonal autocorrelation revealed by `L = 28`/`L = 56` sensitivity (`Brier`/`LogLoss`/`ROC-AUC` widening and mild `L = 56` non-circular edge bias on `AP`), (2) uncalibrated `pos_weight ≈ 19.0` probabilities, and (3) inherent validation-only / single-seed limitations prior to sealed test evaluation.

Stopping here per Task 13J.1D completion conditions without writing files, selecting a final model, running P0 baselines, or starting any subsequent task.
