# Task 13J.3B — Candidate Comparison, Evidence Scorecards, and Provisional Shortlist

**Project:** Manabí Extreme Rainfall Prediction (`D:\manabi-flood-prediction`)  
**Protocol Executed:** Approved Task 13J.3A Candidate Comparison Protocol + Task 13J.3A-R Spatial CLIM Prevalence/AP Clarification.  
**Execution Mode:** Strictly validation-only synthesis of existing verified Task 13I, Task 13J.1, and Task 13J.2 artifacts (`python -B`, `0.097 s`). Zero new training, zero new inference, zero new bootstrap, zero modification of previous artifacts, and **zero test-set access** (`2022–2025` temporal test and `B1`–`B4` spatial holdout test blocks remain 100% sealed).  
**Production Decision Status:** **NO FINAL PRODUCTION WINNER DECLARED.** Output is a provisional 3-candidate shortlist for further development review.

---

## 1. Preflight and Source Provenance Summary

- **Source Manifest Verification:** All `7 / 7` Task 13J.2B baseline checksums (`reports/task_13j_baselines/checksums.sha256`) and all `126 / 126` non-bytecode Task 13I checksums (`reports/task_13i_training_matrix/checksums.sha256`) verified with `0` mismatches. All 5 Task 13J.1 audit Markdown files verified present. Full SHA-256 inventory of all `42` source files read is recorded in [source_evidence_register.json](source_evidence_register.json).
- **Bootstrap Provenance Disclosure:** Descriptive moving-block temporal bootstrap summaries (`L = 28` primary; `L = 7, 56` sensitivity; `B = 1,000`; `seed = 20261301`) for the 15 global neural runs are drawn strictly from [TASK_13J_1D_BOOTSTRAP_AND_CNN_AUDIT.md](../task_13j_audit/TASK_13J_1D_BOOTSTRAP_AND_CNN_AUDIT.md). Because the original day-multiplicity matrices and per-replicate arrays were not persisted in Task 13J.1D, no common-draw model-vs-baseline bootstrap CIs exist. Intervals for all 3 P0 baselines (omitted by Option 2 authorization) and for all 4 spatial folds (prohibited for `K = 4` folds) are explicitly marked `N/A — not persisted` / `N/A — prohibited`.

---

## 2. Global Temporal Validation Comparison (`N = 228,278`, `8,508` Positives, `2018-01-08 .. 2021-12-31`, `157` Cells)

Full-precision values and per-row source pointers are archived in [global_temporal_scorecard.csv](global_temporal_scorecard.csv).

| Entity ID | Pool | Seed | Params | AP (Primary) | `L=28` Bootstrap 95% CI | $\Delta\text{AP}$ vs `PERSIST-Q95` | $\Delta\text{AP}$ vs `CLIM` | ROC-AUC | Macro Cell AP | Val-F1 Thr | F1 | F2 (@Thr) | Raw Brier | Raw LogLoss |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `T11-BLN-CLIM` | P0 | det. | 0 | `0.037233` | `N/A — not persisted` | `-0.069045` | `0.000000` | `0.499486` | `0.037270` | `0.049877`† | `0.071862`† | `0.162175`† | `0.036044` | `0.161037` |
| `T11-BLN-PERSIST` | P0 | det. | 0 | `0.104463` | `N/A — not persisted` | `-0.001815` | `+0.067230` | `0.778432` | `0.116477` | `5.450` mm/d | `0.190410` | `0.291301` | `N/A` | `N/A` |
| `T11-BLN-PERSIST-Q95` | P0 | det. | 0 | `0.106278` | `N/A — not persisted` | `0.000000` | `+0.069045` | `0.779516` | `0.116477` | `0.242535` | `0.192697` | `0.300046` | `N/A` | `N/A` |
| **`T11-MLP-M`** | **P1** | 42 | 9,345 | `0.114873` | `[0.088780, 0.143932]` | `+0.008595` | `+0.077640` | `0.814583` | `0.130887` | `0.706057` | `0.201647` | `0.311164` | `0.168023` | `0.484458` |
| **`T11-CNN-M`** | **P1** | 42 | 72,289 | `0.133344` | `[0.102600, 0.169841]` | `+0.027066` | `+0.096111` | `0.835880` | `0.147005` | `0.730101` | `0.218095` | `0.331985` | `0.175823` | `0.513537` |
| **`T11-MLP-S`** | **P2*** | 42 | 2,625 | `0.116212` | `[0.088750, 0.147479]` | `+0.009934` | `+0.078979` | `0.815181` | `0.133484` | `0.708739` | `0.202713` | `0.317952` | `0.168445` | `0.478225` |
| `T11-MLP-D` | P2* | 42 | 25,857 | `0.114598` | `[0.088445, 0.144040]` | `+0.008320` | `+0.077365` | `0.814310` | `0.130283` | `0.715907` | `0.201220` | `0.303633` | `0.167371` | `0.486665` |
| `T11-CNN-S` | P2* | 42 | 43,113 | `0.134794` | `[0.104011, 0.170758]` | `+0.028516` | `+0.097561` | `0.839281` | `0.151131` | `0.715672` | `0.218241` | `0.336871` | `0.171909` | `0.500795` |
| `T11-MLP-M-LR3E4` | P2* | 42 | 9,345 | `0.114380` | `[0.088281, 0.143782]` | `+0.008101` | `+0.077146` | `0.815058` | `0.130151` | `0.715427` | `0.203080` | `0.312439` | `0.162456` | `0.463683` |
| `T11-MLP-M-LR3E3` | P2* | 42 | 9,345 | `0.115541` | `[0.088931, 0.143985]` | `+0.009263` | `+0.078308` | `0.815254` | `0.131691` | `0.710680` | `0.201870` | `0.311549` | `0.168787` | `0.486904` |
| `T11-CNN-M-LR3E4` | P2* | 42 | 72,289 | `0.128021` | `[0.098164, 0.165694]` | `+0.021742` | `+0.090788` | `0.832459` | `0.142591` | `0.707928` | `0.215839` | `0.326121` | `0.155088` | `0.440973` |
| `T11-CNN-M-LR3E3` | P2* | 42 | 72,289 | `0.136782` | `[0.101546, 0.177879]` | `+0.030504` | `+0.099549` | `0.817979` | `0.153513` | `0.714256` | `0.217401` | `0.322478` | `0.146119` | `0.424129` |
| `T11-CNN-M-CENTER` | Diag. | 42 | 72,289 | `0.115502` | `[0.089127, 0.145577]` | `+0.009223` | `+0.078268` | `0.813420` | `0.130525` | `0.704096` | `0.203667` | `0.305664` | `0.155116` | `0.455688` |
| `T11-CNN-M-NOMASK` | Diag. | 42 | 70,273 | `0.131136` | `[0.101877, 0.163868]` | `+0.024857` | `+0.093902` | `0.835888` | `0.145972` | `0.738921` | `0.221399` | `0.322475` | `0.143957` | `0.409242` |
| `T11-MLP-STAB-S43` | Seed | 43 | 9,345 | `0.115819` | `[0.088623, 0.146866]` | `+0.009541` | `+0.078586` | `0.815544` | `0.132163` | `0.727521` | `0.202073` | `0.315764` | `0.166943` | `0.473940` |
| `T11-MLP-STAB-S44` | Seed | 44 | 9,345 | `0.115330` | `[0.088976, 0.144004]` | `+0.009051` | `+0.078097` | `0.814958` | `0.130974` | `0.725338` | `0.201511` | `0.313218` | `0.172515` | `0.494254` |
| `T11-CNN-STAB-S43` | Seed | 43 | 72,289 | `0.129714` | `[0.099729, 0.163182]` | `+0.023435` | `+0.092480` | `0.836090` | `0.143807` | `0.689000` | `0.224723` | `0.336806` | `0.139813` | `0.396037` |
| `T11-CNN-STAB-S44` | Seed | 44 | 72,289 | `0.127257` | `[0.100189, 0.156610]` | `+0.020978` | `+0.090023` | `0.831570` | `0.142877` | `0.753564` | `0.212639` | `0.310262` | `0.148856` | `0.425248` |

*\* P2 candidates carry label `CONDITIONAL — GLOBAL TEMPORAL EVIDENCE ONLY`. † Degenerate all-positive operating point under canonical `best_f1_threshold`. Paired descriptive bootstrap from Task 13J.1D (`T11-CNN-M − T11-MLP-M`, `L = 28`): $\Delta\text{AP}$ mean `+0.018426` (`95% CI [+0.007335, +0.031957]`), $\Delta\text{ROC-AUC}$ mean `+0.019891` (`95% CI [+0.005172, +0.034272]`).*

---

## 3. Spatial Protocol C Comparison (`B1`–`B4`, Buffer 6 — Strictly Separate Track)

> **Mandatory Interpretation Boundary:** Protocol C `validation_sample_index` evaluates permitted non-holdout, non-buffer `train_cell_positions` (`56, 26, 26, 64` cells) during `2018–2021`, **NOT** geographically held-out test blocks (`holdout_cell_positions` remain sealed in `2022–2025` test). No spatial bootstrap CIs or p-values are computed (`K = 4` folds). Full precision and per-fold operating metrics are archived in [spatial_protocol_c_scorecard.csv](spatial_protocol_c_scorecard.csv).

### 3.1 Mandatory CLIM Three-Quantity Reference Table (Verified Task 13J.3A-R)

| Fold | Valid Samples ($N$) | Positives | Actual Validation Prevalence (`pos / N`) | `T11-BLN-CLIM` Pooled AP | `T11-BLN-CLIM` Mean Predicted Score |
| :---: | :---: | :---: | :---: | :---: | :---: |
| `B1` | 81,424 | 2,881 | `0.035383` (`0.035382688151`) | `0.035383` (`0.035382688151`) | `0.050014` (`0.050013702384`) |
| `B2` | 37,804 | 1,413 | `0.037377` (`0.037376997143`) | `0.037377` (`0.037376997143`) | `0.050014` (`0.050013702384`) |
| `B3` | 37,804 | 1,546 | `0.040895` (`0.040895143371`) | `0.040907` (`0.040907355882`) | `0.050008` (`0.050008432236`) |
| `B4` | 93,056 | 3,645 | `0.039170` (`0.039169962173`) | `0.039148` (`0.039147978558`) | `0.050012` (`0.050011561387`) |

### 3.2 Fold-by-Fold AP, 4-Fold Summary, and Paired Differences

| Family / Paired Contrast | `B1` AP | `B2` AP | `B3` AP | `B4` AP | 4-Fold Mean AP | Sample SD (`ddof=1`) | Min | Max | Range | 4-Fold Mean ROC-AUC | Explicit Flags |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `T11-BLN-CLIM` | `0.035383` | `0.037377` | `0.040907` | `0.039148` | `0.038204` | `0.002369` | `0.035383` | `0.040907` | `0.005525` | `0.499966` | 2-group split in B3/B4 |
| `T11-BLN-PERSIST` | `0.110569` | `0.116299` | `0.099492` | `0.103393` | `0.107438` | `0.007479` | `0.099492` | `0.116299` | `0.016806` | `0.779771` | `Brier`/`LogLoss = N/A` |
| `T11-BLN-PERSIST-Q95` | `0.111344` | `0.118374` | `0.100724` | `0.104125` | `0.108642` | `0.007855` | `0.100724` | `0.118374` | `0.017650` | `0.780017` | `Brier`/`LogLoss = N/A` |
| **`MLP-SPAT` (`MLP-M`)** | `0.135043` | `0.131964`* | `0.100918` | `0.110514` | `0.119610` | `0.016562` | `0.100918` | `0.135043` | `0.034125` | `0.813640` | *B2 `min_delta` Ep 1 saved |
| **`CNN-SPAT` (`CNN-M`)** | `0.162257` | `0.156121` | `0.110050` | `0.110092` | `0.134630` | `0.028468` | `0.110050` | `0.162257` | `0.052207` | `0.831409` | High cross-fold SD |
| `CNN-SPAT − MLP-SPAT` ($\Delta\text{AP}$) | `+0.027214` | `+0.024157` | `+0.009132` | **`-0.000422`** | `+0.015020` | `0.012978` | `-0.000422` | `+0.027214` | `0.027636` | `+0.017768` | **NEGATIVE on B4** |
| `MLP-SPAT − PERSIST-Q95` ($\Delta\text{AP}$) | `+0.023699` | `+0.013590` | **`+0.000194`** | `+0.006389` | `+0.010968` | `0.010099` | `+0.000194` | `+0.023699` | `0.023505` | `+0.033623` | **NEAR-ZERO on B3** |
| `CNN-SPAT − PERSIST-Q95` ($\Delta\text{AP}$) | `+0.050913` | `+0.037747` | `+0.009326` | `+0.005968` | `+0.025988` | `0.021893` | `+0.005968` | `+0.050913` | `0.044945` | `+0.051392` | Narrower on B3/B4 |

---

## 4. Seed Stability (`Seeds 42, 43, 44` — Descriptive Only; Seed 42 Fixed Reference)

Full table in [seed_stability_scorecard.csv](seed_stability_scorecard.csv). Three-seed standard deviations are descriptive, not inferential, and do not generalize to single-seed P2 or spatial runs.

| Family | Metric | Seed 42 (Ref) | Seed 43 | Seed 44 | Mean | Sample SD (`ddof=1`) | Min | Max | Range |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **MLP-M** | AP | `0.114873` | `0.115819`* | `0.115330` | `0.115341` | `0.000473` | `0.114873` | `0.115819` | `0.000946` |
| **MLP-M** | ROC-AUC | `0.814583` | `0.815544` | `0.814958` | `0.815029` | `0.000484` | `0.814583` | `0.815544` | `0.000960` |
| **MLP-M** | F1 / F2 | `0.201647` / `0.311164` | `0.202073` / `0.315764` | `0.201511` / `0.313218` | `0.201744` / `0.313382` | `0.000293` / `0.002304` | `0.201511` / `0.311164` | `0.202073` / `0.315764` | `0.000562` / `0.004600` |
| **MLP-M** | Brier / LogLoss | `0.168023` / `0.484458` | `0.166943` / `0.473940` | `0.172515` / `0.494254` | `0.169160` / `0.484217` | `0.002955` / `0.010159` | `0.166943` / `0.473940` | `0.172515` / `0.494254` | `0.005573` / `0.020314` |
| **CNN-M** | AP | `0.133344` | `0.129714` | `0.127257` | `0.130105` | `0.003062` | `0.127257` | `0.133344` | `0.006087` |
| **CNN-M** | ROC-AUC | `0.835880` | `0.836090` | `0.831570` | `0.834513` | `0.002551` | `0.831570` | `0.836090` | `0.004520` |
| **CNN-M** | F1 / F2 | `0.218095` / `0.331985` | `0.224723` / `0.336806` | `0.212639` / `0.310262` | `0.218486` / `0.326351` | `0.006052` / `0.014140` | `0.212639` / `0.310262` | `0.224723` / `0.336806` | `0.012085` / `0.026544` |
| **CNN-M** | Brier / LogLoss | `0.175823` / `0.513537` | `0.139813` / `0.396037` | `0.148856` / `0.425248` | `0.154831` / `0.444941` | `0.018734` / `0.061175` | `0.139813` / `0.396037` | `0.175823` / `0.513537` | `0.036010` / `0.117500` |

*\* `T11-MLP-STAB-S43` retained Epoch 2 (`0.115819`) under `min_delta = 1e-4` (Epoch 4 raw max `0.115845` unsaved).*

---

## 5. Controlled Ablations and Sensitivity Analysis

Full structured contrasts are in [architecture_ablation_scorecard.csv](architecture_ablation_scorecard.csv):
- **Context Ablation (`T11-CNN-M-CENTER` vs. `T11-CNN-M`, diagnostic only):** Zeroing non-center patch cells drops Global AP by **`-0.017842`** (`0.115502` vs. `0.133344`, collapsing to `T11-MLP-M` `0.114873`) and ROC-AUC by `-0.022460`. This supports the hypothesis that the `7 × 7` spatial neighborhood accounts for nearly all of `CNN-M`'s Global AP gain over `MLP-M`.
- **Mask Ablation (`T11-CNN-M-NOMASK` vs. `T11-CNN-M`, diagnostic only):** Removing the 7 mask channels reduces Global AP by `-0.002209` (`0.131136` vs. `0.133344`) while leaving ROC-AUC virtually unchanged (`+0.000008`). Not an eligible candidate because Task 11 `D11.5` mandates the coastal mask channel.
- **Capacity Comparisons (single-seed `42`, fixed LR `1e-3`):**
  - MLP: `MLP-S` (`2,625` params) `0.116212` (`+0.001339` vs. `MLP-M`) $>$ `MLP-M` (`9,345`) `0.114873` $>$ `MLP-D` (`25,857`) `0.114598` (`-0.000275`). Larger tabular capacity did not improve validation AP.
  - CNN: `CNN-S` (`43,113` params) `0.134794` (`+0.001450` AP, `+0.003401` ROC-AUC vs. `CNN-M`) $>$ `CNN-M` (`72,289`) `0.133344`, though within `1×` CNN-M's 3-seed SD (`0.003062`).
- **Learning-Rate Sensitivity (single-seed `42`):**
  - MLP-M: `3e-4` (`-0.000494` AP), `1e-3` (ref `0.114873`), `3e-3` (`+0.000668` AP). Narrow band overall (`0.001161` spread).
  - CNN-M: `3e-4` (`-0.005323` AP), `1e-3` (ref `0.133344`), `3e-3` (`+0.003438` AP, **`-0.017901` ROC-AUC**, `17` epochs, `2,267.7 s` wall time — triggers Gate G2 mandatory review).

---

## 6. Calibration Summary

Raw neural probability outputs exhibit substantially poorer calibration than `T11-BLN-CLIM` (`Brier = 0.036044`, `LogLoss = 0.161037`, mean predicted probability `0.0500` vs. actual validation prevalence `0.0373`), with Global Temporal neural models spanning `Brier = 0.1398–0.1758` and unweighted `LogLoss = 0.3960–0.5135`. The use of `pos_weight ≈ 19.0` may contribute to this behavior, but its causal contribution has not been isolated; the train-to-validation prevalence shift (`5.00% → 3.73%`) and other training characteristics may also contribute. Raw neural outputs must not be interpreted as calibrated real-world event probabilities, while `T11-BLN-PERSIST` and `T11-BLN-PERSIST-Q95` are non-probabilistic ranking scores (`Brier`/`LogLoss = N/A`). Calibration is documented as a shared post-shortlist requirement rather than a candidate-rejection criterion among neural models.

---

## 7. Measured Compute Cost and Operational Complexity

All 23 Task 13I neural runs completed in `4.4905 h` total measured wall time (well below the Task 11 `30.0 h` budget and Task 13 benchmark conservative upper-bound estimate of `15.2385 h` in `reports/task_13_benchmark/benchmark_results.json`). Full measured metrics are in [compute_cost_scorecard.csv](compute_cost_scorecard.csv).

| Entity ID (Global) | Input Tensor | Params | `best.pt` (KB) | Epochs | Wall Time (s) | Sec/Epoch | Train Throughput (`samp/s`) | Val Throughput (`samp/s`) | Peak GPU Alloc / Res (MiB) | Peak RAM (MiB) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `T11-MLP-M` | `(B, 7)` | 9,345 | 118.0 | 9 | `134.96` | `15.00` | `94,001.6` | `134,420.3` | `18.07 / 22.0` | `3,622.2` |
| `T11-MLP-S` | `(B, 7)` | 2,625 | 40.1 | 10 | `153.30` | `15.33` | `90,504.2` | `142,216.1` | `17.65 / 42.0` | `2,296.2` |
| `T11-MLP-D` | `(B, 7)` | 25,857 | 313.7 | 9 | `147.04` | `16.34` | `85,424.8` | `130,205.8` | `18.82 / 44.0` | `1,081.1` |
| `T11-CNN-M` | `(B, 14, 7, 7)` | 72,289 | 874.0 | 11 | `1,457.85` | `132.53` | `10,390.5` | `10,931.3` | `39.47 / 64.0` | `3,619.2` |
| `T11-CNN-S` | `(B, 14, 7, 7)` | 43,113 | 531.5 | 11 | `1,491.80` | `135.62` | `10,170.4` | `10,607.9` | `43.03 / 60.0` | `1,099.1` |
| `T11-CNN-M-LR3E3` | `(B, 14, 7, 7)` | 72,289 | 877.0 | 17 | `2,267.73` | `133.40` | `10,295.1` | `10,898.1` | `39.47 / 64.0` | `634.5` |

- **Operational Complexity Trade-Offs:** MLP operates on a `(B, 7)` tabular vector (`log1p + z-score`), achieving `~9×` higher training throughput and `~12×` higher GPU validation throughput than CNN. CNN operates on `(B, 14, 7, 7)` interleaved precipitation + binary mask patches extracted lazily from the `29 × 21` grid; because CPU patch extraction dominates runtime (`~132–136 s/epoch`), reducing CNN filters (`CNN-S`) cuts parameters by `40.4%` (`43,113` vs `72,289`) without lowering wall time (`1,491.8 s` vs `1,457.9 s`).
- **Unmeasured Costs (Not Invented):** CPU-only inference latency, batch-1 serving latency, API response time, Lambda memory consumption, and cloud serving cost are unmeasured and intentionally omitted.

---

## 8. Candidate Gate Audit (`G1`–`G6`) and Provisional 3-Candidate Shortlist

Complete per-entity gate evaluations are archived in [candidate_gate_audit.csv](candidate_gate_audit.csv) and [candidate_shortlist.json](candidate_shortlist.json).

### Provisional Shortlist (No Final Production Winner Declared)

1. **`T11-MLP-M` — `P1 — SPATIALLY EVALUATED` (Seed 42, `9,345` params)**
   - **Why it advances:** Reference tabular model passing Gate G1 on Global Temporal (`AP = 0.114873`, `+0.008595` over `PERSIST-Q95`, `ROC-AUC = 0.814583`) and on `4 / 4` Spatial Protocol C folds (4-fold mean `AP = 0.119610`), with very tight 3-seed stability (`SD = 0.000473`, range `0.000946`) and low operational complexity (`(B, 7)` input, `135.0 s` training wall time, `118 KB` checkpoint).
   - **Main limitations:** Near-zero margin over `PERSIST-Q95` on fold `B3` (`+0.000194`); raw probabilities uncalibrated; related runs `T11-MLP-SPAT-B2` and `T11-MLP-STAB-S43` experienced `min_delta = 1e-4` gating; Protocol C validation does not test unseen geographic blocks.
2. **`T11-CNN-M` — `P1 — SPATIALLY EVALUATED` (Seed 42, `72,289` params)**
   - **Why it advances:** Reference spatial-context model achieving strong gains over both `PERSIST-Q95` (`+0.027066` Global AP, `+0.025988` 4-fold mean Spatial AP) and `T11-MLP-M` (`+0.018471` Global AP with strictly positive paired `L = 28` descriptive CI `[+0.007335, +0.031957]`; higher AP on `3 / 4` spatial folds and higher ROC-AUC on `4 / 4`), with context ablation (`T11-CNN-M-CENTER`) corroborating spatial neighborhood value.
   - **Main limitations:** Slightly below `MLP-SPAT` on fold `B4` (`-0.000422` AP) with high cross-fold dispersion (`SD = 0.0285`); `6.5×` higher 3-seed AP SD than `MLP-M` (`0.003062`); `~10.8×` higher training wall time (`1,457.9 s`) and more complex `(B, 14, 7, 7)` patch + mask pipeline; missing crash log for Attempt 1 (Attempt 2 verified clean in Task 13J.1A); raw probabilities uncalibrated.
3. **`T11-MLP-S` — `P2 — CONDITIONAL — GLOBAL TEMPORAL EVIDENCE ONLY` (Seed 42, `2,625` params)**
   - **Why it advances (single conditional P2 slot):** Passes Gate G1, Gate G2 (zero warnings: `ROC-AUC = 0.815181 > 0.814583`), and Gate G3 on performance (`+0.001339` AP over `MLP-M` = `+2.83×` `MLP-M` 3-seed SD `0.000473`), while reducing parameters by `71.9%` (`2,625` vs `9,345`) and checkpoint size to `40.1 KB`.
   - **Main limitations:** **Zero Spatial Protocol C (`B1`–`B4`) evaluation** and **single-seed (`42`) only**; total measured wall time (`153.3 s`, 10 epochs) slightly exceeded `MLP-M` (`135.0 s`, 9 epochs); raw probabilities uncalibrated. Cannot be treated as spatially validated without separately authorized `B1`–`B4` evaluation.
   - **Statistical interpretation:** T11-MLP-S passes the approved descriptive G3 screening rule because its observed AP gain exceeds one sample standard deviation of the MLP-M three-seed results. However, this is not inferential evidence of a statistically significant improvement. Its marginal L28 AP interval overlaps with MLP-M's interval, and no paired bootstrap interval for MLP-S versus MLP-M is available. Spatial evaluation and multi-seed stability remain outstanding.

### Notable Non-Shortlisted P2 Candidates (Transparently Documented)
- **`T11-CNN-M-LR3E3`:** Passed G3 performance (`+0.003438 > 0.003062` SD), but triggered **Gate G2 mandatory review** (`ROC-AUC = 0.817979`, `-0.017901` below `CNN-M`), incurred `+55.6%` training wall time (`2,267.7 s`, 17 epochs), and lacks spatial and multi-seed evidence.
- **`T11-CNN-S`:** Strong efficiency-adjacent runner-up (`+0.001450` AP, `+0.003401` ROC-AUC, `40.4%` fewer parameters than `CNN-M`), but missed literal Gate G3 on both performance (`<= 0.003062` SD) and measured wall-time cost (`1,491.8 s > 1,457.9 s`).
- **`T11-MLP-M-LR3E3`:** Passed G3 performance (`+0.000668 > 0.000473` SD) without G2 warnings, but is dominated by `T11-MLP-S` on Global AP, F1, F2, macro cell AP, and parameter count.

---

## 9. Shared Risks, Limitations, and Deliverables

- **Shared Risks (`G6`):** Unpersisted Task 13J.1D bootstrap matrices (no common-draw model-vs-baseline CIs); no bootstrap CIs for baselines or 4 spatial folds; Protocol C validation does not prove unseen geographic generalization; in-sample validation-F1 threshold optimism; uncalibrated raw neural probabilities; `min_delta = 1e-4` gating on `T11-MLP-SPAT-B2` / `T11-MLP-STAB-S43`; missing Attempt 1 crash log for `T11-CNN-M`; and sealed temporal/spatial test splits.
- **Deliverables (`reports/task_13j_comparison/`):** [TASK_13J_3B_CANDIDATE_COMPARISON_REPORT.md](TASK_13J_3B_CANDIDATE_COMPARISON_REPORT.md), [build_comparison.py](build_comparison.py), [global_temporal_scorecard.csv](global_temporal_scorecard.csv), [spatial_protocol_c_scorecard.csv](spatial_protocol_c_scorecard.csv), [seed_stability_scorecard.csv](seed_stability_scorecard.csv), [architecture_ablation_scorecard.csv](architecture_ablation_scorecard.csv), [compute_cost_scorecard.csv](compute_cost_scorecard.csv), [candidate_gate_audit.csv](candidate_gate_audit.csv), [candidate_shortlist.json](candidate_shortlist.json), [source_evidence_register.json](source_evidence_register.json), [execution_audit.json](execution_audit.json), and [checksums.sha256](checksums.sha256).
