# Task 13J.1B — Training History and Validation Metrics Audit

Read-only. Nothing was created, modified or executed beyond in-memory inspection with the project `.venv` (`python -B`). I loaded only existing JSON files, CPU checkpoint metadata (`weights_only=True`) and the source code. No validation or test arrays, labels or predictions were loaded.

**Scope of "verified":** I checked stored values for internal consistency, and I re-derived quantities from stored confusion counts and from a replay of the scheduler/early-stopping logic over the stored per-epoch AP. I did **not** independently recompute AP, ROC-AUC, Brier or log loss from model predictions.

---

## 1. Executive summary

- **Verified facts:**
  - All 23 experiments have a consistent `result.json`, `history.json`, `best.pt` and `last.pt` (no missing or unexpected records).
  - All 23 runs ended by early stopping (patience counter reached 8). None reached `max_epochs`.
  - Across all 23 runs and every stored epoch there were **no numerical discrepancies** in the following checks:
    - `result.json["epochs"]` equals `history.json["epochs"]` exactly.
    - Epochs are numbered continuously from 1.
    - The `last.pt` history equals `history.json`, and the `best.pt` history equals its prefix `[:best_epoch-1]`.
    - Confusion-matrix totals: TP+FP+TN+FN equals the stored sample count and the Task 10D/10F validation counts, and TP+FN equals the validation positives.
    - Precision, recall, sensitivity, PPV, F1, accuracy and predicted prevalence all re-derive from TP/FP/TN/FN to within 1e-9.
    - `loss_unweighted` equals `log_loss_unweighted`.
    - AP, ROC-AUC, Brier, threshold and F1 are finite and within [0, 1].
    - `lr_start`/`lr_after` match a replay of PyTorch `ReduceLROnPlateau` (max mode, factor 0.5, patience 3, min_lr 1e-5).
    - `is_best`, `checkpoint_saved` and `epochs_without_improvement` match a replay of the `min_delta=1e-4` rule.
    - `pos_weight` equals negatives/positives of the run's own training counts, and fold values match the Task 11 design table.
    - Seeds equal the Task 11 matrix, including 43/44 for the stability runs.
    - The metric fields in `best.pt`, `last.pt`, `result.json`, `matrix_results.json`, `run_status.csv` and the 23 rows of `TASK_13I_REPORT.md` agree.
- **Real findings:**
  - `min_delta` (an absolute 1e-4 threshold) kept a lower-AP checkpoint in two runs.
  - Early stopping and `ReduceLROnPlateau` use different "improvement" rules, so the learning-rate schedule of those same two runs differs from what a single consistent rule would give.
  - Threshold optimality, AP/ROC-AUC/Brier/log-loss values and the validation-only checkpoint/threshold selection cannot be independently verified without validation predictions, which are not stored.
- **Verdict:** **PASS WITH WARNINGS**. No CRITICAL or HIGH findings.

*Correction to my own working process:* my first script run flagged 23 "report row mismatches". That was a column-index bug in my parser. After fixing it, there are 0 mismatches against `TASK_13I_REPORT.md` (AP, ROC-AUC, F1, epochs, best epoch and wall hours).

---

## 2. Experiment inventory

All 23 IDs in `matrix_contract.selected_ids` of `reports/task_13i_training_matrix/matrix_results.json` exist under `reports/task_13i_training_matrix/runs/<id>/`. Each has `best.pt`, `last.pt`, `history.json`, `result.json` and `run.log`. There are no extra run directories. No validation-prediction files (`.npz`/`.npy`) exist anywhere in `runs/`, so stored predictions are unavailable.

| Track | Experiments |
|---|---|
| Global temporal (15) | `T11-MLP-M`, `T11-CNN-M`, `T11-MLP-S`, `T11-MLP-D`, `T11-CNN-S`, `T11-CNN-M-CENTER`, `T11-CNN-M-NOMASK`, `T11-MLP-M-LR3E4`, `T11-MLP-M-LR3E3`, `T11-CNN-M-LR3E4`, `T11-CNN-M-LR3E3`, `T11-MLP-STAB-S43/S44`, `T11-CNN-STAB-S43/S44` |
| Spatial folds, Protocol C (8) | `T11-MLP-SPAT-B1..B4`, `T11-CNN-SPAT-B1..B4` |

The two tracks are kept separate throughout this report.

---

## 3. Training-history consistency

**Verified facts (all 23 runs)**

- **Continuity:** history length is 9–17 epochs and equals `epochs_completed`. Epoch numbers are 1..N with no gaps.
- **Early stopping:** the counter at the last epoch is 8 and `stop_reason = early_stopping_patience`. This matches the approved patience of 8.
- **Configuration:**
  - Optimizer, loss, `gradient_clip_norm=1.0` and the scheduler settings match Task 11 §8.1.
  - `test_used=false` and `resampling=false` in every config.
- **Training counts:** per-epoch training samples equal the Task 10D/10F train counts. Batches equal `ceil(samples/batch_size)`.
- **Epoch timing:** `epoch_seconds = train.seconds + validation.seconds` in every epoch.
- **Learning-rate chain:** the LR at the start of each epoch equals the LR at the end of the previous epoch, and the first epoch equals the configured LR. LR reductions (first at epoch 5–13, depending on the run) are all reproduced exactly by the scheduler replay.
- **Cross-file agreement:**
  - `best_validation_metrics` in `result.json` equals `history[best_epoch-1]["validation"]` exactly (every field).
  - It also equals the metrics stored in both `best.pt` and `last.pt`.
  - The `result.json` values match `matrix_results.json` and `run_status.csv`.

**Not verifiable:** independent training-loss recomputation. The weighted training loss is a running mean of batch losses. I only verified that it is finite and consistent across files.

---

## 4. Checkpoint-selection audit

**Implementation (static review)** — `reports/task_13i_training_matrix/task13i_matrix.py`:

- L1802: `improved = val_ap > best_ap + EARLY_STOPPING_MIN_DELTA` (`min_delta = 1e-4`, absolute). It starts from `best_ap = -inf`, so epoch 1 always counts as improved.
- L1804–1829: `best.pt` is saved only when `improved`. It stores `best_ap` and `best_epoch` of the last accepted epoch.
- L1830–1831: otherwise the counter increments.
- L1832: `scheduler.step(val_ap)` is called with the raw AP.
- L1857: the current epoch is appended to `history` after both the best save (L1812) and the scheduler step. This is why `best.pt` carries `len(history)=best_epoch-1` and a scheduler state from the previous step.
- L1859–1875: `last.pt` is written after every epoch with the full history.
- L1887: early stop when the counter reaches 8.

**Task 11 compliance**

- `task_11_experimental_design.md` §8.1 specifies: early stopping on validation AP, patience 8, `min_delta=1e-4`, checkpoint at best validation AP, `ReduceLROnPlateau` on validation AP with factor 0.5, patience 3, min_lr 1e-5.
- The implementation follows this literally. The checkpoint rule is "best AP accepted under `min_delta`", not "global raw maximum".
- The Task 11 text does not define whether `min_delta` is absolute or relative, nor which improvement rule the scheduler uses.

**Raw maximum vs saved checkpoint (all 23 runs)**

- In 21 of 23 runs the saved epoch is the strict raw AP maximum (gap exactly 0).
- The two exceptions are in §8.

Evidence: `reports/task_13i_training_matrix/runs/<id>/history.json`, `.../best.pt`.

**Impact:** the selected AP is a maximum over epochs of validation AP. It is therefore slightly optimistic for validation-based comparison. This is inherent to the approved design, not a defect.

---

## 5. Threshold-selection audit

**Implementation** — `task13i_matrix.py` L373–411 (`best_f1_threshold`), called from `validation_metrics` L423:

- Candidate thresholds are the unique predicted probabilities (`group_ends`).
- Predictions are `p >= threshold`.
- The selection key is `max(f1, precision, threshold, -abs(threshold-0.5))`.

**Verified facts**

- The code matches the approved rule: F1, then higher precision, then higher threshold (Task 11 D11.3; design §5 steps 3–4). The fourth key (closest to 0.5) is the one listed in the design document as the last tie-break.
- Every history epoch of every run stores a threshold and its TP/FP/TN/FN. All threshold-dependent metrics re-derive from those counts.
- `best_validation_metrics.threshold` is the threshold of the saved epoch and equals the one in `result.json`, `matrix_results.json["best_threshold"]`, `best.pt` and `last.pt`.
- Saved thresholds range 0.643–0.754. None is 0.5 or a fixed value.
- The threshold is computed only on validation logits (`validate_epoch`). `CNNDataset` raises for any split other than train/validation (L703). `TASK_13I_REPORT.md` and `preflight.json` state `test_used=false`. No test information enters threshold selection (static verification).
- F2 sensitivity is not computed in Task 13I. That is acceptable, since D11.3 treats it as a later sensitivity analysis.

**Observations (not defects)**

- The threshold is re-selected every epoch. The value in `best_validation_metrics` belongs to the checkpoint epoch only, not to the epoch with the highest raw F1.
- The threshold is selected and then evaluated on the same validation set, so validation F1, precision and recall are optimistic by construction. That is expected for Task 11's protocol, but it must not be presented as unbiased.
- The threshold can only be reproduced exactly from the saved weights by rerunning inference on validation. That is out of scope here.

**Unverifiable:** that each stored threshold is truly the F1 maximizer on the validation scores. This needs the validation predictions, which are not stored.

---

## 6. Metric implementation audit (static, `task13i_matrix.py` L315–446)

| Metric | Implementation | Verdict vs Task 11 |
|---|---|---|
| Average Precision | L321–345. Probabilities are sorted descending. Ties are grouped using `group_ends` on the sorted scores. AP is the sum of (R_t − R_{t−1}) · P_t over groups. | Matches D11.2/A13: step-wise, tie groups, no trapezoid. Ties are not ordered by sample index; the stable `mergesort` order has no effect because precision and recall are read only at group ends. |
| ROC-AUC | L348–370. Mann–Whitney with average ranks for tied scores. | Consistent and tie-aware. |
| Brier | L420. `mean((p − y)²)` using unweighted `sigmoid(logits)`. | Original probabilities, as required by D11.6. These are not calibrated. |
| Log loss | L417. `F.binary_cross_entropy_with_logits` computed on logits with no `pos_weight`. | Unweighted, as required. Numerically stable. |
| F1, precision, recall, confusion | L424–446 at the selected threshold. Positive class = label 1. | Verified to be consistent with the stored counts (§3). |

**Inferences**

- Ties are grouped on `float64(sigmoid(float32 logit))`. Distinct float32 logits that saturate to the same probability merge into one tie group. This is the intended tie behaviour. It is only material for extreme probabilities, far from the 0.64–0.75 operating thresholds, and it affects AP only marginally.
- Probabilities are pos_weight-trained, so Brier and log loss are not comparable with a calibrated model. Task 11 already states this.
- The metric functions take no labels beyond those passed from the validation loader.

**Unverifiable:** numerical correctness of the AP/AUC/Brier/log-loss values themselves. I reviewed the code but did not run it on predictions. There is no stored reference calculation, and Task 13J.1B excludes loading validation data.

---

## 7. Cross-experiment consistency

- **Common implementation:** all 23 runs use the same `run_single`, so the checkpoint, threshold and early-stopping rules are identical. Validation-metric key sets are identical in every run (one schema).
- **Global temporal runs:** pos_weight is 18.995567 for all 15. The only differences are architecture, LR, input mode and seed.
- **Spatial folds:** pos_weight and counts are fold-specific and match the Task 10F counts and the Task 11 design table (B1 and B2 18.9945, B3 18.9966, B4 18.9954).
- **Seeds:** seed 42 for 21 runs, 43 and 44 for the four STAB runs. Seeds in config, `best.pt` and `last.pt` agree.
- **Early-stopping behaviour:** best epochs vary widely (1 to 9), and many MLPs peak at epoch 1–3. This is a data and optimization observation, not an implementation inconsistency.
- **Summaries vs histories:** no differences. The spatial summary in `matrix_results.json` aggregates the saved-checkpoint APs, which include the two affected runs. It does not concatenate predictions and does not mix the temporal and spatial tracks.
- **Inconsistency found:** early-stopping improvement is absolute (`> best + 1e-4`) while `ReduceLROnPlateau` uses PyTorch defaults (`threshold=1e-4`, `threshold_mode="rel"`, i.e. `> best·(1+1e-4)`). Task 11 does not specify the scheduler threshold. The two criteria disagree on near-tied epochs (§8).

---

## 8. Detailed `min_delta` analysis

| | `T11-MLP-SPAT-B2` (spatial fold B2) | `T11-MLP-STAB-S43` (temporal, seed 43) |
|---|---|---|
| Best raw validation AP observed | 0.132057414805 (epoch 2) | 0.115844501694 (epoch 4) |
| Best AP accepted by the rule | 0.131963982406 (epoch 1) | 0.115819094565 (epoch 2) |
| Raw gap | +9.343e-5 (< 1e-4) | +2.541e-5 (< 1e-4) |
| Epoch stored in `best.pt` | 1 | 2 |
| Weights available | epoch 1 (`best.pt`) and epoch 9 (`last.pt`). Epoch 2 weights are **not** preserved. | epoch 2 (`best.pt`) and epoch 10 (`last.pt`). Epoch 4 weights are **not** preserved. |

The explanation was verified. The `min_delta` replay reproduces the recorded `is_best` and `checkpoint_saved` flags and the counters for all epochs of both runs. No other epoch of either run exceeds the saved AP. In B2, epoch 2 gives `ap − best = 9.343e-5 < 1e-4`, so the rule counts it as "no improvement" and the counter goes to 1. In S43, epoch 4 gives `2.541e-5 < 1e-4`, and the counter goes to 2.

**Which metrics belong to which weights**

- The stored `best_validation_metrics` (AP, ROC-AUC, F1, threshold, Brier, log loss, confusion counts) were computed on the exact weights in `best.pt`. For B2 these are epoch 1: AP 0.131964, ROC-AUC 0.831955, F1 0.221567, threshold 0.754109. For S43 they are epoch 2: AP 0.115819, ROC-AUC 0.815544, F1 0.202073, threshold 0.727521.
- The epoch 2 (B2) and epoch 4 (S43) values exist only in `history.json`. They describe weights that no longer exist and **cannot** be attributed to any available checkpoint.
- Epoch 2 of B2 also has *lower* ROC-AUC (0.830793 vs 0.831955), *lower* F1 (0.219563 vs 0.221567) and a different threshold (0.689872). Epoch 4 of S43 has *lower* ROC-AUC (0.815367 vs 0.815544) and *lower* F1 (0.201306 vs 0.202073). So "higher AP" does not imply better on the other metrics.

**Learning-rate side effect**

The scheduler replay uses a relative 1e-4 threshold, so it did count those later epochs as improvements and reset its patience. The recorded LR reductions happen later than the early-stopping counter alone would suggest:

- `T11-MLP-SPAT-B2`: LR halved at epoch 6 (recorded). With the same absolute rule as early stopping, the reductions would be at epochs 5 and 9.
- `T11-MLP-STAB-S43`: LR halved at epoch 8 (recorded). Under the absolute rule they would be at epochs 6 and 10.
- No other run shows this difference. In the other 21 runs the two rules produce identical LR schedules.

This is a counterfactual from the logic and cannot be tested without retraining. It means the recorded training trajectories of those two runs differ from a fully consistent single-rule design.

**Effect on comparisons (arithmetic only, no ranking decision)**

- **Spatial-fold summary:** using raw maxima instead of saved APs, MLP B2 would be 0.132057 (+9.3e-5) and the MLP mean would rise by about 2.3e-5. The paired CNN−MLP difference at B2 would move from 0.024157 to about 0.024064. The sign and rank order in each fold do not change.
- **Seed stability (MLP-M):** S43 would be 0.115845 instead of 0.115819. The range would grow from 0.000946 to about 0.000972, and the mean by about 8.5e-6.
- **Architecture/LR comparisons:** the reference MLP-M (seed 42) and every other P1/P2 variant are unaffected.
- **Interpretation:** these shifts are well below the seed range, but I make no claim that they are negligible. Reports must state that stored APs are "AP accepted under `min_delta=1e-4`", not the raw maximum.

---

## 9. Missing or unverifiable evidence

- **No stored validation predictions or logits.** AP, ROC-AUC, Brier, log loss, F1-optimal threshold and the confusion counts cannot be independently recomputed in this task. They were checked only for internal consistency and from the source code.
- **Weights of non-saved epochs** (e.g. B2 epoch 2, S43 epoch 4) are not preserved.
- **Task 11 does not specify** the scheduler improvement threshold, nor whether `min_delta` is absolute or relative. Only the implementation defines them.
- **No Git history** exists, so changes to `task13i_matrix.py` after the run cannot be diffed. I statically reviewed the current file only.
- **Seed effect on GPU determinism:** cuDNN is non-deterministic (`deterministic=False`, `benchmark=False`). The exact reproduction of the Task 13G pilot AP is a coincidence worth noting, not a guarantee.

---

## 10. Risk classification

| Level | Finding | Experiment / location | Evidence | Impact |
|---|---|---|---|---|
| CRITICAL | None | — | — | — |
| HIGH | None | — | — | — |
| MEDIUM | Early stopping uses an absolute `min_delta`, the scheduler a relative threshold. This shifts the LR schedule in two runs. | `T11-MLP-SPAT-B2`, `T11-MLP-STAB-S43`, `task13i_matrix.py` L1802 and L1832 | LR reductions at epoch 6 and 8, versus 5 and 9 or 6 and 10 under a single rule | The recorded trajectories of those two runs are not what a single consistent rule would give. Affects interpretation of the spatial fold B2 and seed-43 results. |
| LOW | `min_delta` kept a lower-AP checkpoint | same two runs, `runs/*/best.pt` | gaps 9.34e-5 and 2.54e-5 | Stored APs are not raw maxima. Differences are below the seed range, but must be reported. |
| LOW | Threshold chosen and evaluated on the same validation set | all runs | `validation_metrics` L423 | Validation F1/precision/recall are optimistic, as designed |
| LOW | Max-over-epochs AP selection | all runs | L1802 | Validation AP is slightly optimistic, as designed |
| LOW | Probabilities are pos_weight-biased, so Brier/log loss are not calibrated | all runs | L417–420, D11.6 | Do not interpret as calibrated risk |
| LOW | `best.pt` history and scheduler state are saved before the append and step | all 23 `best.pt` | L1812 vs L1832/L1857 | Matters only if training were resumed from `best.pt` |
| NONE | Arithmetic, schema, epoch continuity, config, seeds, pos_weight, cross-file agreement, threshold rule | all runs | §3, §5 | — |

---

## 11. Final verdict

**PASS WITH WARNINGS**

The recorded histories, validation metrics, selection decisions and thresholds are internally consistent, and the code matches the approved Task 11 design (no test-data path in selection or thresholding). The warnings are the two `min_delta` runs and the mismatched improvement rules used by early stopping and the scheduler. In addition, none of the stored validation numbers has been independently recomputed, because no validation predictions are stored.

I'm stopping here. I did not start Task 13J.1C, modify any file, select a final model or recommend retraining.
