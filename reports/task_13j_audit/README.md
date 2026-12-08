# Task 13J.1 Audit Reports — Manabí Extreme Rainfall Prediction

This directory preserves the four independent, strictly read-only technical and statistical audits (`Task 13J.1A` through `Task 13J.1D`) conducted on the 23 mandatory P1/P2 experiments from Task 13I prior to any model-selection, configuration-freezing, or test-evaluation step.

## Audit Reports

1. **[TASK_13J_1A_CHECKPOINT_AUDIT.md](TASK_13J_1A_CHECKPOINT_AUDIT.md)** — **Status: `PASS WITH WARNINGS`**  
   Strictly read-only integrity audit of all 46 saved checkpoints (`23` `best.pt` and `23` `last.pt`) loaded on CPU with `weights_only=True`. Verifies file completeness, finite weights and optimizer states, exact tensor shapes and parameter counts against Task 11, SHA-256 uniqueness and `checksums.sha256` alignment (`127 / 127`), best-vs-last epoch consistency, and clean Attempt 2 initialization for `T11-CNN-M`, while documenting `LOW`-severity warnings (`min_delta = 1e-4` gating on two runs, pre-append/pre-step metadata timing in `best.pt`, missing Attempt 1 crash log, and post-training `--report-only` timestamps).

2. **[TASK_13J_1B_HISTORY_METRIC_AUDIT.md](TASK_13J_1B_HISTORY_METRIC_AUDIT.md)** — **Status: `PASS WITH WARNINGS`**  
   Strictly read-only audit of training histories, stored validation metrics, checkpoint-selection rules, and F1-threshold selection across all 23 experiments without loading validation or test arrays. Confirms continuous epoch histories, exact replay of early stopping (`patience = 8`, `min_delta = 1e-4`) and `ReduceLROnPlateau`, and internal consistency of stored confusion counts and cross-file summaries, while flagging a `MEDIUM`-severity divergence between the absolute `min_delta` early-stopping rule and PyTorch's relative `ReduceLROnPlateau` threshold on `T11-MLP-SPAT-B2` and `T11-MLP-STAB-S43`.

3. **[TASK_13J_1C_VALIDATION_INFERENCE_AUDIT.md](TASK_13J_1C_VALIDATION_INFERENCE_AUDIT.md)** — **Status: `PASS WITH WARNINGS`**  
   Independent validation-only forward-pass evaluation of all 23 `best.pt` checkpoints keeping the Global Temporal track (`15` runs) and Spatial Protocol C track (`8` runs, folds `B1`–`B4`) strictly separate. Reproduces stored `AP`, `ROC-AUC`, `Brier`, unweighted `LogLoss`, and thresholded confusion metrics, adds per-cell AP (`0` undefined cells), fixed-threshold `F2` sensitivity, and calibration diagnostics (`7×–9×` probability inflation from `pos_weight ≈ 19.0`), clarifies that Protocol C validation splits evaluate permitted non-holdout cells (`2018–2021`) rather than held-out spatial blocks, and proposes a complete temporal block bootstrap specification for approval.

4. **[TASK_13J_1D_BOOTSTRAP_AND_CNN_AUDIT.md](TASK_13J_1D_BOOTSTRAP_AND_CNN_AUDIT.md)** — **Status: `PASS WITH WARNINGS`**  
   Resolves the Task 13J.1C CNN input-dimension statement as a prose-only documentation error (confirming `(B, 14, 7, 7)` for standard/center CNNs and `(B, 7, 7, 7)` for `no_mask`), reproduces all 15 global temporal checkpoints bit-exactly at original evaluation batch sizes (`512` MLP, `256` CNN), and executes the user-approved moving-block temporal bootstrap (`L = 28` primary; `L = 7` and `L = 56` sensitivity; `B = 1,000` replicates; `seed = 20261301`; whole-day resampling across 157 cells; common random numbers; fixed validation-F1 thresholds; `0` degenerate replicates), including paired `T11-CNN-M − T11-MLP-M` descriptive intervals while keeping Spatial Protocol C unbootstrapped.

## Shared Scope & Limitations

- **Temporal Test Set Remains Sealed:** Across all four audits (`13J.1A`–`13J.1D`), no test datasets (`mlp_test.npz`), test manifest keys (`test_sample_index`, `test_context_mask`), test labels, test predictions, or `2022–2025` IMERG frames were ever accessed or evaluated.
- **No Model Selection or Retraining:** These audits verify integrity, reproducibility, and validation-period uncertainty only; they do not select a final model, declare a winner, run P0 baselines, or recalibrate `pos_weight`-inflated probabilities.
- **Spatial Generalization Deferred:** Spatial Protocol C validation splits (`B1`–`B4`) evaluate permitted non-holdout cells during `2018–2021`; true out-of-block geographic generalization remains unmeasured until the authorized final test evaluation.
