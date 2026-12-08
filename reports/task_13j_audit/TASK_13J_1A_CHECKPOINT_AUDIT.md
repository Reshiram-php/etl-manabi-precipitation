# Task 13J.1A — Read-Only Checkpoint Integrity Audit Report

**Project:** `D:\manabi-flood-prediction` (Manabí Extreme Rainfall Prediction)  
**Scope:** Strictly read-only integrity audit of all Task 13I model checkpoints (`reports/task_13i_training_matrix/runs/*/best.pt` and `last.pt`) and cross-referencing against Task 11 / Task 13I records.  
**Execution constraints verified:** Zero files created, edited, moved, or deleted; Python executed with `-B` (no bytecode writes); checkpoints loaded on CPU using `torch.load(..., map_location="cpu", weights_only=True)`; zero validation or test datasets, labels, predictions, or indices accessed.

---

## 1. Executive Summary

- **Verified facts:**
  - All **23** mandatory P1/P2 Task 13I experiment directories exist and contain both expected checkpoint files (**46 / 46** checkpoints: `23` `best.pt` + `23` `last.pt`; zero missing files).
  - All **46** checkpoints loaded cleanly on CPU with `weights_only=True`, contain **100% finite** model and optimizer tensors, have **46 unique file SHA-256 hashes** and **46 unique raw weight-tensor hashes**, and match every SHA-256 entry in [checksums.sha256](file:///D:/manabi-flood-prediction/reports/task_13i_training_matrix/checksums.sha256) (`127 / 127` entries verified, `0` missing, `0` mismatches, `0` untracked files).
  - Every checkpoint's tensor keys, shapes, dtypes, trainable parameter counts, AdamW optimizer step counts, and CNN BatchNorm `num_batches_tracked` counters match the declared Task 11 / Task 13I architecture and training epoch exactly.
  - For `T11-CNN-M`, surviving checkpoints ([best.pt](file:///D:/manabi-flood-prediction/reports/task_13i_training_matrix/runs/T11-CNN-M/best.pt) and [last.pt](file:///D:/manabi-flood-prediction/reports/task_13i_training_matrix/runs/T11-CNN-M/last.pt)) belong exclusively to Attempt 2 (`started_utc = 2026-12-07T03:01:47.757312+00:00`, `resumed = false`, exact step counts `13,428` at Epoch 3 and `49,236` at Epoch 11), proving a clean initialization without accidental resumption.
- **Warnings / limitations (no CRITICAL or HIGH defects):**
  - The root cause of `T11-CNN-M` Attempt 1's termination is **missing evidence** (no error/signal was logged between `02:47:35 UTC` and `03:01:46 UTC`).
  - Due to `min_delta = 1e-4` gating checkpoint saves in [task13i_matrix.py](file:///D:/manabi-flood-prediction/reports/task_13i_training_matrix/task13i_matrix.py#L1802), two runs (`T11-MLP-SPAT-B2` and `T11-MLP-STAB-S43`) have a later epoch in `history.json` with a slightly higher raw validation AP (`+9.34e-5` and `+2.54e-5`) that was not saved to `best.pt`.
  - Across all 23 `best.pt` files, embedded `history` has length `best_epoch - 1` and `scheduler_state_dict` is saved one step prior to `scheduler.step(val_ap)` (harmless for inference; relevant only if someone attempted to resume training from `best.pt` instead of `last.pt`).
  - Independent recomputation of validation AP from `best.pt` weights is **unverifiable** within Task 13J.1A because validation data access is prohibited.
- **Final Verdict:** **`PASS WITH WARNINGS`** (all warnings classified as **LOW**).

---

## 2. Checkpoint Inventory

All 23 mandatory experiments listed in [matrix_results.json](file:///D:/manabi-flood-prediction/reports/task_13i_training_matrix/matrix_results.json) (`selected_ids`) and [task_11_experiment_matrix.csv](file:///D:/manabi-flood-prediction/reports/task_11_experiment_matrix.csv) have both `best.pt` and `last.pt` present under `reports/task_13i_training_matrix/runs/<run_id>/`. Zero files are missing.

| Experiment ID | Family | Variant (`input_mode`) | Scope | Fold | `best.pt` Size (B) | `best.pt` Modified (UTC) | `last.pt` Size (B) | `last.pt` Modified (UTC) |
|---|---|---|---|---|---:|---|---:|---|
| `T11-MLP-M` | MLP | `mlp_m` (`normal`) | global | — | 120,846 | `2026-12-07T02:45:41Z` | 125,710 | `2026-12-07T02:47:34Z` |
| `T11-CNN-M` | CNN | `cnn_m` (`normal`) | global | — | 895,011 | `2026-12-07T03:08:24Z` | 899,491 | `2026-12-07T03:26:05Z` |
| `T11-MLP-SPAT-B1` | MLP | `mlp_m` (`normal`) | fold | `B1` | 123,726 | `2026-12-07T03:26:50Z` | 128,206 | `2026-12-07T03:27:32Z` |
| `T11-MLP-SPAT-B2` | MLP | `mlp_m` (`normal`) | fold | `B2` | 120,846 | `2026-12-07T03:27:48Z` | 125,646 | `2026-12-07T03:28:08Z` |
| `T11-MLP-SPAT-B3` | MLP | `mlp_m` (`normal`) | fold | `B3` | 122,190 | `2026-12-07T03:28:29Z` | 126,606 | `2026-12-07T03:28:49Z` |
| `T11-MLP-SPAT-B4` | MLP | `mlp_m` (`normal`) | fold | `B4` | 121,742 | `2026-12-07T03:29:16Z` | 126,222 | `2026-12-07T03:30:03Z` |
| `T11-CNN-SPAT-B1` | CNN | `cnn_m` (`normal`) | fold | `B1` | 894,499 | `2026-12-07T03:32:28Z` | 898,979 | `2026-12-07T03:42:03Z` |
| `T11-CNN-SPAT-B2` | CNN | `cnn_m` (`normal`) | fold | `B2` | 895,523 | `2026-12-07T03:44:15Z` | 899,875 | `2026-12-07T03:48:08Z` |
| `T11-CNN-SPAT-B3` | CNN | `cnn_m` (`normal`) | fold | `B3` | 895,011 | `2026-12-07T03:49:48Z` | 899,427 | `2026-12-07T03:53:42Z` |
| `T11-CNN-SPAT-B4` | CNN | `cnn_m` (`normal`) | fold | `B4` | 893,667 | `2026-12-07T03:55:08Z` | 898,467 | `2026-12-07T04:04:40Z` |
| `T11-MLP-S` | MLP | `mlp_s` (`normal`) | global | — | 41,102 | `2026-12-07T04:05:17Z` | 45,582 | `2026-12-07T04:07:14Z` |
| `T11-MLP-D` | MLP | `mlp_d` (`normal`) | global | — | 321,270 | `2026-12-07T04:07:39Z` | 326,134 | `2026-12-07T04:09:42Z` |
| `T11-CNN-S` | CNN | `cnn_s` (`normal`) | global | — | 544,227 | `2026-12-07T04:16:44Z` | 548,707 | `2026-12-07T04:34:35Z` |
| `T11-CNN-M-CENTER` | CNN | `cnn_m` (`center`) | global | — | 895,011 | `2026-12-07T04:41:49Z` | 899,491 | `2026-12-07T05:00:32Z` |
| `T11-CNN-M-NOMASK` | CNN | `cnn_m` (`no_mask`) | global | — | 870,819 | `2026-12-07T05:06:49Z` | 875,299 | `2026-12-07T05:23:33Z` |
| `T11-MLP-M-LR3E4` | MLP | `mlp_m` (`normal`) | global | — | 122,254 | `2026-12-07T05:24:38Z` | 126,734 | `2026-12-07T05:26:31Z` |
| `T11-MLP-M-LR3E3` | MLP | `mlp_m` (`normal`) | global | — | 120,846 | `2026-12-07T05:26:54Z` | 125,710 | `2026-12-07T05:28:47Z` |
| `T11-CNN-M-LR3E4` | CNN | `cnn_m` (`normal`) | global | — | 894,563 | `2026-12-07T05:33:35Z` | 898,979 | `2026-12-07T05:51:22Z` |
| `T11-CNN-M-LR3E3` | CNN | `cnn_m` (`normal`) | global | — | 898,019 | `2026-12-07T06:11:28Z` | 902,499 | `2026-12-07T06:29:11Z` |
| `T11-MLP-STAB-S43` | MLP | `mlp_m` (`normal`) | global | — | 121,742 | `2026-12-07T06:29:47Z` | 126,222 | `2026-12-07T06:31:40Z` |
| `T11-MLP-STAB-S44` | MLP | `mlp_m` (`normal`) | global | — | 121,742 | `2026-12-07T06:32:16Z` | 126,222 | `2026-12-07T06:34:07Z` |
| `T11-CNN-STAB-S43` | CNN | `cnn_m` (`normal`) | global | — | 895,011 | `2026-12-07T06:40:58Z` | 899,491 | `2026-12-07T06:58:31Z` |
| `T11-CNN-STAB-S44` | CNN | `cnn_m` (`normal`) | global | — | 896,547 | `2026-12-07T07:11:54Z` | 900,963 | `2026-12-07T07:29:24Z` |

---

## 3. Integrity Results

**Verified facts across all 46 checkpoints:**
- **Readability & safe deserialization:** `46 / 46` files loaded cleanly on CPU via `torch.load(path, map_location="cpu", weights_only=True)` with zero errors and no arbitrary object deserialization.
- **Uniform checkpoint schema:** Every checkpoint contains the exact 15-key top-level dictionary: `best_ap`, `best_epoch`, `best_validation_metrics`, `elapsed_seconds`, `epoch`, `epochs_without_improvement`, `first_batch_seconds`, `history`, `model_state_dict`, `optimizer_state_dict`, `run_id`, `scheduler_state_dict`, `spec`, `started_utc`, `task`.
- **Tensor finiteness:** `100%` of tensors in `model_state_dict` (weights, biases, and BatchNorm running statistics) and `optimizer_state_dict` (AdamW `exp_avg`, `exp_avg_sq`, `step`) are finite (`0` NaN, `0` Inf across all 46 files).
- **Missing or unexpected tensors:** `0` missing keys and `0` unexpected keys across all 46 `model_state_dict` dictionaries.
- **Step & batch tracking integrity:** Across all 46 checkpoints, AdamW `step` counters (and, for all 24 CNN checkpoints, all three `BatchNorm2d.num_batches_tracked` counters) equal `epoch * ceil(train_samples / batch_size)` exactly.
- **SHA-256 uniqueness & manifest verification:**
  - All 46 computed SHA-256 file hashes are **distinct** (`0` duplicate file hashes).
  - All 46 raw `model_state_dict` byte-level hashes are **distinct** (`0` duplicate model weight states across runs or between any `best.pt`/`last.pt` pair).
  - All 46 file SHA-256 hashes match [checksums.sha256](file:///D:/manabi-flood-prediction/reports/task_13i_training_matrix/checksums.sha256), [matrix_results.json](file:///D:/manabi-flood-prediction/reports/task_13i_training_matrix/matrix_results.json), [resource_runtime_summary.json](file:///D:/manabi-flood-prediction/reports/task_13i_training_matrix/resource_runtime_summary.json), and each run's `result.json`.

---

## 4. Architecture Consistency Results

All 46 checkpoints were verified tensor-by-tensor (exact key names, shapes, dtypes, and trainable vs. non-trainable buffer element counts) against [task_11_experimental_design.md](file:///D:/manabi-flood-prediction/reports/task_11_experimental_design.md) (Section 7), [task_11_experiment_matrix.csv](file:///D:/manabi-flood-prediction/reports/task_11_experiment_matrix.csv), and `spec` inside each checkpoint:

| Variant | Experiments (Count) | Input Dim | Tensor Count | Trainable Params | BN Buffers | Verified Tensor Shapes & Dtypes |
|---|---|---|---:|---:|---:|---|
| `MLP-S` (`[64, 32]`) | `T11-MLP-S` (1) | `7` | 6 | `2,625` | `0` | `net.0` `[64,7]/[64]`, `net.3` `[32,64]/[32]`, `net.6` `[1,32]/[1]` (all `float32`) |
| `MLP-M` (`[128, 64]`) | `T11-MLP-M`, `SPAT-B1..B4`, `LR3E4`, `LR3E3`, `STAB-S43/S44` (9) | `7` | 6 | `9,345` | `0` | `net.0` `[128,7]/[128]`, `net.3` `[64,128]/[64]`, `net.6` `[1,64]/[1]` (all `float32`) |
| `MLP-D` (`[128, 128, 64]`) | `T11-MLP-D` (1) | `7` | 8 | `25,857` | `0` | `net.0` `[128,7]/[128]`, `net.3` `[128,128]/[128]`, `net.6` `[64,128]/[64]`, `net.9` `[1,64]/[1]` (all `float32`) |
| `CNN-S` (`[24, 48, 48]`) | `T11-CNN-S` (1) | `14×7×7` | 27 | `43,113` | `243` | `encoder.0` `[24,14,3,3]`, `encoder.3` `[48,24,3,3]`, `encoder.6` `[48,48,3,3]`, 3×BN (`float32` + `int64` `num_batches_tracked`), `center_projection.0` `[48,48]`, `head.0` `[64,96]`, `head.3` `[1,64]` |
| `CNN-M` (`[32, 64, 64]`) | `T11-CNN-M`, `SPAT-B1..B4`, `LR3E4`, `LR3E3`, `STAB-S43/S44` (9) | `14×7×7` | 27 | `72,289` | `323` | `encoder.0` `[32,14,3,3]`, `encoder.3` `[64,32,3,3]`, `encoder.6` `[64,64,3,3]`, 3×BN, `center_projection.0` `[64,64]`, `head.0` `[64,128]`, `head.3` `[1,64]` |
| `CNN-M-CENTER` (`[32, 64, 64]`) | `T11-CNN-M-CENTER` (1) | `14×7×7` | 27 | `72,289` | `323` | Identical tensor schema to `CNN-M`; `spec["input_mode"] == "center"` verified in both `.pt` files; raw weights differ from `T11-CNN-M` |
| `CNN-M-NOMASK` (`[32, 64, 64]`) | `T11-CNN-M-NOMASK` (1) | `7×7×7` | 27 | `70,273` | `323` | `encoder.0.weight` verified `[32,7,3,3]` (7 precipitation channels only); all downstream layers identical to `CNN-M`; `spec["input_mode"] == "no_mask"` |

**Nuances verified in code ([task13i_matrix.py](file:///D:/manabi-flood-prediction/reports/task_13i_training_matrix/task13i_matrix.py#L183-L227)):**
- `MLPModel` places `Dropout(0.2)` after every hidden layer (`net.{0,3,6}` / `net.{0,3,6,9}` index offsets confirm `Linear → ReLU → Dropout` per hidden block). This matches [task_11_experimental_design.md](file:///D:/manabi-flood-prediction/reports/task_11_experimental_design.md#L209) (*"Dropout antes de la capa de salida y, opcionalmente, entre capas ocultas"*), though [task_11_experiment_matrix.csv](file:///D:/manabi-flood-prediction/reports/task_11_experiment_matrix.csv#L5) uses a shorter note (*"dropout before output"*).
- `CNNModel.head.0` is coded as `nn.Linear(second + third, 64)` rather than `nn.Linear(2 * third, 64)`. Because `second == third` for every Task 13I CNN variant (`[24,48,48]` and `[32,64,64]`), all saved checkpoints have the exact intended shape (`[64, 96]` and `[64, 128]`).
- For `T11-CNN-M-CENTER`, identical tensor structure to `T11-CNN-M` is expected because center-only zeroing occurs in `CNNDataset.__getitem__` rather than in model layers; whether non-center inputs were actually zeroed during training is verified by code inspection ([task13i_matrix.py](file:///D:/manabi-flood-prediction/reports/task_13i_training_matrix/task13i_matrix.py#L810-L815)) and `spec["input_mode"] == "center"`, not provable from weights alone.

---

## 5. Best-versus-Last Comparison

**Verified facts across all 23 pairs:**
- **Architecture & weight divergence:** Every `best.pt` / `last.pt` pair has identical tensor keys, shapes, and dtypes, and distinct weight tensors (`0` identical pairs, consistent with `best_epoch < epochs_completed` for all 23 early-stopped runs).
- **Epoch alignment:**
  - In all 23 runs, `best.pt["epoch"] == best.pt["best_epoch"] == last.pt["best_epoch"] == result.json["summary"]["best_epoch"]`, with `best.pt["epochs_without_improvement"] == 0`.
  - In all 23 runs, `last.pt["epoch"] == result.json["summary"]["epochs_completed"] == len(history.json["epochs"]) == best_epoch + 8`, with `last.pt["epochs_without_improvement"] == 8`.
  - In all 23 runs, `best.pt["best_ap"] == last.pt["best_ap"] == result.json["summary"]["best_validation_ap"] == history.json["epochs"][best_epoch - 1]["validation"]["average_precision"]`, and `best.pt["best_validation_metrics"] == result.json["summary"]["best_validation_metrics"]`.
- **Metadata timing quirk in `best.pt` (all 23 runs):**
  - `len(best.pt["history"]) == best_epoch - 1` (while `len(last.pt["history"]) == epochs_completed`), and `best.pt["scheduler_state_dict"]["last_epoch"] == best_epoch - 1`.
  - Verified cause in [task13i_matrix.py](file:///D:/manabi-flood-prediction/reports/task_13i_training_matrix/task13i_matrix.py#L1812-L1857): `save_checkpoint(best_path, ...)` executes *before* `scheduler.step(val_ap)` (line 1832) and *before* `history.append(epoch_payload)` (line 1857). `model_state_dict`, `optimizer_state_dict`, `epoch`, `best_epoch`, `best_ap`, and `best_validation_metrics` are all from `best_epoch` itself.
- **`min_delta = 1e-4` effect on recorded best epoch (2 runs):**
  - `T11-MLP-SPAT-B2` ([history.json](file:///D:/manabi-flood-prediction/reports/task_13i_training_matrix/runs/T11-MLP-SPAT-B2/history.json)): `best.pt` stores **Epoch 1** (`AP = 0.131964`), whereas **Epoch 2** recorded `AP = 0.132057` (`+9.34e-5 <= 1e-4`, not saved).
  - `T11-MLP-STAB-S43` ([history.json](file:///D:/manabi-flood-prediction/reports/task_13i_training_matrix/runs/T11-MLP-STAB-S43/history.json)): `best.pt` stores **Epoch 2** (`AP = 0.115819`), whereas **Epoch 4** recorded `AP = 0.115845` (`+2.54e-5 <= 1e-4`, not saved).
  - In the remaining **21 / 23** runs, `best.pt` corresponds to the strictly highest observed validation AP in `history.json`.

---

## 6. Special Audit: `T11-CNN-M` (Two Attempts)

Evidence inspected: [execution.log](file:///D:/manabi-flood-prediction/reports/task_13i_training_matrix/execution.log#L13-L28), [runs/T11-CNN-M/run.log](file:///D:/manabi-flood-prediction/reports/task_13i_training_matrix/runs/T11-CNN-M/run.log), [launcher_stdout.log](file:///D:/manabi-flood-prediction/reports/task_13i_training_matrix/launcher_stdout.log#L1-L14), [launcher_stderr.log](file:///D:/manabi-flood-prediction/reports/task_13i_training_matrix/launcher_stderr.log), [preflight.json](file:///D:/manabi-flood-prediction/reports/task_13i_training_matrix/preflight.json), [matrix_state.json](file:///D:/manabi-flood-prediction/reports/task_13i_training_matrix/matrix_state.json#L23-L37), [runs/T11-CNN-M/result.json](file:///D:/manabi-flood-prediction/reports/task_13i_training_matrix/runs/T11-CNN-M/result.json), [runs/T11-CNN-M/best.pt](file:///D:/manabi-flood-prediction/reports/task_13i_training_matrix/runs/T11-CNN-M/best.pt), and [runs/T11-CNN-M/last.pt](file:///D:/manabi-flood-prediction/reports/task_13i_training_matrix/runs/T11-CNN-M/last.pt).

- **Why the first attempt stopped:** **Missing evidence / unverifiable.** [execution.log](file:///D:/manabi-flood-prediction/reports/task_13i_training_matrix/execution.log#L13-L14) and [runs/T11-CNN-M/run.log](file:///D:/manabi-flood-prediction/reports/task_13i_training_matrix/runs/T11-CNN-M/run.log#L1-L2) record `prepare run` at `2026-12-07T02:47:35.222643+00:00` and `start epoch=1` at `02:47:35.402268+00:00`, followed by silence until `03:01:46.129455+00:00`. No exception, traceback, OOM error, or exit code was logged, and `launcher_stderr.log` (`0` bytes, modified `03:01:33 UTC`) belongs to the second launcher invocation.
- **Whether Attempt 1 produced a usable checkpoint:** **Verified fact (no):** Attempt 1 never logged Epoch 1 completion (and `save_checkpoint` only writes `best.pt`/`last.pt` after Epoch 1 finishes). When Attempt 2 started at `03:01:47 UTC`, it logged `start epoch=1` rather than `resume from epoch=...`, confirming no `last.pt` existed on disk.
- **Whether Attempt 2 started cleanly vs. accidentally resumed:** **Verified fact (clean initialization, no resume):**
  - `result.json` records `resumed: false` and `started_utc: 2026-12-07T03:01:47.757312+00:00`.
  - Both `best.pt` (`mtime 03:08:24.589 UTC`, `elapsed_seconds = 396.82 s`) and `last.pt` (`mtime 03:26:05.612 UTC`, `elapsed_seconds = 1457.84 s`) record `started_utc = 2026-12-07T03:01:47.757312+00:00` and `first_batch_seconds = 6.286 s`.
  - Exact optimizer step counts and BatchNorm `num_batches_tracked` in `best.pt` (`13,428 = 3 × 4,476`) and `last.pt` (`49,236 = 11 × 4,476`) prove zero leaked gradient steps from Attempt 1.
- **Seed & configuration match vs. Task 11:** **Verified fact (exact match):** `seed = 42`, `filters = [32, 64, 64]`, `72,289` trainable parameters, `lr = 1e-3`, `weight_decay = 1e-4`, `dropout = 0.2`, `batch_size = 256`, `max_epochs = 40`, `pos_weight = 18.99556734494433` match [task_11_experiment_matrix.csv](file:///D:/manabi-flood-prediction/reports/task_11_experiment_matrix.csv#L10).
- **Best epoch & validation AP consistency:** **Verified fact (exact match):** `best.pt` (`epoch = 3`, `best_epoch = 3`, `best_ap = 0.1333440706451846`, SHA-256 `112ed8c1...`) matches `last.pt`, `result.json`, `history.json`, `matrix_results.json`, `matrix_state.json`, `run_status.csv`, `resource_runtime_summary.json`, and `TASK_13I_REPORT.md` (and also matches Task 13G Pilot [task_13g_cnn_m_pilot_report.md](file:///D:/manabi-flood-prediction/reports/task_13g_cnn_m_pilot/task_13g_cnn_m_pilot_report.md#L11-L12) to 16 decimal places).

---

## 7. Cross-Reference Inconsistencies

Comparison across `matrix_results.json`, `matrix_state.json`, `run_status.csv`, `run_status.json`, `resource_runtime_summary.json`, `TASK_13I_REPORT.md`, all 23 `result.json` / `history.json` files, execution logs, and `checksums.sha256` found **zero numerical or hash discrepancies** (`0` mismatches in `best_epoch`, `best_validation_ap`, `size_bytes`, or `sha256`).

Four non-numerical traceability/operational discrepancies were observed:

1. **Log-scope divergence (`execution.log` vs. `launcher_stdout.log` vs. `runs/T11-CNN-M/run.log`):**
   - [runs/T11-CNN-M/run.log](file:///D:/manabi-flood-prediction/reports/task_13i_training_matrix/runs/T11-CNN-M/run.log#L1-L2) retains 2 prepended Attempt 1 lines (`02:47:35 UTC`) due to append-mode logging, while all other artifacts in `runs/T11-CNN-M/` reflect Attempt 2 only.
   - [launcher_stdout.log](file:///D:/manabi-flood-prediction/reports/task_13i_training_matrix/launcher_stdout.log) starts at `03:01:46 UTC` (second launch), omitting `T11-MLP-M` and `T11-CNN-M` Attempt 1, whereas [execution.log](file:///D:/manabi-flood-prediction/reports/task_13i_training_matrix/execution.log) preserves the complete run sequence.
2. **Post-training `--report-only` timestamp offset:**
   - All 46 checkpoints and [matrix_state.json](file:///D:/manabi-flood-prediction/reports/task_13i_training_matrix/matrix_state.json) finished by `2026-12-07T07:29:25Z` (and `execution.log` at `07:29:27Z`), whereas [task13i_matrix.py](file:///D:/manabi-flood-prediction/reports/task_13i_training_matrix/task13i_matrix.py) has modification timestamp `07:37:36Z` and summary outputs (`matrix_results.json`, `resource_runtime_summary.json`, `TASK_13I_REPORT.md`, `run_status.csv`, `run_status.json`, `checksums.sha256`) were regenerated at `07:37:43Z`. **Verified fact:** regenerated summaries match the original pre-`07:29:25Z` checkpoints and `result.json` files exactly. **Inference:** `--report-only` was run to refresh reports and `checksums.sha256` after logs closed (since `execute_matrix` calls `write_checksums()` before its final `append_log`).
3. **Volatile bytecode in `checksums.sha256`:**
   - [checksums.sha256](file:///D:/manabi-flood-prediction/reports/task_13i_training_matrix/checksums.sha256#L1) hashes `reports/task_13i_training_matrix/__pycache__/task13i_matrix.cpython-311.pyc`. While currently matching, any future import of `task13i_matrix.py` without `-B` will recompile bytecode and invalidate that checksum entry.
4. **Embedded `best.pt` `history`/`scheduler_state_dict` offset:**
   - Documented in Section 5 (`len(history) == best_epoch - 1` and pre-step scheduler state in all 23 `best.pt` files).

---

## 8. Missing or Unverifiable Evidence

- **Missing evidence:**
  - Root cause / exit status / stderr output for `T11-CNN-M` Attempt 1 (`02:47:35 UTC` – `03:01:46 UTC`).
  - Git commit history or diff for the `07:37:36 UTC` edit to `task13i_matrix.py` (no `.git` repository exists in `D:\manabi-flood-prediction`).
- **Unverifiable claims (strictly out of scope for Task 13J.1A):**
  - Independent recomputation of validation AP, ROC-AUC, Brier, log loss, or F1 directly from `best.pt` forward passes (prohibited by Task 13J.1A because validation datasets may not be loaded).
  - Empirical runtime proof from weights alone that `T11-CNN-M-CENTER` received zeroed non-center patches (verified only via `spec["input_mode"] == "center"`, distinct weight hash, and static inspection of `task13i_matrix.py`).

---

## 9. Risk Classification

| Finding | Severity | Affected Artifacts |
|---|---|---|
| Missing root-cause log for `T11-CNN-M` Attempt 1 termination (Attempt 2 verified clean) | **LOW** | `runs/T11-CNN-M/run.log`, `execution.log`, `launcher_stderr.log` |
| `min_delta = 1e-4` prevented saving slightly higher raw validation AP epochs (`+9.34e-5`, `+2.54e-5`) | **LOW** | `runs/T11-MLP-SPAT-B2/best.pt`, `runs/T11-MLP-STAB-S43/best.pt` |
| `best.pt` saves `history` pre-append (`len = best_epoch - 1`) and `scheduler_state_dict` pre-step | **LOW** | All 23 `runs/*/best.pt` (affects resuming from `best.pt` only, not inference) |
| Post-training `07:37:36Z` edit to `task13i_matrix.py` without Git diff; volatile `.pyc` in `checksums.sha256` | **LOW** | `task13i_matrix.py`, `checksums.sha256`, `__pycache__/*.pyc` |
| No CRITICAL, HIGH, or MEDIUM checkpoint integrity defects detected | **NONE** | All 46 checkpoints (`best.pt` and `last.pt`) |

---

## 10. Final Verdict

**`PASS WITH WARNINGS`**

All 46 Task 13I checkpoints are intact, safely readable via `weights_only=True`, numerically finite, architecturally exact, cryptographically verified against `checksums.sha256`, and internally consistent with all matrix summaries and execution records (including a verified clean second attempt for `T11-CNN-M`). All noted items are **LOW**-severity traceability or metadata warnings that do not compromise checkpoint integrity.

---

Task 13J.1A is complete. I am stopping here without starting Task 13J.1B, without modifying any file, and without making any model-selection or retraining recommendation. Please let me know when you are ready for the next authorized step.
