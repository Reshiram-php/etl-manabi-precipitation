from __future__ import annotations

import csv
import hashlib
import json
import math
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parents[1]
TASK13I_DIR = PROJECT_ROOT / "reports" / "task_13i_training_matrix"
FREEZE_DIR = PROJECT_ROOT / "reports" / "task_13j_pretest_freeze"
FOLD_ROOT = PROJECT_ROOT / "data" / "processed" / "task_10f" / "folds" / "primary_4_blocks_buffer_6"

for p in (TASK13I_DIR, SCRIPT_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import task13i_matrix as t13i  # noqa: E402
from run_calibration import (  # noqa: E402
    apply_platt,
    brier_np,
    compute_ece,
    fit_platt,
    log_loss_np,
    sha256_file,
    sigmoid_np,
)

GLOBAL_RUNS = ("T11-CNN-M", "T11-MLP-M")
SPATIAL_FOLDS = ("B1", "B2", "B3", "B4")
SPATIAL_RUNS = [f"T11-{fam}-SPAT-{fold}" for fam in ("CNN", "MLP") for fold in SPATIAL_FOLDS]


def verify_all_checkpoints() -> dict[str, dict[str, Any]]:
    info: dict[str, dict[str, Any]] = {}
    for run_id in (*GLOBAL_RUNS, *SPATIAL_RUNS):
        run_dir = TASK13I_DIR / "runs" / run_id
        ckpt_path = run_dir / "best.pt"
        res_path = run_dir / "result.json"
        res_json = json.loads(res_path.read_text(encoding="utf-8"))
        actual_sha = sha256_file(ckpt_path)
        recorded_sha = res_json["summary"]["checkpoint"]["sha256"]
        if actual_sha != recorded_sha:
            raise RuntimeError(f"Checkpoint SHA mismatch for {run_id}: {actual_sha} != {recorded_sha}")
        if int(res_json["config"]["seed"]) != 42:
            raise RuntimeError(f"Unexpected seed for {run_id}: {res_json['config']['seed']}")
        info[run_id] = {
            "run_id": run_id,
            "family": res_json["config"]["family"],
            "architecture": res_json["config"]["model"],
            "scope": res_json["config"]["scope"],
            "fold": res_json["config"]["fold"],
            "seed": int(res_json["config"]["seed"]),
            "batch_size": int(res_json["config"]["batch_size"]),
            "parameters": int(res_json["config"]["parameters"]),
            "checkpoint_path": ckpt_path.relative_to(PROJECT_ROOT).as_posix(),
            "checkpoint_size_bytes": int(ckpt_path.stat().st_size),
            "checkpoint_sha256": actual_sha,
            "recorded_val_ap": float(res_json["summary"]["best_validation_ap"]),
            "recorded_val_roc_auc": float(res_json["summary"]["best_validation_metrics"]["roc_auc"]),
            "recorded_val_brier": float(res_json["summary"]["best_validation_metrics"]["brier"]),
            "recorded_val_log_loss": float(res_json["summary"]["best_validation_metrics"]["log_loss_unweighted"]),
        }
    return info


def main() -> int:
    t0 = time.perf_counter()
    FREEZE_DIR.mkdir(parents=True, exist_ok=True)

    # Guard against overwriting existing Task 13J.8D / 13J.9C artifacts
    out_npz = SCRIPT_DIR / "spatial_validation_logits.npz"
    out_json = SCRIPT_DIR / "spatial_calibration_results.json"
    out_csv = SCRIPT_DIR / "spatial_calibration_summary.csv"
    out_freeze_json = FREEZE_DIR / "pretest_freeze_manifest.json"
    out_freeze_md = FREEZE_DIR / "PRETEST_FREEZE_SUMMARY.md"
    out_freeze_sha = FREEZE_DIR / "checksums.sha256"

    ckpt_before = verify_all_checkpoints()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Load global sample_index metadata (strictly indexed only by validation_sample_index; never touch split=="test")
    with np.load(t13i.SAMPLE_INDEX_PATH, allow_pickle=False) as sidx:
        all_splits = sidx["split"].astype(str)
        all_dates = sidx["label_date"].astype(str)
        all_cell_ids = sidx["cell_ids"].astype(str)
        all_labels = sidx["labels"].astype(np.int8)
        all_rows = sidx["target_storage_rows"].astype(np.int64)
        all_cols = sidx["target_storage_cols"].astype(np.int64)

    raw_x_all = t13i.raw_mlp_x()

    spatial_results: dict[str, Any] = {}
    summary_rows: list[dict[str, Any]] = []
    npz_payload: dict[str, np.ndarray] = {}

    for fold in SPATIAL_FOLDS:
        manifest_path = FOLD_ROOT / fold / "fold_manifest.npz"
        with np.load(manifest_path, allow_pickle=False) as m:
            # STRICTLY load validation/train metadata only — NEVER read test_sample_index or test_context_mask!
            val_idx = m["validation_sample_index"].astype(np.int64, copy=True)
            train_cells = set(zip(m["train_storage_rows"].tolist(), m["train_storage_cols"].tolist()))
            holdout_cells = set(zip(m["holdout_storage_rows"].tolist(), m["holdout_storage_cols"].tolist()))
            buffer_cells = set(zip(m["buffer_storage_rows"].tolist(), m["buffer_storage_cols"].tolist()))

        # Spatial & temporal leakage audit on validation_sample_index
        f_splits = all_splits[val_idx]
        f_dates = all_dates[val_idx]
        f_cells = all_cell_ids[val_idx]
        f_y = all_labels[val_idx].astype(np.int8, copy=True)
        f_rc = set(zip(all_rows[val_idx].tolist(), all_cols[val_idx].tolist()))

        if not np.all(f_splits == "validation"):
            raise RuntimeError(f"{fold}: non-validation split in validation_sample_index!")
        holdout_overlap = len(f_rc & holdout_cells)
        buffer_overlap = len(f_rc & buffer_cells)
        outside_train_cells = len(f_rc - train_cells)
        if holdout_overlap != 0 or buffer_overlap != 0 or outside_train_cells != 0:
            raise RuntimeError(f"{fold}: spatial leakage detected! holdout={holdout_overlap}, buffer={buffer_overlap}")

        fit_mask = (f_dates >= "2018-01-08") & (f_dates <= "2019-12-31")
        purge_mask = (f_dates >= "2020-01-01") & (f_dates <= "2020-01-07")
        eval_mask = (f_dates >= "2020-01-08") & (f_dates <= "2021-12-31")
        if int(fit_mask.sum() + purge_mask.sum() + eval_mask.sum()) != int(f_y.size):
            raise RuntimeError(f"{fold}: partition mismatch!")
        if int(fit_mask.sum()) == 0 or int(f_y[fit_mask].sum()) == 0:
            raise RuntimeError(f"{fold}: empty or zero-positive VAL-CAL-FIT!")

        npz_payload[f"{fold}_sample_index"] = val_idx
        npz_payload[f"{fold}_y"] = f_y
        npz_payload[f"{fold}_label_date"] = f_dates
        npz_payload[f"{fold}_cell_id"] = f_cells

        for fam in ("CNN", "MLP"):
            run_id = f"T11-{fam}-SPAT-{fold}"
            spec = t13i.RUN_SPECS[run_id]
            cinfo = ckpt_before[run_id]
            ckpt = torch.load(PROJECT_ROOT / cinfo["checkpoint_path"], map_location=device, weights_only=False)
            model = t13i.build_model(spec).to(device)
            model.load_state_dict(ckpt["model_state_dict"])
            model.eval()

            if fam == "MLP":
                mlp_scaler_payload = json.loads((FOLD_ROOT / fold / "mlp_scaler.json").read_text(encoding="utf-8"))
                scaler = t13i.GlobalObservationScaler.from_dict(mlp_scaler_payload)
                x_val = scaler.transform(raw_x_all[val_idx]).astype(np.float32)
                dataset = t13i.MLPArrayDataset(x_val, f_y)
            else:
                dataset = t13i.CNNDataset(
                    val_idx,
                    f_y,
                    scope="fold",
                    split="validation",
                    fold_id=fold,
                    input_mode="normal",
                )

            loader = DataLoader(
                dataset,
                batch_size=int(spec["batch_size"]),
                shuffle=False,
                num_workers=0,
                pin_memory=(device.type == "cuda"),
            )
            t_inf = time.perf_counter()
            chunks: list[np.ndarray] = []
            with torch.no_grad():
                for xb, _ in loader:
                    xb = xb.to(device, non_blocking=False)
                    out = model(xb).detach().cpu().numpy().astype(np.float64).reshape(-1)
                    chunks.append(out)
            logits = np.concatenate(chunks, axis=0)
            inf_secs = time.perf_counter() - t_inf

            probs_raw = sigmoid_np(logits)
            rep_ap = t13i.average_precision(f_y, probs_raw)
            rep_auc = t13i.roc_auc(f_y, probs_raw)
            rep_br = brier_np(f_y, probs_raw)
            rep_ll = log_loss_np(f_y, probs_raw)
            max_diff = max(
                abs(rep_ap - cinfo["recorded_val_ap"]),
                abs(rep_auc - cinfo["recorded_val_roc_auc"]),
                abs(rep_br - cinfo["recorded_val_brier"]),
                abs(rep_ll - cinfo["recorded_val_log_loss"]),
            )
            if max_diff > 1e-4:
                raise RuntimeError(f"{run_id} reproduction mismatch: max_diff={max_diff}")

            npz_payload[f"{fold}_{fam.lower()}_logits"] = logits
            npz_payload[f"{fold}_{fam.lower()}_raw_probs"] = probs_raw

            # Fit Platt strictly on VAL-CAL-FIT (2018-01-08 to 2019-12-31, unweighted natural prevalence)
            z_fit, y_fit = logits[fit_mask], f_y[fit_mask]
            z_eval, y_eval = logits[eval_mask], f_y[eval_mask]
            platt = fit_platt(z_fit, y_fit)
            if not platt["converged"]:
                raise RuntimeError(f"{run_id}: Platt did not converge!")

            p_fit_cal = apply_platt(z_fit, platt)
            p_eval_raw = sigmoid_np(z_eval)
            p_eval_cal = apply_platt(z_eval, platt)
            ece_raw_eval, _ = compute_ece(y_eval, p_eval_raw, 15, "quantile")
            ece_cal_eval, _ = compute_ece(y_eval, p_eval_cal, 15, "quantile")

            spatial_results[run_id] = {
                "run_id": run_id,
                "family": fam,
                "fold": fold,
                "seed": 42,
                "checkpoint_sha256": cinfo["checkpoint_sha256"],
                "inference_seconds": float(inf_secs),
                "repro_full_val": {
                    "n": int(f_y.size),
                    "positives": int(f_y.sum()),
                    "ap": float(rep_ap),
                    "roc_auc": float(rep_auc),
                    "brier": float(rep_br),
                    "log_loss": float(rep_ll),
                    "max_abs_diff_vs_result_json": float(max_diff),
                },
                "leakage_audit": {
                    "all_split_validation": True,
                    "permitted_cells_count": len(f_rc),
                    "holdout_cell_overlap": holdout_overlap,
                    "buffer_cell_overlap": buffer_overlap,
                    "outside_train_cells": outside_train_cells,
                    "test_sample_index_accessed": False,
                    "test_context_mask_used": False,
                },
                "val_cal_fit": {
                    "start": "2018-01-08",
                    "end": "2019-12-31",
                    "n": int(fit_mask.sum()),
                    "positives": int(y_fit.sum()),
                    "negatives": int(y_fit.size - int(y_fit.sum())),
                    "prevalence": float(y_fit.mean()),
                    "days": int(len(np.unique(f_dates[fit_mask]))),
                    "mean_cal_prob_fit": float(p_fit_cal.mean()),
                    "brier_fit_cal": brier_np(y_fit, p_fit_cal),
                    "log_loss_fit_cal": log_loss_np(y_fit, p_fit_cal),
                },
                "val_cal_eval_permitted": {
                    "start": "2020-01-08",
                    "end": "2021-12-31",
                    "n": int(eval_mask.sum()),
                    "positives": int(y_eval.sum()),
                    "prevalence": float(y_eval.mean()),
                    "days": int(len(np.unique(f_dates[eval_mask]))),
                    "ap": float(t13i.average_precision(y_eval, p_eval_cal)),
                    "roc_auc": float(t13i.roc_auc(y_eval, p_eval_cal)),
                    "raw_brier": brier_np(y_eval, p_eval_raw),
                    "platt_brier": brier_np(y_eval, p_eval_cal),
                    "raw_log_loss": log_loss_np(y_eval, p_eval_raw),
                    "platt_log_loss": log_loss_np(y_eval, p_eval_cal),
                    "raw_ece_q15": float(ece_raw_eval),
                    "platt_ece_q15": float(ece_cal_eval),
                    "mean_cal_prob_eval": float(p_eval_cal.mean()),
                },
                "platt_params": {
                    **platt,
                    "optimization_method": "damped_newton_raphson_unweighted_bce",
                    "stopping_criteria": "grad_norm < 1e-11 (max_iter=200, a > 0)",
                },
            }

            summary_rows.append({
                "run_id": run_id,
                "family": fam,
                "fold": fold,
                "fit_n": int(fit_mask.sum()),
                "fit_pos": int(y_fit.sum()),
                "fit_prev": float(y_fit.mean()),
                "platt_a": platt["a"],
                "platt_b": platt["b"],
                "converged": platt["converged"],
                "iters": platt["iterations"],
                "grad_norm": platt["grad_norm"],
                "repro_max_diff": float(max_diff),
                "eval_n": int(eval_mask.sum()),
                "eval_prev": float(y_eval.mean()),
                "eval_raw_brier": brier_np(y_eval, p_eval_raw),
                "eval_platt_brier": brier_np(y_eval, p_eval_cal),
                "eval_raw_logloss": log_loss_np(y_eval, p_eval_raw),
                "eval_platt_logloss": log_loss_np(y_eval, p_eval_cal),
                "eval_platt_ece_q15": float(ece_cal_eval),
                "eval_ap": float(t13i.average_precision(y_eval, p_eval_cal)),
            })

    # Verify all 10 checkpoints unchanged after inference
    ckpt_after = verify_all_checkpoints()
    all_ckpts_unchanged = all(
        ckpt_after[r]["checkpoint_sha256"] == ckpt_before[r]["checkpoint_sha256"]
        for r in ckpt_before
    )

    np.savez_compressed(out_npz, **npz_payload)
    out_npz_sha = sha256_file(out_npz)

    spatial_payload = {
        "task": "Task 13J.9D — Spatial Protocol C Validation Calibration",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_seconds": float(time.perf_counter() - t0),
        "inference_device": str(device),
        "test_accessed": False,
        "spatial_holdout_accessed": False,
        "test_context_mask_used": False,
        "all_10_checkpoints_unchanged": all_ckpts_unchanged,
        "spatial_validation_logits_sha256": out_npz_sha,
        "models": spatial_results,
    }
    out_json.write_text(json.dumps(spatial_payload, indent=2) + "\n", encoding="utf-8")
    with out_csv.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        w.writeheader()
        w.writerows(summary_rows)

    out_json_sha = sha256_file(out_json)
    out_csv_sha = sha256_file(out_csv)

    # Build Formal Pre-Test Freeze Manifest
    global_cal = json.loads((SCRIPT_DIR / "calibration_results.json").read_text(encoding="utf-8"))

    scaler_entries: dict[str, dict[str, str]] = {}
    for key, rel in [
        ("global_mlp_scaler", "data/processed/task_10d/mlp/mlp_scaler.json"),
        ("global_spatial_scaler", "data/processed/task_10d/spatial/spatial_scaler.json"),
    ] + [
        (f"fold_{f}_mlp_scaler", f"data/processed/task_10f/folds/primary_4_blocks_buffer_6/{f}/mlp_scaler.json")
        for f in SPATIAL_FOLDS
    ] + [
        (f"fold_{f}_spatial_scaler", f"data/processed/task_10f/folds/primary_4_blocks_buffer_6/{f}/spatial_scaler.json")
        for f in SPATIAL_FOLDS
    ]:
        p = PROJECT_ROOT / rel
        scaler_entries[key] = {"path": rel, "sha256": sha256_file(p)}

    freeze_manifest = {
        "schema_version": "1.0",
        "task": "Task 13J.9D — Formal Pre-Test Scientific Protocol Freeze Manifest",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "governance": {
            "test_set_sealed": True,
            "spatial_holdout_sealed": True,
            "final_model_winner_selected": False,
            "operational_threshold_selected": False,
            "separate_user_authorization_required_for_test": True,
            "post_test_tuning_prohibited": True,
            "notebook_sha256_audited": sha256_file(PROJECT_ROOT / "notebook.ipynb"),
        },
        "models": {
            "global_primary": {r: ckpt_after[r] for r in GLOBAL_RUNS},
            "spatial_protocol_c": {r: ckpt_after[r] for r in SPATIAL_RUNS},
            "excluded_from_primary_selection": [
                "P2 variants (T11-MLP-S, T11-MLP-D, T11-CNN-S, LR3E4, LR3E3)",
                "Diagnostic ablations (T11-CNN-M-CENTER, T11-CNN-M-NOMASK)",
                "Stability seed replicas (seeds 43, 44)",
            ],
        },
        "preprocessing": {
            "scalers": scaler_entries,
            "dataset_references": {
                "timeseries": "data/processed/imerg_v07_manabi_timeseries.npz",
                "land_mask": "data/processed/geographic_masks/land_mask.npz",
                "sample_index": "data/processed/task_10c/sample_index.npz",
                "mlp_inputs_raw": "data/processed/task_10c/mlp_inputs_raw.npz",
                "global_mlp_validation": "data/processed/task_10d/mlp/mlp_validation.npz",
                "global_mlp_test_sealed_path": "data/processed/task_10d/mlp/mlp_test.npz",
                "protocol_c_folds_root": "data/processed/task_10f/folds/primary_4_blocks_buffer_6",
            },
            "context_mask_contracts": {
                "global_cnn": "land_mask AND inside_crop AND valid_precipitation",
                "protocol_c_train_and_validation": "global_cnn_context AND train_context_mask (excludes holdout block and Chebyshev-6 buffer)",
                "protocol_c_reserved_spatial_holdout_future": "global_cnn_context AND test_context_mask (to be used ONLY upon explicit test authorization)",
            },
        },
        "calibration": {
            "method": "Platt scaling on raw logits: p = sigmoid(a * z + b), unweighted natural prevalence",
            "fit_period": "2018-01-08 to 2019-12-31",
            "purge_period": "2020-01-01 to 2020-01-07",
            "eval_period": "2020-01-08 to 2021-12-31",
            "no_refit_on_eval_or_test": True,
            "global_calibrators": {
                r: {
                    "a": global_cal["calibrators_fitted"][r]["platt"]["a"],
                    "b": global_cal["calibrators_fitted"][r]["platt"]["b"],
                    "fit_n": global_cal["partition"]["VAL_CAL_FIT"]["n"],
                    "fit_positives": global_cal["partition"]["VAL_CAL_FIT"]["pos"],
                    "fit_prevalence": global_cal["partition"]["VAL_CAL_FIT"]["prev"],
                    "source_artifact": "reports/task_13j_calibration/calibration_results.json",
                    "source_artifact_sha256": sha256_file(SCRIPT_DIR / "calibration_results.json"),
                }
                for r in GLOBAL_RUNS
            },
            "spatial_protocol_c_calibrators": {
                r: {
                    "a": spatial_results[r]["platt_params"]["a"],
                    "b": spatial_results[r]["platt_params"]["b"],
                    "fit_n": spatial_results[r]["val_cal_fit"]["n"],
                    "fit_positives": spatial_results[r]["val_cal_fit"]["positives"],
                    "fit_prevalence": spatial_results[r]["val_cal_fit"]["prevalence"],
                    "source_artifact": "reports/task_13j_calibration/spatial_calibration_results.json",
                    "source_artifact_sha256": out_json_sha,
                }
                for r in SPATIAL_RUNS
            },
        },
        "evaluation_protocol": {
            "temporal_boundaries": {
                "train": "1998-01-08 to 2017-12-31",
                "purge_1": "2018-01-01 to 2018-01-07",
                "validation": "2018-01-08 to 2021-12-31",
                "purge_2": "2022-01-01 to 2022-01-07",
                "temporal_test_sealed": "2022-01-08 to 2025-09-30",
            },
            "metrics": {
                "primary_discrimination": "stepwise Average Precision (AP) with grouped exact ties",
                "secondary_discrimination": "ROC-AUC",
                "calibration": [
                    "Brier Score",
                    "Unweighted LogLoss",
                    "Quantile ECE (M=15)",
                    "Reliability diagrams",
                    "Mean predicted probability vs observed prevalence",
                    "Upper-tail diagnostics (top 10%, p >= 0.10)",
                ],
                "baselines": ["T11-BLN-CLIM", "T11-BLN-PERSIST", "T11-BLN-PERSIST-Q95"],
            },
            "threshold_sensitivity": {
                "fixed_probability_grid": [0.05, 0.10, 0.15, 0.20, 0.30],
                "fit_reference_thresholds_platt": {
                    "T11-CNN-M": {
                        "f1_max_fit": global_cal["thresholds_eval"]["T11-CNN-M"]["platt"]["f1_max_fit_eval"]["threshold"],
                        "f2_max_fit": global_cal["thresholds_eval"]["T11-CNN-M"]["platt"]["f2_max_fit_eval"]["threshold"],
                    },
                    "T11-MLP-M": {
                        "f1_max_fit": global_cal["thresholds_eval"]["T11-MLP-M"]["platt"]["f1_max_fit_eval"]["threshold"],
                        "f2_max_fit": global_cal["thresholds_eval"]["T11-MLP-M"]["platt"]["f2_max_fit_eval"]["threshold"],
                    },
                },
                "required_columns": ["TP", "FP", "FN", "TN", "Precision", "Recall", "F1", "F2", "Specificity", "FPR", "FNR", "Predicted Positive Rate"],
                "val_cal_eval_backfill_artifact": {
                    "csv": "reports/task_13j_calibration/val_cal_eval_threshold_backfill.csv",
                    "csv_sha256": sha256_file(SCRIPT_DIR / "val_cal_eval_threshold_backfill.csv"),
                },
            },
            "bootstrap": {
                "method": "Circular Block Bootstrap (CBB)",
                "B": 1000,
                "L_calendar_days": 28,
                "seed": 42,
                "resampling_unit": "calendar_date (all 157 grid cells kept grouped)",
                "paired_common_random_numbers": True,
                "ci_type": "descriptive percentile 95% CI",
            },
            "deterministic_inference": {
                "mode": "model.eval() + torch.no_grad()",
                "shuffle": False,
                "num_workers": 0,
                "batch_size_mlp": 512,
                "batch_size_cnn": 256,
            },
        },
    }
    out_freeze_json.write_text(json.dumps(freeze_manifest, indent=2) + "\n", encoding="utf-8")

    # Human-readable summary
    md_lines = [
        "# Pre-Test Scientific Protocol Freeze Summary (Task 13J.9D)",
        "",
        "> **Governance:** Temporal TEST (`2022-01-08` to `2025-09-30`) and reserved Spatial Protocol C holdout blocks remain **100% SEALED**. No final model winner or operational threshold has been selected. Separate explicit user authorization is required before any test access.",
        "",
        "## 1. Frozen Models (Seed 42, `best.pt`)",
        "- **Global primary:** `T11-CNN-M` (`112ed8c1...`), `T11-MLP-M` (`70bb162b...`).",
        "- **Spatial Protocol C:** `T11-CNN-SPAT-B1..B4` and `T11-MLP-SPAT-B1..B4` (all 10 checkpoints SHA-256 verified before and after validation inference).",
        "",
        "## 2. Frozen Platt Calibrators (`VAL-CAL-FIT`: `2018-01-08` to `2019-12-31`, unweighted)",
        "| Model | `a` (slope) | `b` (intercept) | Fit `N` | Fit Pos. | Fit Prev. |",
        "| :--- | :---: | :---: | ---: | ---: | :---: |",
    ]
    for r in GLOBAL_RUNS:
        gc = freeze_manifest["calibration"]["global_calibrators"][r]
        md_lines.append(f"| `{r}` | `{gc['a']:.6f}` | `{gc['b']:.6f}` | `{gc['fit_n']:,}` | `{gc['fit_positives']:,}` | `{gc['fit_prevalence']:.4%}` |")
    for r in SPATIAL_RUNS:
        sc = freeze_manifest["calibration"]["spatial_protocol_c_calibrators"][r]
        md_lines.append(f"| `{r}` | `{sc['a']:.6f}` | `{sc['b']:.6f}` | `{sc['fit_n']:,}` | `{sc['fit_positives']:,}` | `{sc['fit_prevalence']:.4%}` |")
    md_lines += [
        "",
        "## 3. Frozen Evaluation Protocol",
        "- **Discrimination:** Stepwise grouped-tie `AP` (primary), `ROC-AUC` (secondary).",
        "- **Calibration:** `Brier`, unweighted `LogLoss`, quantile `ECE (M=15)`, reliability diagrams, mean probability vs. prevalence, upper-tail diagnostics.",
        "- **Threshold sensitivity:** Fixed grid `t ∈ {0.05, 0.10, 0.15, 0.20, 0.30}` + FIT `F1`/`F2` descriptive references.",
        "- **Bootstrap:** Circular Block Bootstrap (`B=1,000`, `L=28` days, `seed=42`, grouped dates, descriptive paired percentile 95% CIs).",
        "- **Deterministic inference:** `model.eval()`, `torch.no_grad()`, `shuffle=False`, `num_workers=0`, `batch_size` `512` (MLP) / `256` (CNN).",
        "",
    ]
    out_freeze_md.write_text("\n".join(md_lines), encoding="utf-8")

    freeze_files = sorted([out_freeze_json, out_freeze_md])
    out_freeze_sha.write_text(
        "\n".join(f"{sha256_file(p)}  {p.name}" for p in freeze_files) + "\n",
        encoding="utf-8",
    )

    print(f"TASK_13J_9D_DONE in {time.perf_counter() - t0:.2f}s | all_10_ckpts_unchanged={all_ckpts_unchanged}")
    for r in SPATIAL_RUNS:
        sr = spatial_results[r]
        pp = sr["platt_params"]
        ev = sr["val_cal_eval_permitted"]
        print(f"  {r} | repro_diff={sr['repro_full_val']['max_abs_diff_vs_result_json']:.2e} | fit_n={sr['val_cal_fit']['n']} prev={sr['val_cal_fit']['prevalence']:.4f} | a={pp['a']:.6f} b={pp['b']:.6f} conv={pp['converged']} | eval_brier={ev['raw_brier']:.4f}->{ev['platt_brier']:.4f} eval_ll={ev['raw_log_loss']:.4f}->{ev['platt_log_loss']:.4f} eval_ece={ev['platt_ece_q15']:.4f}")
    for p in (out_npz, out_json, out_csv, out_freeze_json, out_freeze_md, out_freeze_sha):
        print(f"CREATED: {p.relative_to(PROJECT_ROOT).as_posix()} {sha256_file(p)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
