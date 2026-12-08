from __future__ import annotations

import csv
import hashlib
import json
import math
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
TASK13I_DIR = PROJECT_ROOT / "reports" / "task_13i_training_matrix"
if str(TASK13I_DIR) not in sys.path:
    sys.path.insert(0, str(TASK13I_DIR))

from task13i_matrix import (  # noqa: E402
    average_precision,
    best_f1_threshold,
    group_ends,
    roc_auc,
)

OUT_DIR = PROJECT_ROOT / "reports" / "task_13j_baselines"

THRESHOLDS_PATH = PROJECT_ROOT / "data" / "processed" / "imerg_v07_manabi_thresholds.npz"
SAMPLE_INDEX_PATH = PROJECT_ROOT / "data" / "processed" / "task_10c" / "sample_index.npz"
MLP_RAW_PATH = PROJECT_ROOT / "data" / "processed" / "task_10c" / "mlp_inputs_raw.npz"
MLP_TRAIN_PATH = PROJECT_ROOT / "data" / "processed" / "task_10d" / "mlp" / "mlp_train.npz"
MLP_VAL_PATH = PROJECT_ROOT / "data" / "processed" / "task_10d" / "mlp" / "mlp_validation.npz"
FOLD_ROOT = PROJECT_ROOT / "data" / "processed" / "task_10f" / "folds" / "primary_4_blocks_buffer_6"
MATRIX_RESULTS_PATH = TASK13I_DIR / "matrix_results.json"

EXPECTED_THRESHOLDS_SHA256 = "960f02baaeaf7e27a41c5d12ce4ddbb9f44357695dc18f9717d9303b1aa1014e"
EXCLUDED_TARGET_INDEX = 65  # 0-based index of T13C08 / G13C08
FOLD_IDS = ("B1", "B2", "B3", "B4")
EXPECTED_FOLD_VAL_COUNTS = {"B1": 81424, "B2": 37804, "B3": 37804, "B4": 93056}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def rel_path(path: Path) -> str:
    return str(path.resolve().relative_to(PROJECT_ROOT.resolve())).replace("\\", "/")


def f_beta(precision: float, recall: float, beta: float) -> float:
    b2 = beta * beta
    denom = b2 * precision + recall
    if denom <= 0.0:
        return 0.0
    return float((1.0 + b2) * precision * recall / denom)


def confusion_metrics(y_true: np.ndarray, pred_pos: np.ndarray) -> dict[str, Any]:
    y = np.asarray(y_true, dtype=np.int8)
    p = np.asarray(pred_pos, dtype=bool)
    tp = int(np.sum(p & (y == 1)))
    fp = int(np.sum(p & (y == 0)))
    tn = int(np.sum((~p) & (y == 0)))
    fn = int(np.sum((~p) & (y == 1)))
    n = int(y.size)
    prec = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
    rec = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
    f1 = f_beta(prec, rec, 1.0)
    f2 = f_beta(prec, rec, 2.0)
    acc = float((tp + tn) / n)
    pred_prev = float((tp + fp) / n)
    actual_prev = float(int(y.sum()) / n)
    return {
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "precision": prec,
        "recall": rec,
        "f1": f1,
        "f2": f2,
        "accuracy": acc,
        "predicted_prevalence": pred_prev,
        "actual_prevalence": actual_prev,
    }


def compute_per_cell_ap(
    y_true: np.ndarray,
    scores: np.ndarray,
    cell_ordinals: np.ndarray,
    cell_id_lookup: dict[int, tuple[str, str, int]],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    unique_cells = np.unique(cell_ordinals)
    rows: list[dict[str, Any]] = []
    defined_aps: list[float] = []
    for c in unique_cells:
        c_int = int(c)
        mask = cell_ordinals == c_int
        yc = y_true[mask]
        sc = scores[mask]
        n_c = int(yc.size)
        pos_c = int(yc.sum())
        neg_c = n_c - pos_c
        prev_c = float(pos_c / n_c)
        if pos_c > 0:
            ap_c: float | None = float(average_precision(yc, sc))
            defined_aps.append(ap_c)
        else:
            ap_c = None
        tid, gid, tci = cell_id_lookup[c_int]
        rows.append(
            {
                "eligible_cell_ordinal": c_int,
                "target_cell_index": tci,
                "target_cell_id": tid,
                "grid_cell_id": gid,
                "n_samples": n_c,
                "positives": pos_c,
                "negatives": neg_c,
                "prevalence": prev_c,
                "ap": ap_c,
            }
        )
    arr = np.asarray(defined_aps, dtype=np.float64)
    summary = {
        "cells_total": int(unique_cells.size),
        "cells_defined": int(arr.size),
        "cells_undefined": int(unique_cells.size - arr.size),
        "mean": float(np.mean(arr)) if arr.size > 0 else None,
        "sd_sample": float(np.std(arr, ddof=1)) if arr.size > 1 else None,
        "min": float(np.min(arr)) if arr.size > 0 else None,
        "q25": float(np.percentile(arr, 25.0)) if arr.size > 0 else None,
        "median": float(np.median(arr)) if arr.size > 0 else None,
        "q75": float(np.percentile(arr, 75.0)) if arr.size > 0 else None,
        "max": float(np.max(arr)) if arr.size > 0 else None,
    }
    return rows, summary


def evaluate_baseline(
    baseline_id: str,
    y_true: np.ndarray,
    scores: np.ndarray,
    cell_ordinals: np.ndarray,
    cell_id_lookup: dict[int, tuple[str, str, int]],
    is_probabilistic: bool,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    s = np.asarray(scores, dtype=np.float64)
    y = np.asarray(y_true, dtype=np.int8)
    if not np.all(np.isfinite(s)):
        raise ValueError(f"Non-finite scores in {baseline_id}")

    ap = float(average_precision(y, s))
    auc = float(roc_auc(y, s))
    thr_dict = best_f1_threshold(y, s)
    thr = float(thr_dict["threshold"])
    cm = confusion_metrics(y, s >= thr)

    # Sanity check exact match against canonical best_f1_threshold output
    assert cm["tp"] == int(thr_dict["tp"])
    assert cm["fp"] == int(thr_dict["fp"])
    assert cm["fn"] == int(thr_dict["fn"])
    assert abs(cm["f1"] - float(thr_dict["f1"])) < 1e-12

    unique_scores, unique_counts = np.unique(s, return_counts=True)
    if is_probabilistic:
        if np.any((s <= 0.0) | (s >= 1.0)):
            raise ValueError(f"Probabilistic scores outside (0, 1) in {baseline_id}")
        brier: float | None = float(np.mean((s - y.astype(np.float64)) ** 2))
        ll: float | None = float(
            -np.mean(y.astype(np.float64) * np.log(s) + (1.0 - y.astype(np.float64)) * np.log(1.0 - s))
        )
        mean_prob: float | None = float(np.mean(s))
    else:
        brier = None
        ll = None
        mean_prob = None

    cell_rows, cell_summary = compute_per_cell_ap(y, s, cell_ordinals, cell_id_lookup)
    metrics = {
        "baseline_id": baseline_id,
        "n_samples": int(y.size),
        "positives": int(y.sum()),
        "negatives": int(y.size - int(y.sum())),
        "actual_prevalence": float(int(y.sum()) / y.size),
        "n_unique_scores": int(unique_scores.size),
        "score_min": float(unique_scores[0]),
        "score_max": float(unique_scores[-1]),
        "ap": ap,
        "roc_auc": auc,
        "brier": brier,
        "log_loss_unweighted": ll,
        "mean_predicted_prob": mean_prob,
        "threshold": thr,
        "tp": cm["tp"],
        "fp": cm["fp"],
        "tn": cm["tn"],
        "fn": cm["fn"],
        "precision": cm["precision"],
        "recall": cm["recall"],
        "f1": cm["f1"],
        "f2": cm["f2"],
        "accuracy": cm["accuracy"],
        "predicted_prevalence": cm["predicted_prevalence"],
        "per_cell_ap_summary": cell_summary,
    }
    return metrics, cell_rows


def summarize_four_folds(vals: list[float]) -> dict[str, float]:
    arr = np.asarray(vals, dtype=np.float64)
    return {
        "mean": float(np.mean(arr)),
        "sd_sample": float(np.std(arr, ddof=1)),
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
        "range": float(np.max(arr) - np.min(arr)),
    }


def main() -> None:
    t0 = time.time()
    started_utc = datetime.now(timezone.utc).isoformat()

    # Preflight: ensure no pre-existing result files are overwritten
    expected_outputs = [
        "baseline_results.json",
        "baseline_validation_metrics.csv",
        "baseline_per_cell_metrics.csv",
        "baseline_spatial_fold_metrics.csv",
        "execution_audit.json",
        "checksums.sha256",
    ]
    existing_conflicts = [name for name in expected_outputs if (OUT_DIR / name).exists()]
    if existing_conflicts:
        raise RuntimeError(f"Output directory already contains files: {existing_conflicts}")

    # 1. Verify frozen Task 10A thresholds
    thr_sha = sha256_file(THRESHOLDS_PATH)
    if thr_sha != EXPECTED_THRESHOLDS_SHA256:
        raise RuntimeError(f"Threshold SHA-256 mismatch: {thr_sha}")
    thr_npz = np.load(THRESHOLDS_PATH, allow_pickle=False)
    q95_all = thr_npz["q95_all"].astype(np.float64)
    thr_target_ids = thr_npz["target_cell_id"].astype(str)
    thr_grid_ids = thr_npz["cell_id"].astype(str)
    final_eligible = thr_npz["final_eligible"].astype(bool)
    assert q95_all.shape == (158,)
    assert int(final_eligible.sum()) == 157
    assert not bool(final_eligible[EXCLUDED_TARGET_INDEX])
    assert str(thr_target_ids[EXCLUDED_TARGET_INDEX]) == "T13C08"
    assert np.all(q95_all[final_eligible] > 0.0)

    # 2. Load canonical train/validation indices ONLY (never open mlp_test.npz or test keys)
    mlp_tr = np.load(MLP_TRAIN_PATH, allow_pickle=False)
    train_idx = mlp_tr["sample_index"].astype(np.int64)
    y_train_mlp = mlp_tr["y"].astype(np.int8)

    mlp_val = np.load(MLP_VAL_PATH, allow_pickle=False)
    val_idx = mlp_val["sample_index"].astype(np.int64)
    y_val_mlp = mlp_val["y"].astype(np.int8)

    si = np.load(SAMPLE_INDEX_PATH, allow_pickle=False)
    raw = np.load(MLP_RAW_PATH, allow_pickle=False)

    # Strict split isolation checks on train and validation
    assert train_idx.size == 1_145_786
    assert set(si["split"][train_idx].tolist()) == {"train"}
    assert np.array_equal(si["labels"][train_idx], y_train_mlp)
    assert int(y_train_mlp.sum()) == 57_302

    assert val_idx.size == 228_278
    assert set(si["split"][val_idx].tolist()) == {"validation"}
    assert np.array_equal(si["labels"][val_idx], y_val_mlp)
    assert int(y_val_mlp.sum()) == 8_508
    assert int((y_val_mlp == 0).sum()) == 219_770
    assert np.all(si["valid_sample"][val_idx])

    val_dates = si["label_date"][val_idx].astype(str)
    val_sample_dates = si["sample_date"][val_idx].astype(str)
    unique_val_dates = sorted(set(val_dates.tolist()))
    assert len(unique_val_dates) == 1454
    assert unique_val_dates[0] == "2018-01-08" and unique_val_dates[-1] == "2021-12-31"
    assert max(val_sample_dates.tolist()) == "2021-12-30"

    # Lag & cell alignment checks
    assert np.array_equal(si["history_indices"][val_idx, 6], si["sample_date_indices"][val_idx])
    assert np.array_equal(si["sample_date_indices"][val_idx], si["label_date_indices"][val_idx] - 1)
    tci_val = si["target_cell_indices"][val_idx].astype(np.int64)
    eco_val = si["eligible_cell_ordinals"][val_idx].astype(np.int64)
    assert EXCLUDED_TARGET_INDEX not in set(tci_val.tolist())
    assert len(set(eco_val.tolist())) == 157
    assert np.array_equal(thr_target_ids[tci_val], si["target_cell_ids"][val_idx].astype(str))
    assert np.array_equal(raw["target_cell_indices"][val_idx], tci_val)

    # Cell ID lookup table for eligible ordinals 0..156
    cell_id_lookup: dict[int, tuple[str, str, int]] = {}
    for eco_u, tci_u in zip(eco_val[:157], tci_val[:157]):
        cell_id_lookup[int(eco_u)] = (
            str(thr_target_ids[int(tci_u)]),
            str(thr_grid_ids[int(tci_u)]),
            int(tci_u),
        )
    assert len(cell_id_lookup) == 157

    # 3. Load Task 13I reference results for comparison (validation-only stored metrics)
    t13i = json.loads(MATRIX_RESULTS_PATH.read_text(encoding="utf-8"))
    t13i_runs = {r["run_id"]: r for r in t13i["runs"]}

    # --- Phase 2 & 3: Global Temporal Validation ---
    tr_eco = si["eligible_cell_ordinals"][train_idx].astype(np.int64)
    tr_cell_n = np.bincount(tr_eco, minlength=157)
    tr_cell_pos = np.bincount(tr_eco, weights=y_train_mlp, minlength=157).astype(np.int64)
    assert np.all(tr_cell_n == 7298)
    p_train_cell = tr_cell_pos.astype(np.float64) / tr_cell_n.astype(np.float64)
    p_train_global = float(int(y_train_mlp.sum()) / train_idx.size)

    # Baseline 1: T11-BLN-CLIM (per-cell training prevalence)
    scores_clim_global = p_train_cell[eco_val]
    u_clim_vals, u_clim_cnts = np.unique(scores_clim_global, return_counts=True)

    # Baseline 2: T11-BLN-PERSIST (raw previous-day precipitation in mm/day)
    raw_prev_global = raw["X"][val_idx, 6].astype(np.float64)
    assert np.all(np.isfinite(raw_prev_global)) and np.all(raw_prev_global >= 0.0)

    # Baseline 3: T11-BLN-PERSIST-Q95 (raw previous-day precip / frozen q95_all)
    q95_val_global = q95_all[tci_val]
    scores_q95_global = raw_prev_global / q95_val_global

    global_metrics: dict[str, dict[str, Any]] = {}
    per_cell_export_rows: list[dict[str, Any]] = []

    for bid, sc, is_prob in [
        ("T11-BLN-CLIM", scores_clim_global, True),
        ("T11-BLN-PERSIST", raw_prev_global, False),
        ("T11-BLN-PERSIST-Q95", scores_q95_global, False),
    ]:
        met, c_rows = evaluate_baseline(bid, y_val_mlp, sc, eco_val, cell_id_lookup, is_prob)
        global_metrics[bid] = met
        for cr in c_rows:
            per_cell_export_rows.append({"track": "global_temporal", "fold": "global", "baseline_id": bid, **cr})

    # Attach CLIM-specific metadata & supporting references
    global_metrics["T11-BLN-CLIM"]["unique_score_distribution"] = [
        {"score": float(v), "count": int(c), "cells": int(c // 1454)}
        for v, c in zip(u_clim_vals, u_clim_cnts)
    ]
    global_metrics["T11-BLN-CLIM"]["threshold_degeneracy_note"] = (
        "Per-cell CLIM takes only two distinct values (364/7298 on 3 cells and 365/7298 on 154 cells); "
        "canonical best_f1_threshold (p >= threshold over unique observed scores) therefore selects a "
        "near-all-positive or all-positive operating point."
    )

    # Supporting analytical single-constant global training-prevalence reference
    const_scores_global = np.full(y_val_mlp.size, p_train_global, dtype=np.float64)
    const_met_global, _ = evaluate_baseline(
        "SUPPORTING_GLOBAL_CONSTANT_CLIM", y_val_mlp, const_scores_global, eco_val, cell_id_lookup, True
    )
    assert abs(const_met_global["ap"] - const_met_global["actual_prevalence"]) < 1e-15
    assert abs(const_met_global["roc_auc"] - 0.5) < 1e-15

    # Supporting trivial all-negative reference
    all_neg_global = confusion_metrics(y_val_mlp, np.zeros(y_val_mlp.size, dtype=bool))

    # Auxiliary fixed physical operating-point diagnostic: PERSIST-Q95 > 1.0 (strict >)
    persist_q95_gt1_global = confusion_metrics(y_val_mlp, scores_q95_global > 1.0)
    global_metrics["T11-BLN-PERSIST-Q95"]["auxiliary_fixed_gt1_diagnostic"] = {
        "rule": "P(d-1, c) / q95_all(c) > 1.0 (strict >; exact previous-day extreme-event persistence)",
        **persist_q95_gt1_global,
    }

    # --- Phase 4: Spatial Protocol C Validation (B1-B4, buffer 6) ---
    spatial_by_baseline: dict[str, dict[str, Any]] = {
        bid: {"folds": {}, "summary_4fold": {}, "paired_vs_models": {}}
        for bid in ("T11-BLN-CLIM", "T11-BLN-PERSIST", "T11-BLN-PERSIST-Q95")
    }
    spatial_supporting: dict[str, dict[str, Any]] = {}
    fold_audit: dict[str, Any] = {}

    for fid in FOLD_IDS:
        fm_path = FOLD_ROOT / fid / "fold_manifest.npz"
        fm = np.load(fm_path, allow_pickle=False)
        # Strictly read ONLY non-test keys
        f_tr = fm["train_sample_index"].astype(np.int64)
        f_va = fm["validation_sample_index"].astype(np.int64)
        tr_cells_pos = set(fm["train_cell_positions"].astype(int).tolist())
        buf_cells_pos = set(fm["buffer_cell_positions"].astype(int).tolist())
        ho_cells_pos = set(fm["holdout_cell_positions"].astype(int).tolist())

        assert f_va.size == EXPECTED_FOLD_VAL_COUNTS[fid]
        assert set(si["split"][f_tr].tolist()) == {"train"}
        assert set(si["split"][f_va].tolist()) == {"validation"}

        f_tr_eco = si["eligible_cell_ordinals"][f_tr].astype(np.int64)
        f_va_eco = si["eligible_cell_ordinals"][f_va].astype(np.int64)
        f_va_tci = si["target_cell_indices"][f_va].astype(np.int64)
        assert set(f_tr_eco.tolist()) == tr_cells_pos
        assert set(f_va_eco.tolist()) == tr_cells_pos
        assert set(f_va_eco.tolist()).isdisjoint(buf_cells_pos)
        assert set(f_va_eco.tolist()).isdisjoint(ho_cells_pos)
        assert EXCLUDED_TARGET_INDEX not in set(f_va_tci.tolist())
        assert np.array_equal(thr_target_ids[f_va_tci], si["target_cell_ids"][f_va].astype(str))
        assert np.array_equal(si["history_indices"][f_va, 6], si["sample_date_indices"][f_va])
        assert np.array_equal(si["sample_date_indices"][f_va], si["label_date_indices"][f_va] - 1)

        y_f_tr = si["labels"][f_tr].astype(np.int8)
        y_f_va = si["labels"][f_va].astype(np.int8)

        # Fold-specific CLIM from fold train_sample_index only
        f_tr_n = np.bincount(f_tr_eco, minlength=157)
        f_tr_pos = np.bincount(f_tr_eco, weights=y_f_tr, minlength=157).astype(np.int64)
        f_p_cell = np.zeros(157, dtype=np.float64)
        for c_pos in tr_cells_pos:
            assert f_tr_n[c_pos] == 7298
            f_p_cell[c_pos] = f_tr_pos[c_pos] / f_tr_n[c_pos]
        f_p_pooled = float(int(y_f_tr.sum()) / f_tr.size)

        sc_clim_f = f_p_cell[f_va_eco]
        sc_persist_f = raw["X"][f_va, 6].astype(np.float64)
        sc_q95_f = sc_persist_f / q95_all[f_va_tci]

        u_cf_vals, u_cf_cnts = np.unique(sc_clim_f, return_counts=True)

        for bid, sc, is_prob in [
            ("T11-BLN-CLIM", sc_clim_f, True),
            ("T11-BLN-PERSIST", sc_persist_f, False),
            ("T11-BLN-PERSIST-Q95", sc_q95_f, False),
        ]:
            met, c_rows = evaluate_baseline(bid, y_f_va, sc, f_va_eco, cell_id_lookup, is_prob)
            if bid == "T11-BLN-CLIM":
                met["unique_score_distribution"] = [
                    {"score": float(v), "count": int(c), "cells": int(c // 1454)}
                    for v, c in zip(u_cf_vals, u_cf_cnts)
                ]
            if bid == "T11-BLN-PERSIST-Q95":
                met["auxiliary_fixed_gt1_diagnostic"] = {
                    "rule": "P(d-1, c) / q95_all(c) > 1.0 (strict >)",
                    **confusion_metrics(y_f_va, sc_q95_f > 1.0),
                }
            spatial_by_baseline[bid]["folds"][fid] = met
            for cr in c_rows:
                per_cell_export_rows.append({"track": "spatial_protocol_c", "fold": fid, "baseline_id": bid, **cr})

        # Fold supporting references (constant pooled train prevalence + all-negative)
        c_met_f, _ = evaluate_baseline(
            f"SUPPORTING_FOLD_{fid}_CONSTANT_CLIM",
            y_f_va,
            np.full(y_f_va.size, f_p_pooled, dtype=np.float64),
            f_va_eco,
            cell_id_lookup,
            True,
        )
        spatial_supporting[fid] = {
            "global_constant_fold_clim": c_met_f,
            "all_negative_reference": confusion_metrics(y_f_va, np.zeros(y_f_va.size, dtype=bool)),
        }
        fold_audit[fid] = {
            "manifest_path": rel_path(fm_path),
            "manifest_sha256": sha256_file(fm_path),
            "train_samples": int(f_tr.size),
            "train_positives": int(y_f_tr.sum()),
            "validation_samples": int(f_va.size),
            "validation_positives": int(y_f_va.sum()),
            "n_validation_cells": len(tr_cells_pos),
            "n_buffer_cells": len(buf_cells_pos),
            "n_holdout_cells": len(ho_cells_pos),
            "test_keys_accessed": False,
        }

    # Spatial 4-fold summaries & paired fold-level AP differences vs MLP-SPAT and CNN-SPAT
    for bid in ("T11-BLN-CLIM", "T11-BLN-PERSIST", "T11-BLN-PERSIST-Q95"):
        folds = spatial_by_baseline[bid]["folds"]
        aps = [folds[f]["ap"] for f in FOLD_IDS]
        aucs = [folds[f]["roc_auc"] for f in FOLD_IDS]
        f1s = [folds[f]["f1"] for f in FOLD_IDS]
        f2s = [folds[f]["f2"] for f in FOLD_IDS]
        cmeans = [folds[f]["per_cell_ap_summary"]["mean"] for f in FOLD_IDS]
        spatial_by_baseline[bid]["summary_4fold"] = {
            "ap": summarize_four_folds(aps),
            "roc_auc": summarize_four_folds(aucs),
            "f1": summarize_four_folds(f1s),
            "f2": summarize_four_folds(f2s),
            "per_cell_ap_mean": summarize_four_folds(cmeans),
        }
        mlp_diffs = [
            float(t13i_runs[f"T11-MLP-SPAT-{f}"]["best_validation_ap"]) - folds[f]["ap"]
            for f in FOLD_IDS
        ]
        cnn_diffs = [
            float(t13i_runs[f"T11-CNN-SPAT-{f}"]["best_validation_ap"]) - folds[f]["ap"]
            for f in FOLD_IDS
        ]
        spatial_by_baseline[bid]["paired_vs_models"] = {
            "mlp_spat_minus_baseline_ap": {
                "by_fold": dict(zip(FOLD_IDS, mlp_diffs)),
                **summarize_four_folds(mlp_diffs),
            },
            "cnn_spat_minus_baseline_ap": {
                "by_fold": dict(zip(FOLD_IDS, cnn_diffs)),
                **summarize_four_folds(cnn_diffs),
            },
        }

    # Global temporal comparison vs Task 13I reference models
    def load_t13i_val_metrics(run_id: str) -> dict[str, Any]:
        r_json = json.loads((TASK13I_DIR / "runs" / run_id / "result.json").read_text(encoding="utf-8"))
        return r_json["summary"]["best_validation_metrics"]

    mlp_m_vm = load_t13i_val_metrics("T11-MLP-M")
    cnn_m_vm = load_t13i_val_metrics("T11-CNN-M")
    global_comparisons = {
        "T11-MLP-M": {
            "ap": float(t13i_runs["T11-MLP-M"]["best_validation_ap"]),
            "roc_auc": float(t13i_runs["T11-MLP-M"]["best_validation_roc_auc"]),
            "f1": float(t13i_runs["T11-MLP-M"]["best_validation_f1"]),
            "brier": float(mlp_m_vm["brier"]),
            "log_loss_unweighted": float(mlp_m_vm["log_loss_unweighted"]),
            "minus_clim_ap": float(t13i_runs["T11-MLP-M"]["best_validation_ap"]) - global_metrics["T11-BLN-CLIM"]["ap"],
            "minus_persist_ap": float(t13i_runs["T11-MLP-M"]["best_validation_ap"]) - global_metrics["T11-BLN-PERSIST"]["ap"],
            "minus_persist_q95_ap": float(t13i_runs["T11-MLP-M"]["best_validation_ap"]) - global_metrics["T11-BLN-PERSIST-Q95"]["ap"],
        },
        "T11-CNN-M": {
            "ap": float(t13i_runs["T11-CNN-M"]["best_validation_ap"]),
            "roc_auc": float(t13i_runs["T11-CNN-M"]["best_validation_roc_auc"]),
            "f1": float(t13i_runs["T11-CNN-M"]["best_validation_f1"]),
            "brier": float(cnn_m_vm["brier"]),
            "log_loss_unweighted": float(cnn_m_vm["log_loss_unweighted"]),
            "minus_clim_ap": float(t13i_runs["T11-CNN-M"]["best_validation_ap"]) - global_metrics["T11-BLN-CLIM"]["ap"],
            "minus_persist_ap": float(t13i_runs["T11-CNN-M"]["best_validation_ap"]) - global_metrics["T11-BLN-PERSIST"]["ap"],
            "minus_persist_q95_ap": float(t13i_runs["T11-CNN-M"]["best_validation_ap"]) - global_metrics["T11-BLN-PERSIST-Q95"]["ap"],
        },
        "T11-CNN-M-CENTER": {
            "ap": float(t13i_runs["T11-CNN-M-CENTER"]["best_validation_ap"]),
            "roc_auc": float(t13i_runs["T11-CNN-M-CENTER"]["best_validation_roc_auc"]),
            "minus_persist_q95_ap": float(t13i_runs["T11-CNN-M-CENTER"]["best_validation_ap"]) - global_metrics["T11-BLN-PERSIST-Q95"]["ap"],
        },
        "T11-CNN-S": {
            "ap": float(t13i_runs["T11-CNN-S"]["best_validation_ap"]),
            "roc_auc": float(t13i_runs["T11-CNN-S"]["best_validation_roc_auc"]),
            "minus_persist_q95_ap": float(t13i_runs["T11-CNN-S"]["best_validation_ap"]) - global_metrics["T11-BLN-PERSIST-Q95"]["ap"],
        },
        "T11-CNN-M-LR3E3": {
            "ap": float(t13i_runs["T11-CNN-M-LR3E3"]["best_validation_ap"]),
            "roc_auc": float(t13i_runs["T11-CNN-M-LR3E3"]["best_validation_roc_auc"]),
            "minus_persist_q95_ap": float(t13i_runs["T11-CNN-M-LR3E3"]["best_validation_ap"]) - global_metrics["T11-BLN-PERSIST-Q95"]["ap"],
        },
    }

    elapsed_sec = round(time.time() - t0, 3)

    # --- Write JSON & CSV deliverables strictly inside reports/task_13j_baselines/ ---
    results_payload = {
        "task": "Task 13J.2B — Baseline Implementation and Deterministic Evaluation (Option 2)",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "bootstrap_status": "OMITTED_BY_USER_AUTHORIZATION_OPTION_2",
        "test_data_accessed": False,
        "global_temporal": {
            "baselines": global_metrics,
            "supporting_references": {
                "global_constant_training_prevalence": const_met_global,
                "all_negative_reference": all_neg_global,
            },
            "comparison_vs_task13i_models": global_comparisons,
        },
        "spatial_protocol_c": {
            "scheme": "primary_4_blocks_buffer_6",
            "protocol": "C",
            "baselines": spatial_by_baseline,
            "supporting_references_by_fold": spatial_supporting,
        },
    }
    (OUT_DIR / "baseline_results.json").write_text(
        json.dumps(results_payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    # baseline_validation_metrics.csv (Global Temporal track: 3 baselines + 2 supporting references + PERSIST-Q95 > 1.0)
    val_csv_fields = [
        "track", "baseline_id", "row_type", "n_samples", "positives", "negatives",
        "actual_prevalence", "ap", "roc_auc", "brier", "log_loss_unweighted",
        "mean_predicted_prob", "threshold", "tp", "fp", "tn", "fn",
        "precision", "recall", "f1", "f2", "accuracy", "predicted_prevalence",
        "per_cell_ap_mean", "per_cell_ap_sd_sample", "per_cell_ap_min",
        "per_cell_ap_q25", "per_cell_ap_median", "per_cell_ap_q75", "per_cell_ap_max",
    ]
    val_csv_rows = []
    for bid in ("T11-BLN-CLIM", "T11-BLN-PERSIST", "T11-BLN-PERSIST-Q95"):
        m = global_metrics[bid]
        cs = m["per_cell_ap_summary"]
        val_csv_rows.append({
            "track": "global_temporal",
            "baseline_id": bid,
            "row_type": "approved_baseline",
            "n_samples": m["n_samples"],
            "positives": m["positives"],
            "negatives": m["negatives"],
            "actual_prevalence": m["actual_prevalence"],
            "ap": m["ap"],
            "roc_auc": m["roc_auc"],
            "brier": "N/A" if m["brier"] is None else m["brier"],
            "log_loss_unweighted": "N/A" if m["log_loss_unweighted"] is None else m["log_loss_unweighted"],
            "mean_predicted_prob": "N/A" if m["mean_predicted_prob"] is None else m["mean_predicted_prob"],
            "threshold": m["threshold"],
            "tp": m["tp"], "fp": m["fp"], "tn": m["tn"], "fn": m["fn"],
            "precision": m["precision"], "recall": m["recall"], "f1": m["f1"], "f2": m["f2"],
            "accuracy": m["accuracy"], "predicted_prevalence": m["predicted_prevalence"],
            "per_cell_ap_mean": cs["mean"], "per_cell_ap_sd_sample": cs["sd_sample"],
            "per_cell_ap_min": cs["min"], "per_cell_ap_q25": cs["q25"],
            "per_cell_ap_median": cs["median"], "per_cell_ap_q75": cs["q75"], "per_cell_ap_max": cs["max"],
        })
    # Add auxiliary fixed physical cutoff PERSIST-Q95 > 1.0
    aux = global_metrics["T11-BLN-PERSIST-Q95"]["auxiliary_fixed_gt1_diagnostic"]
    val_csv_rows.append({
        "track": "global_temporal",
        "baseline_id": "T11-BLN-PERSIST-Q95 (fixed > 1.0)",
        "row_type": "auxiliary_fixed_diagnostic",
        "n_samples": 228278, "positives": 8508, "negatives": 219770,
        "actual_prevalence": aux["actual_prevalence"],
        "ap": "N/A", "roc_auc": "N/A", "brier": "N/A", "log_loss_unweighted": "N/A",
        "mean_predicted_prob": "N/A", "threshold": "> 1.0 (fixed)",
        "tp": aux["tp"], "fp": aux["fp"], "tn": aux["tn"], "fn": aux["fn"],
        "precision": aux["precision"], "recall": aux["recall"], "f1": aux["f1"], "f2": aux["f2"],
        "accuracy": aux["accuracy"], "predicted_prevalence": aux["predicted_prevalence"],
        "per_cell_ap_mean": "N/A", "per_cell_ap_sd_sample": "N/A", "per_cell_ap_min": "N/A",
        "per_cell_ap_q25": "N/A", "per_cell_ap_median": "N/A", "per_cell_ap_q75": "N/A", "per_cell_ap_max": "N/A",
    })
    # Add supporting global constant CLIM reference
    cs_c = const_met_global["per_cell_ap_summary"]
    val_csv_rows.append({
        "track": "global_temporal",
        "baseline_id": "SUPPORTING_GLOBAL_CONSTANT_CLIM",
        "row_type": "supporting_analytical_reference",
        "n_samples": const_met_global["n_samples"],
        "positives": const_met_global["positives"],
        "negatives": const_met_global["negatives"],
        "actual_prevalence": const_met_global["actual_prevalence"],
        "ap": const_met_global["ap"],
        "roc_auc": const_met_global["roc_auc"],
        "brier": const_met_global["brier"],
        "log_loss_unweighted": const_met_global["log_loss_unweighted"],
        "mean_predicted_prob": const_met_global["mean_predicted_prob"],
        "threshold": const_met_global["threshold"],
        "tp": const_met_global["tp"], "fp": const_met_global["fp"],
        "tn": const_met_global["tn"], "fn": const_met_global["fn"],
        "precision": const_met_global["precision"], "recall": const_met_global["recall"],
        "f1": const_met_global["f1"], "f2": const_met_global["f2"],
        "accuracy": const_met_global["accuracy"], "predicted_prevalence": const_met_global["predicted_prevalence"],
        "per_cell_ap_mean": cs_c["mean"], "per_cell_ap_sd_sample": cs_c["sd_sample"],
        "per_cell_ap_min": cs_c["min"], "per_cell_ap_q25": cs_c["q25"],
        "per_cell_ap_median": cs_c["median"], "per_cell_ap_q75": cs_c["q75"], "per_cell_ap_max": cs_c["max"],
    })
    # Add trivial all-negative reference
    val_csv_rows.append({
        "track": "global_temporal",
        "baseline_id": "SUPPORTING_ALL_NEGATIVE_REF",
        "row_type": "supporting_trivial_reference",
        "n_samples": 228278, "positives": 8508, "negatives": 219770,
        "actual_prevalence": all_neg_global["actual_prevalence"],
        "ap": "N/A", "roc_auc": "N/A", "brier": "N/A", "log_loss_unweighted": "N/A",
        "mean_predicted_prob": "N/A", "threshold": "> max(score)",
        "tp": all_neg_global["tp"], "fp": all_neg_global["fp"],
        "tn": all_neg_global["tn"], "fn": all_neg_global["fn"],
        "precision": all_neg_global["precision"], "recall": all_neg_global["recall"],
        "f1": all_neg_global["f1"], "f2": all_neg_global["f2"],
        "accuracy": all_neg_global["accuracy"], "predicted_prevalence": all_neg_global["predicted_prevalence"],
        "per_cell_ap_mean": "N/A", "per_cell_ap_sd_sample": "N/A", "per_cell_ap_min": "N/A",
        "per_cell_ap_q25": "N/A", "per_cell_ap_median": "N/A", "per_cell_ap_q75": "N/A", "per_cell_ap_max": "N/A",
    })
    with (OUT_DIR / "baseline_validation_metrics.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=val_csv_fields)
        w.writeheader()
        w.writerows(val_csv_rows)

    # baseline_per_cell_metrics.csv
    pc_fields = [
        "track", "fold", "baseline_id", "eligible_cell_ordinal", "target_cell_index",
        "target_cell_id", "grid_cell_id", "n_samples", "positives", "negatives", "prevalence", "ap",
    ]
    with (OUT_DIR / "baseline_per_cell_metrics.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=pc_fields)
        w.writeheader()
        w.writerows(per_cell_export_rows)

    # baseline_spatial_fold_metrics.csv
    sp_fields = [
        "baseline_id", "fold", "n_cells", "n_samples", "positives", "negatives", "actual_prevalence",
        "ap", "roc_auc", "brier", "log_loss_unweighted", "mean_predicted_prob",
        "threshold", "tp", "fp", "tn", "fn", "precision", "recall", "f1", "f2",
        "accuracy", "predicted_prevalence", "per_cell_ap_mean", "per_cell_ap_sd_sample",
        "mlp_spat_ap", "cnn_spat_ap", "mlp_minus_baseline_ap", "cnn_minus_baseline_ap",
    ]
    sp_rows = []
    for bid in ("T11-BLN-CLIM", "T11-BLN-PERSIST", "T11-BLN-PERSIST-Q95"):
        for fid in FOLD_IDS:
            m = spatial_by_baseline[bid]["folds"][fid]
            cs = m["per_cell_ap_summary"]
            mlp_ap = float(t13i_runs[f"T11-MLP-SPAT-{fid}"]["best_validation_ap"])
            cnn_ap = float(t13i_runs[f"T11-CNN-SPAT-{fid}"]["best_validation_ap"])
            sp_rows.append({
                "baseline_id": bid,
                "fold": fid,
                "n_cells": cs["cells_total"],
                "n_samples": m["n_samples"],
                "positives": m["positives"],
                "negatives": m["negatives"],
                "actual_prevalence": m["actual_prevalence"],
                "ap": m["ap"],
                "roc_auc": m["roc_auc"],
                "brier": "N/A" if m["brier"] is None else m["brier"],
                "log_loss_unweighted": "N/A" if m["log_loss_unweighted"] is None else m["log_loss_unweighted"],
                "mean_predicted_prob": "N/A" if m["mean_predicted_prob"] is None else m["mean_predicted_prob"],
                "threshold": m["threshold"],
                "tp": m["tp"], "fp": m["fp"], "tn": m["tn"], "fn": m["fn"],
                "precision": m["precision"], "recall": m["recall"], "f1": m["f1"], "f2": m["f2"],
                "accuracy": m["accuracy"], "predicted_prevalence": m["predicted_prevalence"],
                "per_cell_ap_mean": cs["mean"], "per_cell_ap_sd_sample": cs["sd_sample"],
                "mlp_spat_ap": mlp_ap,
                "cnn_spat_ap": cnn_ap,
                "mlp_minus_baseline_ap": mlp_ap - m["ap"],
                "cnn_minus_baseline_ap": cnn_ap - m["ap"],
            })
    with (OUT_DIR / "baseline_spatial_fold_metrics.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=sp_fields)
        w.writeheader()
        w.writerows(sp_rows)

    # execution_audit.json
    audit_payload = {
        "task": "Task 13J.2B — Deterministic Baseline Evaluation (Option 2)",
        "started_utc": started_utc,
        "completed_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_seconds": elapsed_sec,
        "environment": {
            "python_version": platform.python_version(),
            "numpy_version": np.__version__,
            "platform": platform.platform(),
            "dont_write_bytecode": bool(sys.dont_write_bytecode),
        },
        "restrictions_verified": {
            "test_data_accessed": False,
            "test_indices_read": False,
            "bootstrap_executed": False,
            "bootstrap_matrices_reconstructed": False,
            "existing_project_files_modified": False,
            "models_trained_or_retrained": False,
        },
        "source_artifacts": {
            "imerg_v07_manabi_thresholds": {"path": rel_path(THRESHOLDS_PATH), "sha256": thr_sha},
            "sample_index": {"path": rel_path(SAMPLE_INDEX_PATH), "sha256": sha256_file(SAMPLE_INDEX_PATH)},
            "mlp_inputs_raw": {"path": rel_path(MLP_RAW_PATH), "sha256": sha256_file(MLP_RAW_PATH)},
            "mlp_train": {"path": rel_path(MLP_TRAIN_PATH), "sha256": sha256_file(MLP_TRAIN_PATH)},
            "mlp_validation": {"path": rel_path(MLP_VAL_PATH), "sha256": sha256_file(MLP_VAL_PATH)},
            "task13i_matrix_script": {"path": rel_path(TASK13I_DIR / "task13i_matrix.py"), "sha256": sha256_file(TASK13I_DIR / "task13i_matrix.py")},
            "task13i_matrix_results": {"path": rel_path(MATRIX_RESULTS_PATH), "sha256": sha256_file(MATRIX_RESULTS_PATH)},
        },
        "preflight_checks": {
            "global_train_samples": int(train_idx.size),
            "global_train_positives": int(y_train_mlp.sum()),
            "global_val_samples": int(val_idx.size),
            "global_val_positives": int(y_val_mlp.sum()),
            "global_val_negatives": int((y_val_mlp == 0).sum()),
            "global_val_dates": {"count": len(unique_val_dates), "start": unique_val_dates[0], "end": unique_val_dates[-1]},
            "global_val_max_sample_date": max(val_sample_dates.tolist()),
            "eligible_cells": 157,
            "excluded_target_index": EXCLUDED_TARGET_INDEX,
            "excluded_target_id": "T13C08",
            "q95_all_eligible_min_mm_day": float(q95_all[final_eligible].min()),
            "q95_all_eligible_max_mm_day": float(q95_all[final_eligible].max()),
            "lag_alignment_verified": True,
            "cell_id_alignment_verified": True,
            "spatial_folds": fold_audit,
        },
        "metric_implementation": {
            "source": "reports/task_13i_training_matrix/task13i_matrix.py",
            "functions_reused": ["group_ends", "average_precision", "roc_auc", "best_f1_threshold"],
            "ap_tie_handling": "grouped equal scores via group_ends; zero sample-order dependence",
            "brier_logloss_policy": "computed only for probabilistic CLIM outputs; N/A for PERSIST and PERSIST-Q95",
        },
    }
    (OUT_DIR / "execution_audit.json").write_text(
        json.dumps(audit_payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    print("TASK_13J_2B_DONE elapsed_sec=", elapsed_sec)
    for bid in ("T11-BLN-CLIM", "T11-BLN-PERSIST", "T11-BLN-PERSIST-Q95"):
        m = global_metrics[bid]
        print("GLOBAL", bid, json.dumps({
            "ap": round(m["ap"], 6), "auc": round(m["roc_auc"], 6),
            "brier": None if m["brier"] is None else round(m["brier"], 6),
            "ll": None if m["log_loss_unweighted"] is None else round(m["log_loss_unweighted"], 6),
            "thr": round(m["threshold"], 6), "f1": round(m["f1"], 6), "f2": round(m["f2"], 6),
            "prec": round(m["precision"], 6), "rec": round(m["recall"], 6),
            "cmean": round(m["per_cell_ap_summary"]["mean"], 6),
            "csd": round(m["per_cell_ap_summary"]["sd_sample"], 6),
        }))
    print("GLOBAL_CONST_CLIM:", json.dumps({
        "ap": round(const_met_global["ap"], 6), "auc": round(const_met_global["roc_auc"], 6),
        "brier": round(const_met_global["brier"], 6), "ll": round(const_met_global["log_loss_unweighted"], 6),
        "mean_prob": round(const_met_global["mean_predicted_prob"], 6),
    }))
    print("GLOBAL_PERSIST_Q95_GT1:", json.dumps({k: (round(v, 6) if isinstance(v, float) else v) for k, v in persist_q95_gt1_global.items()}))
    for bid in ("T11-BLN-CLIM", "T11-BLN-PERSIST", "T11-BLN-PERSIST-Q95"):
        sp = spatial_by_baseline[bid]
        print("SPATIAL", bid, json.dumps({
            "fold_ap": {f: round(sp["folds"][f]["ap"], 6) for f in FOLD_IDS},
            "mean_ap": round(sp["summary_4fold"]["ap"]["mean"], 6),
            "sd_ap": round(sp["summary_4fold"]["ap"]["sd_sample"], 6),
            "mlp_minus_ap": {f: round(v, 6) for f, v in sp["paired_vs_models"]["mlp_spat_minus_baseline_ap"]["by_fold"].items()},
            "cnn_minus_ap": {f: round(v, 6) for f, v in sp["paired_vs_models"]["cnn_spat_minus_baseline_ap"]["by_fold"].items()},
        }))


if __name__ == "__main__":
    main()
