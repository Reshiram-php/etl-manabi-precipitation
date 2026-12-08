from __future__ import annotations

import csv
import hashlib
import json
import platform
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = PROJECT_ROOT / "reports" / "task_13j_comparison"

T13I_DIR = PROJECT_ROOT / "reports" / "task_13i_training_matrix"
T13J1_DIR = PROJECT_ROOT / "reports" / "task_13j_audit"
T13J2_DIR = PROJECT_ROOT / "reports" / "task_13j_baselines"
BENCH_PATH = PROJECT_ROOT / "reports" / "task_13_benchmark" / "benchmark_results.json"

FOLD_IDS = ("B1", "B2", "B3", "B4")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def rel_path(path: Path) -> str:
    return path.resolve().relative_to(PROJECT_ROOT.resolve()).as_posix()


def f_beta(precision: float, recall: float, beta: float) -> float:
    b2 = beta * beta
    denom = b2 * precision + recall
    return float((1.0 + b2) * precision * recall / denom) if denom > 0.0 else 0.0


def parse_13j1c_per_cell_ap(md_path: Path) -> dict[str, dict[str, float]]:
    """Parse Section 6.1 table from TASK_13J_1C_VALIDATION_INFERENCE_AUDIT.md for macro cell AP & SD."""
    txt = md_path.read_text(encoding="utf-8")
    out: dict[str, dict[str, float]] = {}
    in_sec6 = False
    for line in txt.splitlines():
        if line.startswith("### 6.1"):
            in_sec6 = True
            continue
        if in_sec6 and line.startswith("## 7."):
            break
        if in_sec6 and line.strip().startswith("|") and "`T11-" in line:
            parts = [p.strip().strip("`") for p in line.strip().strip("|").split("|")]
            # Track | Run ID | Defined / Total | Pooled AP | Macro Cell Mean | Cell SD | Min | Q25 | Median | Q75 | Max | Macro - Pooled
            rid = parts[1]
            out[rid] = {
                "macro_cell_ap": float(parts[4]),
                "cell_ap_sd_sample": float(parts[5]),
                "cell_ap_min": float(parts[6]),
                "cell_ap_median": float(parts[8]),
                "cell_ap_max": float(parts[10]),
            }
    assert len(out) == 23, f"Expected 23 runs in 13J.1C Sec 6.1, got {len(out)}"
    return out


def parse_13j1d_bootstrap_l28(md_path: Path) -> tuple[dict[str, dict[str, str]], dict[str, dict[str, Any]]]:
    """Parse L=28 AP & ROC-AUC bootstrap CIs (Sec 5.1) and paired CNN-M - MLP-M intervals (Sec 8)."""
    txt = md_path.read_text(encoding="utf-8")
    l28: dict[str, dict[str, str]] = {}
    paired: dict[str, dict[str, Any]] = {}
    in_sec51 = False
    in_sec8 = False
    for line in txt.splitlines():
        if line.startswith("### 5.1"):
            in_sec51 = True
            continue
        if in_sec51 and line.startswith("### 5.2"):
            in_sec51 = False
        if line.startswith("## 8."):
            in_sec8 = True
            continue
        if in_sec8 and line.startswith("## 9."):
            in_sec8 = False
        if in_sec51 and line.strip().startswith("|") and "`T11-" in line:
            parts = [p.strip() for p in line.strip().strip("|").split("|")]
            rid = parts[0].strip("`")
            ap_m = re.search(r"\[([0-9.]+),\s*([0-9.]+)\]", parts[1])
            auc_m = re.search(r"\[([0-9.]+),\s*([0-9.]+)\]", parts[2])
            assert ap_m and auc_m, f"Failed parsing 13J.1D Sec 5.1 row for {rid}"
            l28[rid] = {
                "ap_ci_l28": f"[{ap_m.group(1)}, {ap_m.group(2)}]",
                "auc_ci_l28": f"[{auc_m.group(1)}, {auc_m.group(2)}]",
            }
        if in_sec8 and line.strip().startswith("|") and "T11-CNN-M" in line:
            parts = [p.strip() for p in line.strip().strip("|").split("|")]
            metric = "delta_ap" if "AP" in parts[0] else "delta_auc"
            blk_m = re.search(r"L\s*=\s*(\d+)", parts[1])
            ci_m = re.search(r"\[([+-]?[0-9.]+),\s*([+-]?[0-9.]+)\]", parts[5])
            if blk_m and ci_m:
                key = f"{metric}_L{blk_m.group(1)}"
                paired[key] = {
                    "observed_diff": float(parts[2].strip("`")),
                    "bootstrap_mean": float(parts[3].strip("`")),
                    "bootstrap_se": float(parts[4].strip("`")),
                    "ci_95": f"[{ci_m.group(1)}, {ci_m.group(2)}]",
                }
    assert len(l28) == 15, f"Expected 15 global runs in 13J.1D Sec 5.1, got {len(l28)}"
    assert len(paired) == 6, f"Expected 6 paired rows in 13J.1D Sec 8, got {len(paired)}"
    return l28, paired


def stats_summary(vals: list[float]) -> dict[str, float]:
    arr = np.asarray(vals, dtype=np.float64)
    return {
        "mean": float(np.mean(arr)),
        "sd_sample": float(np.std(arr, ddof=1)),
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
        "range": float(np.max(arr) - np.min(arr)),
    }


def write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, Any]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)


def main() -> None:
    t0 = time.time()
    started_utc = datetime.now(timezone.utc).isoformat()

    # Load authoritative existing artifacts (strictly read-only; zero test access)
    mr = json.loads((T13I_DIR / "matrix_results.json").read_text(encoding="utf-8"))
    rr = json.loads((T13I_DIR / "resource_runtime_summary.json").read_text(encoding="utf-8"))
    bln = json.loads((T13J2_DIR / "baseline_results.json").read_text(encoding="utf-8"))
    bench = json.loads(BENCH_PATH.read_text(encoding="utf-8"))

    per_cell_13j1c = parse_13j1c_per_cell_ap(T13J1_DIR / "TASK_13J_1C_VALIDATION_INFERENCE_AUDIT.md")
    boot_l28, paired_boot = parse_13j1d_bootstrap_l28(T13J1_DIR / "TASK_13J_1D_BOOTSTRAP_AND_CNN_AUDIT.md")

    # Load all 23 Task 13I run result.json files
    run_details: dict[str, dict[str, Any]] = {}
    for r in mr["runs"]:
        rid = r["run_id"]
        rj = json.loads((T13I_DIR / "runs" / rid / "result.json").read_text(encoding="utf-8"))
        run_details[rid] = rj

    # Reference baseline APs (Global Temporal)
    bln_g = bln["global_temporal"]["baselines"]
    clim_g_ap = float(bln_g["T11-BLN-CLIM"]["ap"])
    persist_g_ap = float(bln_g["T11-BLN-PERSIST"]["ap"])
    q95_g_ap = float(bln_g["T11-BLN-PERSIST-Q95"]["ap"])
    q95_g_auc = float(bln_g["T11-BLN-PERSIST-Q95"]["roc_auc"])

    # Pool classification mapping per Section 10
    POOL_MAP = {
        "T11-BLN-CLIM": ("P0", "Reference baseline"),
        "T11-BLN-PERSIST": ("P0", "Reference baseline"),
        "T11-BLN-PERSIST-Q95": ("P0", "Reference baseline"),
        "T11-MLP-M": ("P1", "Main candidate (global + spatial)"),
        "T11-CNN-M": ("P1", "Main candidate (global + spatial)"),
        "T11-MLP-S": ("P2", "CONDITIONAL — GLOBAL TEMPORAL EVIDENCE ONLY"),
        "T11-MLP-D": ("P2", "CONDITIONAL — GLOBAL TEMPORAL EVIDENCE ONLY"),
        "T11-CNN-S": ("P2", "CONDITIONAL — GLOBAL TEMPORAL EVIDENCE ONLY"),
        "T11-MLP-M-LR3E4": ("P2", "CONDITIONAL — GLOBAL TEMPORAL EVIDENCE ONLY"),
        "T11-MLP-M-LR3E3": ("P2", "CONDITIONAL — GLOBAL TEMPORAL EVIDENCE ONLY"),
        "T11-CNN-M-LR3E4": ("P2", "CONDITIONAL — GLOBAL TEMPORAL EVIDENCE ONLY"),
        "T11-CNN-M-LR3E3": ("P2", "CONDITIONAL — GLOBAL TEMPORAL EVIDENCE ONLY"),
        "T11-CNN-M-CENTER": ("Diagnostic", "Diagnostic ablation only"),
        "T11-CNN-M-NOMASK": ("Diagnostic", "Diagnostic ablation only (omits required mask)"),
        "T11-MLP-STAB-S43": ("Seed replica", "Stability diagnostic only (not selectable)"),
        "T11-MLP-STAB-S44": ("Seed replica", "Stability diagnostic only (not selectable)"),
        "T11-CNN-STAB-S43": ("Seed replica", "Stability diagnostic only (not selectable)"),
        "T11-CNN-STAB-S44": ("Seed replica", "Stability diagnostic only (not selectable)"),
    }

    # --- 1. Global Temporal Scorecard (18 rows) ---
    global_rows: list[dict[str, Any]] = []
    for bid in ("T11-BLN-CLIM", "T11-BLN-PERSIST", "T11-BLN-PERSIST-Q95"):
        m = bln_g[bid]
        pool, role = POOL_MAP[bid]
        global_rows.append({
            "entity_id": bid,
            "pool": pool,
            "role": role,
            "family": "Baseline",
            "architecture": bid,
            "seed": "deterministic",
            "parameters": 0,
            "ap": m["ap"],
            "ap_ci_l28": "N/A — not persisted",
            "delta_ap_vs_persist_q95": m["ap"] - q95_g_ap,
            "delta_ap_vs_clim": m["ap"] - clim_g_ap,
            "roc_auc": m["roc_auc"],
            "auc_ci_l28": "N/A — not persisted",
            "macro_cell_ap": m["per_cell_ap_summary"]["mean"],
            "cell_ap_sd_sample": m["per_cell_ap_summary"]["sd_sample"],
            "threshold": m["threshold"],
            "precision": m["precision"],
            "recall": m["recall"],
            "f1": m["f1"],
            "f2": m["f2"],
            "brier": "N/A" if m["brier"] is None else m["brier"],
            "log_loss_unweighted": "N/A" if m["log_loss_unweighted"] is None else m["log_loss_unweighted"],
            "evidence_source": "reports/task_13j_baselines/baseline_results.json",
        })

    global_neural_ids = [r["run_id"] for r in mr["runs"] if r["scope"] == "global_train"]
    assert len(global_neural_ids) == 15
    for rid in global_neural_ids:
        rj = run_details[rid]
        cfg = rj["config"]
        vm = rj["summary"]["best_validation_metrics"]
        pc = per_cell_13j1c[rid]
        bt = boot_l28[rid]
        pool, role = POOL_MAP[rid]
        prec = float(vm["precision"])
        rec = float(vm["recall"])
        f2_val = f_beta(prec, rec, 2.0)
        global_rows.append({
            "entity_id": rid,
            "pool": pool,
            "role": role,
            "family": cfg["family"],
            "architecture": f"{cfg['model']} ({cfg['input_mode']})",
            "seed": cfg["seed"],
            "parameters": cfg["parameters"],
            "ap": vm["average_precision"],
            "ap_ci_l28": bt["ap_ci_l28"],
            "delta_ap_vs_persist_q95": float(vm["average_precision"]) - q95_g_ap,
            "delta_ap_vs_clim": float(vm["average_precision"]) - clim_g_ap,
            "roc_auc": vm["roc_auc"],
            "auc_ci_l28": bt["auc_ci_l28"],
            "macro_cell_ap": pc["macro_cell_ap"],
            "cell_ap_sd_sample": pc["cell_ap_sd_sample"],
            "threshold": vm["threshold"],
            "precision": prec,
            "recall": rec,
            "f1": vm["f1"],
            "f2": f2_val,
            "brier": vm["brier"],
            "log_loss_unweighted": vm["log_loss_unweighted"],
            "evidence_source": f"reports/task_13i_training_matrix/runs/{rid}/result.json; TASK_13J_1C; TASK_13J_1D",
        })

    write_csv(OUT_DIR / "global_temporal_scorecard.csv", list(global_rows[0].keys()), global_rows)

    # --- 2. Spatial Protocol C Scorecard (20 fold rows + 5 family summary rows) ---
    bln_sp = bln["spatial_protocol_c"]["baselines"]
    spatial_rows: list[dict[str, Any]] = []
    # Fold-level metadata from CLIM baseline (authoritative verified values from 13J.2B / 13J.3A-R)
    fold_clim_ref = {
        f: {
            "actual_validation_prevalence": bln_sp["T11-BLN-CLIM"]["folds"][f]["actual_prevalence"],
            "clim_pooled_ap": bln_sp["T11-BLN-CLIM"]["folds"][f]["ap"],
            "clim_mean_predicted_score": bln_sp["T11-BLN-CLIM"]["folds"][f]["mean_predicted_prob"],
            "persist_q95_ap": bln_sp["T11-BLN-PERSIST-Q95"]["folds"][f]["ap"],
            "mlp_spat_ap": float(run_details[f"T11-MLP-SPAT-{f}"]["summary"]["best_validation_ap"]),
            "cnn_spat_ap": float(run_details[f"T11-CNN-SPAT-{f}"]["summary"]["best_validation_ap"]),
        }
        for f in FOLD_IDS
    }

    spatial_family_aps: dict[str, list[float]] = {
        k: [] for k in ("T11-BLN-CLIM", "T11-BLN-PERSIST", "T11-BLN-PERSIST-Q95", "MLP-SPAT", "CNN-SPAT")
    }
    spatial_family_aucs: dict[str, list[float]] = {k: [] for k in spatial_family_aps}

    for fid in FOLD_IDS:
        fref = fold_clim_ref[fid]
        # 3 baselines
        for bid in ("T11-BLN-CLIM", "T11-BLN-PERSIST", "T11-BLN-PERSIST-Q95"):
            m = bln_sp[bid]["folds"][fid]
            spatial_family_aps[bid].append(float(m["ap"]))
            spatial_family_aucs[bid].append(float(m["roc_auc"]))
            spatial_rows.append({
                "row_type": "fold",
                "family": bid,
                "fold": fid,
                "n_samples": m["n_samples"],
                "positives": m["positives"],
                "actual_validation_prevalence": fref["actual_validation_prevalence"],
                "clim_pooled_ap": fref["clim_pooled_ap"],
                "clim_mean_predicted_score": fref["clim_mean_predicted_score"],
                "ap": m["ap"],
                "roc_auc": m["roc_auc"],
                "macro_cell_ap": m["per_cell_ap_summary"]["mean"],
                "threshold": m["threshold"],
                "precision": m["precision"],
                "recall": m["recall"],
                "f1": m["f1"],
                "f2": m["f2"],
                "brier": "N/A" if m["brier"] is None else m["brier"],
                "log_loss_unweighted": "N/A" if m["log_loss_unweighted"] is None else m["log_loss_unweighted"],
                "delta_ap_vs_persist_q95": float(m["ap"]) - fref["persist_q95_ap"],
                "delta_ap_cnn_minus_mlp": "N/A",
                "bootstrap_ci": "N/A — prohibited for 4 spatial folds",
                "flag": "degenerate_all_positive_thr" if bid == "T11-BLN-CLIM" else "",
                "evidence_source": "reports/task_13j_baselines/baseline_results.json",
            })
        # MLP-SPAT and CNN-SPAT
        for fam, prefix in [("MLP-SPAT", "T11-MLP-SPAT"), ("CNN-SPAT", "T11-CNN-SPAT")]:
            rid = f"{prefix}-{fid}"
            rj = run_details[rid]
            vm = rj["summary"]["best_validation_metrics"]
            pc = per_cell_13j1c[rid]
            ap_v = float(vm["average_precision"])
            auc_v = float(vm["roc_auc"])
            prec_v = float(vm["precision"])
            rec_v = float(vm["recall"])
            f2_v = f_beta(prec_v, rec_v, 2.0)
            spatial_family_aps[fam].append(ap_v)
            spatial_family_aucs[fam].append(auc_v)
            d_q95 = ap_v - fref["persist_q95_ap"]
            d_cm = fref["cnn_spat_ap"] - fref["mlp_spat_ap"]
            flags = []
            if d_q95 < 0.001:
                flags.append("near_zero_margin_vs_persist_q95")
            if fam == "CNN-SPAT" and d_cm < 0.0:
                flags.append("negative_cnn_minus_mlp_ap")
            if rid == "T11-MLP-SPAT-B2":
                flags.append("min_delta_1e-4_submax_epoch1_saved")
            spatial_rows.append({
                "row_type": "fold",
                "family": fam,
                "fold": fid,
                "n_samples": rj["summary"]["total_validation_samples"],
                "positives": bln_sp["T11-BLN-CLIM"]["folds"][fid]["positives"],
                "actual_validation_prevalence": fref["actual_validation_prevalence"],
                "clim_pooled_ap": fref["clim_pooled_ap"],
                "clim_mean_predicted_score": fref["clim_mean_predicted_score"],
                "ap": ap_v,
                "roc_auc": auc_v,
                "macro_cell_ap": pc["macro_cell_ap"],
                "threshold": vm["threshold"],
                "precision": prec_v,
                "recall": rec_v,
                "f1": vm["f1"],
                "f2": f2_v,
                "brier": vm["brier"],
                "log_loss_unweighted": vm["log_loss_unweighted"],
                "delta_ap_vs_persist_q95": d_q95,
                "delta_ap_cnn_minus_mlp": d_cm if fam == "CNN-SPAT" else "N/A",
                "bootstrap_ci": "N/A — prohibited for 4 spatial folds",
                "flag": "; ".join(flags),
                "evidence_source": f"reports/task_13i_training_matrix/runs/{rid}/result.json; TASK_13J_1C",
            })

    # Append 4-fold summary rows
    for fam in ("T11-BLN-CLIM", "T11-BLN-PERSIST", "T11-BLN-PERSIST-Q95", "MLP-SPAT", "CNN-SPAT"):
        s_ap = stats_summary(spatial_family_aps[fam])
        s_auc = stats_summary(spatial_family_aucs[fam])
        d_q95_list = [spatial_family_aps[fam][i] - spatial_family_aps["T11-BLN-PERSIST-Q95"][i] for i in range(4)]
        d_cm_list = [spatial_family_aps["CNN-SPAT"][i] - spatial_family_aps["MLP-SPAT"][i] for i in range(4)]
        spatial_rows.append({
            "row_type": "summary_4fold",
            "family": fam,
            "fold": "MEAN_4FOLDS",
            "n_samples": 250088,
            "positives": 9485,
            "actual_validation_prevalence": "0.035383-0.040895 (fold range)",
            "clim_pooled_ap": "0.035383-0.040907 (fold range)",
            "clim_mean_predicted_score": "0.050008-0.050014 (fold range)",
            "ap": s_ap["mean"],
            "roc_auc": s_auc["mean"],
            "macro_cell_ap": "see fold rows",
            "threshold": "fold-specific",
            "precision": "see fold rows",
            "recall": "see fold rows",
            "f1": "see fold rows",
            "f2": "see fold rows",
            "brier": "N/A" if fam in ("T11-BLN-PERSIST", "T11-BLN-PERSIST-Q95") else "see fold rows",
            "log_loss_unweighted": "N/A" if fam in ("T11-BLN-PERSIST", "T11-BLN-PERSIST-Q95") else "see fold rows",
            "delta_ap_vs_persist_q95": float(np.mean(d_q95_list)),
            "delta_ap_cnn_minus_mlp": float(np.mean(d_cm_list)) if fam == "CNN-SPAT" else "N/A",
            "bootstrap_ci": "N/A — prohibited for 4 spatial folds",
            "flag": f"ap_sd={s_ap['sd_sample']:.6f}; ap_min={s_ap['min']:.6f}; ap_max={s_ap['max']:.6f}; ap_range={s_ap['range']:.6f}",
            "evidence_source": "derived from B1-B4 fold rows (unweighted arithmetic mean)",
        })

    write_csv(OUT_DIR / "spatial_protocol_c_scorecard.csv", list(spatial_rows[0].keys()), spatial_rows)

    # --- 3. Seed Stability Scorecard (MLP-M and CNN-M, seeds 42/43/44) ---
    seed_groups = {
        "MLP-M": ["T11-MLP-M", "T11-MLP-STAB-S43", "T11-MLP-STAB-S44"],
        "CNN-M": ["T11-CNN-M", "T11-CNN-STAB-S43", "T11-CNN-STAB-S44"],
    }
    seed_rows: list[dict[str, Any]] = []
    seed_ap_sd: dict[str, float] = {}
    seed_ap_range: dict[str, float] = {}
    for fam, rids in seed_groups.items():
        for metric_name, extractor in [
            ("ap", lambda rid: float(run_details[rid]["summary"]["best_validation_metrics"]["average_precision"])),
            ("roc_auc", lambda rid: float(run_details[rid]["summary"]["best_validation_metrics"]["roc_auc"])),
            ("f1", lambda rid: float(run_details[rid]["summary"]["best_validation_metrics"]["f1"])),
            ("f2", lambda rid: f_beta(
                float(run_details[rid]["summary"]["best_validation_metrics"]["precision"]),
                float(run_details[rid]["summary"]["best_validation_metrics"]["recall"]),
                2.0,
            )),
            ("brier", lambda rid: float(run_details[rid]["summary"]["best_validation_metrics"]["brier"])),
            ("log_loss_unweighted", lambda rid: float(run_details[rid]["summary"]["best_validation_metrics"]["log_loss_unweighted"])),
            ("macro_cell_ap", lambda rid: float(per_cell_13j1c[rid]["macro_cell_ap"])),
        ]:
            vals = [extractor(rid) for rid in rids]
            st = stats_summary(vals)
            if metric_name == "ap":
                seed_ap_sd[fam] = st["sd_sample"]
                seed_ap_range[fam] = st["range"]
            seed_rows.append({
                "family": fam,
                "metric": metric_name,
                "seed_42": vals[0],
                "seed_43": vals[1],
                "seed_44": vals[2],
                "mean": st["mean"],
                "sd_sample_ddof1": st["sd_sample"],
                "min": st["min"],
                "max": st["max"],
                "range": st["range"],
                "note": "Descriptive 3-seed stability only; seed 42 is fixed reference (D11.8)" + (
                    "; S43 affected by min_delta=1e-4" if fam == "MLP-M" else ""
                ),
                "evidence_source": f"reports/task_13i_training_matrix/runs/{{{','.join(rids)}}}/result.json; TASK_13J_1C",
            })

    write_csv(OUT_DIR / "seed_stability_scorecard.csv", list(seed_rows[0].keys()), seed_rows)

    # --- 4. Architecture, Ablation & Sensitivity Scorecard ---
    ablation_specs = [
        ("Architecture capacity (MLP)", "T11-MLP-S", "T11-MLP-M", "Small [64,32] vs Reference [128,64]"),
        ("Architecture capacity (MLP)", "T11-MLP-D", "T11-MLP-M", "Deep [128,128,64] vs Reference [128,64]"),
        ("Architecture capacity (CNN)", "T11-CNN-S", "T11-CNN-M", "Small [24,48,48] vs Reference [32,64,64]"),
        ("Architecture family (Ref)", "T11-CNN-M", "T11-MLP-M", "Spatial CNN-M vs Tabular MLP-M (seed 42)"),
        ("Context ablation (Diagnostic)", "T11-CNN-M-CENTER", "T11-CNN-M", "Center-only zeroed context vs full 7x7 patch"),
        ("Mask ablation (Diagnostic)", "T11-CNN-M-NOMASK", "T11-CNN-M", "7-ch no-mask vs 14-ch with required mask (D11.5)"),
        ("LR sensitivity (MLP)", "T11-MLP-M-LR3E4", "T11-MLP-M", "LR 3e-4 vs Reference 1e-3"),
        ("LR sensitivity (MLP)", "T11-MLP-M-LR3E3", "T11-MLP-M", "LR 3e-3 vs Reference 1e-3"),
        ("LR sensitivity (CNN)", "T11-CNN-M-LR3E4", "T11-CNN-M", "LR 3e-4 vs Reference 1e-3"),
        ("LR sensitivity (CNN)", "T11-CNN-M-LR3E3", "T11-CNN-M", "LR 3e-3 vs Reference 1e-3"),
        ("Seed replication (MLP)", "T11-MLP-STAB-S43", "T11-MLP-M", "Seed 43 vs Reference Seed 42 (not selectable)"),
        ("Seed replication (MLP)", "T11-MLP-STAB-S44", "T11-MLP-M", "Seed 44 vs Reference Seed 42 (not selectable)"),
        ("Seed replication (CNN)", "T11-CNN-STAB-S43", "T11-CNN-M", "Seed 43 vs Reference Seed 42 (not selectable)"),
        ("Seed replication (CNN)", "T11-CNN-STAB-S44", "T11-CNN-M", "Seed 44 vs Reference Seed 42 (not selectable)"),
    ]
    ablation_rows: list[dict[str, Any]] = []
    for cat, var_id, ref_id, desc in ablation_specs:
        v_vm = run_details[var_id]["summary"]["best_validation_metrics"]
        r_vm = run_details[ref_id]["summary"]["best_validation_metrics"]
        v_ap, r_ap = float(v_vm["average_precision"]), float(r_vm["average_precision"])
        v_auc, r_auc = float(v_vm["roc_auc"]), float(r_vm["roc_auc"])
        ablation_rows.append({
            "comparison_category": cat,
            "variant_id": var_id,
            "reference_id": ref_id,
            "description": desc,
            "variant_params": run_details[var_id]["config"]["parameters"],
            "reference_params": run_details[ref_id]["config"]["parameters"],
            "variant_ap": v_ap,
            "reference_ap": r_ap,
            "delta_ap": v_ap - r_ap,
            "variant_roc_auc": v_auc,
            "reference_roc_auc": r_auc,
            "delta_roc_auc": v_auc - r_auc,
            "variant_f1": float(v_vm["f1"]),
            "reference_f1": float(r_vm["f1"]),
            "variant_wall_seconds": run_details[var_id]["summary"]["total_wall_seconds"],
            "reference_wall_seconds": run_details[ref_id]["summary"]["total_wall_seconds"],
            "evidence_source": f"reports/task_13i_training_matrix/runs/{{{var_id},{ref_id}}}/result.json",
        })

    write_csv(OUT_DIR / "architecture_ablation_scorecard.csv", list(ablation_rows[0].keys()), ablation_rows)

    # --- 5. Compute Cost & Operational Complexity Scorecard (All 23 neural runs + 3 baselines) ---
    compute_rows: list[dict[str, Any]] = []
    for bid in ("T11-BLN-CLIM", "T11-BLN-PERSIST", "T11-BLN-PERSIST-Q95"):
        compute_rows.append({
            "entity_id": bid,
            "scope": "global_and_spatial_eval_only",
            "family": "Baseline",
            "architecture": bid,
            "input_tensor_shape": "scalar (cell_id or lag d-1)",
            "parameters": 0,
            "checkpoint_size_bytes": 0,
            "epochs_completed": 0,
            "best_epoch": 0,
            "measured_wall_seconds": "4.267 (all 3 baselines combined in Task 13J.2B)",
            "seconds_per_epoch": "N/A",
            "train_samples_per_second": "N/A — no training",
            "validation_samples_per_second": "N/A — deterministic array ops",
            "peak_gpu_allocated_mib": 0.0,
            "peak_gpu_reserved_mib": 0.0,
            "main_process_peak_ram_mib": "N/A — not separately logged",
            "measurement_type": "Measured (Task 13J.2B CPU)",
            "evidence_source": "reports/task_13j_baselines/execution_audit.json",
        })

    for r in mr["runs"]:
        rid = r["run_id"]
        rj = run_details[rid]
        cfg = rj["config"]
        s = rj["summary"]
        fam = cfg["family"]
        in_shape = "(B, 7)" if fam == "MLP" else ("(B, 7, 7, 7)" if cfg["input_mode"] == "no_mask" else "(B, 14, 7, 7)")
        compute_rows.append({
            "entity_id": rid,
            "scope": cfg["scope"] if cfg["fold"] is None else f"fold_{cfg['fold']}",
            "family": fam,
            "architecture": f"{cfg['model']} ({cfg['input_mode']})",
            "input_tensor_shape": in_shape,
            "parameters": cfg["parameters"],
            "checkpoint_size_bytes": s["checkpoint"]["size_bytes"],
            "epochs_completed": s["epochs_completed"],
            "best_epoch": s["best_epoch"],
            "measured_wall_seconds": round(float(s["total_wall_seconds"]), 3),
            "seconds_per_epoch": round(float(s["total_wall_seconds"]) / int(s["epochs_completed"]), 3),
            "train_samples_per_second": round(float(s["train_samples_per_second"]), 2),
            "validation_samples_per_second": round(float(s["validation_samples_per_second"]), 2),
            "peak_gpu_allocated_mib": round(float(s["peak_gpu_allocated_mib"]), 3),
            "peak_gpu_reserved_mib": round(float(s["peak_gpu_reserved_mib"]), 3),
            "main_process_peak_ram_mib": round(float(s["main_process_peak_mib"]), 2),
            "measurement_type": "Measured (Task 13I GTX 1050 Ti)",
            "evidence_source": f"reports/task_13i_training_matrix/runs/{rid}/result.json",
        })

    write_csv(OUT_DIR / "compute_cost_scorecard.csv", list(compute_rows[0].keys()), compute_rows)

    # --- 6. Candidate Gate Audit (G1-G6) ---
    ref_mlp_ap = float(run_details["T11-MLP-M"]["summary"]["best_validation_ap"])
    ref_mlp_auc = float(run_details["T11-MLP-M"]["summary"]["best_validation_metrics"]["roc_auc"])
    ref_mlp_params = int(run_details["T11-MLP-M"]["config"]["parameters"])
    ref_mlp_wall = float(run_details["T11-MLP-M"]["summary"]["total_wall_seconds"])

    ref_cnn_ap = float(run_details["T11-CNN-M"]["summary"]["best_validation_ap"])
    ref_cnn_auc = float(run_details["T11-CNN-M"]["summary"]["best_validation_metrics"]["roc_auc"])
    ref_cnn_params = int(run_details["T11-CNN-M"]["config"]["parameters"])
    ref_cnn_wall = float(run_details["T11-CNN-M"]["summary"]["total_wall_seconds"])

    gate_rows: list[dict[str, Any]] = []
    for row in global_rows:
        eid = row["entity_id"]
        pool = row["pool"]
        fam = row["family"]
        ap = float(row["ap"])
        auc = float(row["roc_auc"])
        params = int(row["parameters"])

        if pool in ("P0", "Diagnostic", "Seed replica"):
            gate_rows.append({
                "entity_id": eid,
                "pool": pool,
                "eligible_candidate": False,
                "g1_beats_all_baselines": "N/A" if pool == "P0" else (ap > q95_g_ap and auc > q95_g_auc),
                "g2_roc_auc_guardrail": "N/A",
                "g3_p2_advancement": "N/A",
                "g4_spatial_evidence": "Protocol C evaluated" if pool == "P0" else "Global only",
                "shortlist_decision": "NON-CANDIDATE",
                "rationale": row["role"],
            })
            continue

        g1 = (ap > q95_g_ap) and (ap > persist_g_ap) and (ap > clim_g_ap) and (auc > q95_g_auc)
        if pool == "P1":
            gate_rows.append({
                "entity_id": eid,
                "pool": pool,
                "eligible_candidate": True,
                "g1_beats_all_baselines": "PASS" if g1 else "FAIL",
                "g2_roc_auc_guardrail": "PASS (family reference)",
                "g3_p2_advancement": "N/A (P1 reference)",
                "g4_spatial_evidence": "P1 — SPATIALLY EVALUATED (B1-B4)",
                "shortlist_decision": "SHORTLISTED (P1 — SPATIALLY EVALUATED)",
                "rationale": (
                    "Passes G1 on global + 4/4 spatial folds (B3 near-tie +0.000194 vs PERSIST-Q95 flagged); 3-seed SD=0.000473; lowest neural compute cost."
                    if eid == "T11-MLP-M"
                    else "Passes G1 on global + 4/4 spatial folds; paired L=28 delta AP vs MLP-M [+0.0073, +0.0320]; 3-seed SD=0.003062; B4 CNN-MLP=-0.000422 flagged."
                ),
            })
        else:
            # P2 candidate
            is_mlp = fam == "MLP"
            r_ap = ref_mlp_ap if is_mlp else ref_cnn_ap
            r_auc = ref_mlp_auc if is_mlp else ref_cnn_auc
            r_sd = seed_ap_sd["MLP-M"] if is_mlp else seed_ap_sd["CNN-M"]
            r_params = ref_mlp_params if is_mlp else ref_cnn_params
            r_wall = ref_mlp_wall if is_mlp else ref_cnn_wall
            v_wall = float(run_details[eid]["summary"]["total_wall_seconds"])
            d_ap = ap - r_ap
            d_auc = auc - r_auc

            g2_str = "WARNING — MANDATORY REVIEW (ROC-AUC drop > 0.010)" if d_auc < -0.010 else "PASS"
            g3_perf = d_ap > r_sd
            g3_eff = (params < r_params) and (v_wall < r_wall) and (ap >= r_ap) and (auc >= r_auc)
            if g3_perf and g3_eff:
                g3_str = f"PASS (perf +{d_ap:.6f} > SD {r_sd:.6f} & efficiency)"
            elif g3_perf:
                g3_str = f"PASS (perf +{d_ap:.6f} > SD {r_sd:.6f}; wall {v_wall:.1f}s vs {r_wall:.1f}s)"
            elif g3_eff:
                g3_str = "PASS (efficiency)"
            else:
                g3_str = f"FAIL (delta AP {d_ap:+.6f} <= SD {r_sd:.6f}; eff_check=False)"

            if eid == "T11-MLP-S":
                decision = "SHORTLISTED (P2 — CONDITIONAL)"
                rat = (
                    f"Selected as single conditional P2 slot: passes G1, G2 (zero warnings), and G3 performance "
                    f"(+{d_ap:.6f} = +2.83x MLP-M 3-seed SD) with 71.9% fewer parameters (2,625 vs 9,345); lacks spatial B1-B4 and multi-seed evidence."
                )
            elif eid == "T11-CNN-M-LR3E3":
                decision = "NOT SHORTLISTED (G2 WARNING + COST)"
                rat = (
                    f"Passes G3 performance (+{d_ap:.6f} = +1.12x CNN-M 3-seed SD), but triggers G2 mandatory review "
                    f"(ROC-AUC {d_auc:+.6f}), incurs +55.6% training wall time (2,268s, 17 epochs), and lacks spatial/multi-seed evidence."
                )
            elif eid == "T11-MLP-M-LR3E3":
                decision = "NOT SHORTLISTED (DOMINATED BY T11-MLP-S)"
                rat = (
                    f"Passes G3 performance (+{d_ap:.6f} = +1.41x MLP-M 3-seed SD) without G2 warning, but achieves smaller AP gain "
                    f"and uses 3.56x more parameters than T11-MLP-S; single conditional P2 slot allocated to T11-MLP-S."
                )
            elif eid == "T11-CNN-S":
                decision = "NOT SHORTLISTED (FAILS LITERAL G3)"
                rat = (
                    f"Strong runner-up (+{d_ap:.6f} AP, +{d_auc:.6f} ROC-AUC, 40.4% fewer params), but delta AP (+0.001450) <= CNN-M 3-seed SD "
                    f"(0.003062) and measured wall time (1,491.8s) slightly exceeds CNN-M (1,457.9s) due to CPU patch-extraction bottleneck."
                )
            else:
                decision = "NOT SHORTLISTED (FAILS G3)"
                rat = f"Does not exceed family reference AP ({d_ap:+.6f}); no efficiency or performance justification to advance."

            gate_rows.append({
                "entity_id": eid,
                "pool": pool,
                "eligible_candidate": True,
                "g1_beats_all_baselines": "PASS" if g1 else "FAIL",
                "g2_roc_auc_guardrail": g2_str,
                "g3_p2_advancement": g3_str,
                "g4_spatial_evidence": "CONDITIONAL — GLOBAL TEMPORAL EVIDENCE ONLY",
                "shortlist_decision": decision,
                "rationale": rat,
            })

    write_csv(OUT_DIR / "candidate_gate_audit.csv", list(gate_rows[0].keys()), gate_rows)

    # --- 7. candidate_shortlist.json ---
    shortlist_payload = {
        "task": "Task 13J.3B — Candidate Comparison, Evidence Scorecards and Shortlisting",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "final_production_winner_declared": False,
        "test_set_sealed": True,
        "shortlist_count": 3,
        "candidates": [
            {
                "candidate_id": "T11-MLP-M",
                "status": "P1 — SPATIALLY EVALUATED",
                "family": "MLP",
                "seed": 42,
                "parameters": 9345,
                "global_temporal": {
                    "ap": ref_mlp_ap,
                    "ap_ci_l28": boot_l28["T11-MLP-M"]["ap_ci_l28"],
                    "delta_ap_vs_persist_q95": ref_mlp_ap - q95_g_ap,
                    "roc_auc": ref_mlp_auc,
                    "macro_cell_ap": per_cell_13j1c["T11-MLP-M"]["macro_cell_ap"],
                },
                "spatial_protocol_c": {
                    "fold_aps": dict(zip(FOLD_IDS, spatial_family_aps["MLP-SPAT"])),
                    "mean_ap_4fold": stats_summary(spatial_family_aps["MLP-SPAT"])["mean"],
                    "sd_ap_4fold": stats_summary(spatial_family_aps["MLP-SPAT"])["sd_sample"],
                    "paired_vs_persist_q95_by_fold": {
                        f: spatial_family_aps["MLP-SPAT"][i] - spatial_family_aps["T11-BLN-PERSIST-Q95"][i]
                        for i, f in enumerate(FOLD_IDS)
                    },
                },
                "seed_stability_42_43_44": {
                    "ap_mean": stats_summary([float(run_details[r]["summary"]["best_validation_ap"]) for r in seed_groups["MLP-M"]])["mean"],
                    "ap_sd_sample": seed_ap_sd["MLP-M"],
                    "ap_range": seed_ap_range["MLP-M"],
                },
                "measured_compute": {
                    "wall_seconds": ref_mlp_wall,
                    "checkpoint_bytes": run_details["T11-MLP-M"]["summary"]["checkpoint"]["size_bytes"],
                },
                "limitations": [
                    "Near-zero margin over T11-BLN-PERSIST-Q95 on Spatial fold B3 (+0.000194).",
                    "Raw probabilities uncalibrated (Brier 0.1680, LogLoss 0.4845 vs CLIM 0.0360 / 0.1610).",
                    "Two related runs (T11-MLP-SPAT-B2, T11-MLP-STAB-S43) affected by min_delta=1e-4 gating.",
                    "Protocol C validation evaluates permitted train_cell_positions, not unseen geographic blocks.",
                ],
            },
            {
                "candidate_id": "T11-CNN-M",
                "status": "P1 — SPATIALLY EVALUATED",
                "family": "CNN",
                "seed": 42,
                "parameters": 72289,
                "global_temporal": {
                    "ap": ref_cnn_ap,
                    "ap_ci_l28": boot_l28["T11-CNN-M"]["ap_ci_l28"],
                    "delta_ap_vs_persist_q95": ref_cnn_ap - q95_g_ap,
                    "paired_delta_ap_vs_mlp_m_l28": paired_boot["delta_ap_L28"],
                    "roc_auc": ref_cnn_auc,
                    "macro_cell_ap": per_cell_13j1c["T11-CNN-M"]["macro_cell_ap"],
                },
                "spatial_protocol_c": {
                    "fold_aps": dict(zip(FOLD_IDS, spatial_family_aps["CNN-SPAT"])),
                    "mean_ap_4fold": stats_summary(spatial_family_aps["CNN-SPAT"])["mean"],
                    "sd_ap_4fold": stats_summary(spatial_family_aps["CNN-SPAT"])["sd_sample"],
                    "paired_vs_persist_q95_by_fold": {
                        f: spatial_family_aps["CNN-SPAT"][i] - spatial_family_aps["T11-BLN-PERSIST-Q95"][i]
                        for i, f in enumerate(FOLD_IDS)
                    },
                    "paired_vs_mlp_spat_by_fold": {
                        f: spatial_family_aps["CNN-SPAT"][i] - spatial_family_aps["MLP-SPAT"][i]
                        for i, f in enumerate(FOLD_IDS)
                    },
                },
                "seed_stability_42_43_44": {
                    "ap_mean": stats_summary([float(run_details[r]["summary"]["best_validation_ap"]) for r in seed_groups["CNN-M"]])["mean"],
                    "ap_sd_sample": seed_ap_sd["CNN-M"],
                    "ap_range": seed_ap_range["CNN-M"],
                },
                "measured_compute": {
                    "wall_seconds": ref_cnn_wall,
                    "checkpoint_bytes": run_details["T11-CNN-M"]["summary"]["checkpoint"]["size_bytes"],
                },
                "limitations": [
                    "Slightly below MLP-SPAT on fold B4 (-0.000422 AP) and high cross-fold AP dispersion (SD 0.0285).",
                    "6.5x higher cross-seed AP SD than MLP-M (0.003062 vs 0.000473).",
                    "~10.8x higher measured training wall time than MLP-M (1,457.9s vs 135.0s) and requires 7x7 spatial patch + mask pipeline.",
                    "Attempt 1 terminated during Epoch 1 with no logged crash reason (Attempt 2 verified clean in Task 13J.1A).",
                    "Raw probabilities uncalibrated (Brier 0.1758, LogLoss 0.5135).",
                ],
            },
            {
                "candidate_id": "T11-MLP-S",
                "status": "P2 — CONDITIONAL — GLOBAL TEMPORAL EVIDENCE ONLY",
                "family": "MLP",
                "seed": 42,
                "parameters": 2625,
                "global_temporal": {
                    "ap": float(run_details["T11-MLP-S"]["summary"]["best_validation_ap"]),
                    "ap_ci_l28": boot_l28["T11-MLP-S"]["ap_ci_l28"],
                    "delta_ap_vs_persist_q95": float(run_details["T11-MLP-S"]["summary"]["best_validation_ap"]) - q95_g_ap,
                    "delta_ap_vs_mlp_m": float(run_details["T11-MLP-S"]["summary"]["best_validation_ap"]) - ref_mlp_ap,
                    "roc_auc": float(run_details["T11-MLP-S"]["summary"]["best_validation_metrics"]["roc_auc"]),
                    "macro_cell_ap": per_cell_13j1c["T11-MLP-S"]["macro_cell_ap"],
                },
                "spatial_protocol_c": "NOT EVALUATED — requires separate explicit authorization",
                "seed_stability_42_43_44": "NOT EVALUATED — single seed (42) only",
                "measured_compute": {
                    "wall_seconds": float(run_details["T11-MLP-S"]["summary"]["total_wall_seconds"]),
                    "checkpoint_bytes": run_details["T11-MLP-S"]["summary"]["checkpoint"]["size_bytes"],
                },
                "limitations": [
                    "CONDITIONAL — GLOBAL TEMPORAL EVIDENCE ONLY: zero Spatial Protocol C (B1-B4) evaluation.",
                    "Single-seed (42) only; cross-seed variance unmeasured.",
                    "Total wall time (153.3s, 10 epochs) slightly exceeded MLP-M (135.0s, 9 epochs) despite 71.9% fewer parameters.",
                    "Raw probabilities uncalibrated (Brier 0.1684, LogLoss 0.4782).",
                ],
            },
        ],
        "notable_non_shortlisted_p2_candidates": {
            "T11-CNN-M-LR3E3": "Passed G3 performance (+0.003438 > 0.003062 SD), but triggered Gate G2 mandatory warning (ROC-AUC -0.017901), +55.6% wall time (2,267.7s), single-seed, no spatial folds.",
            "T11-CNN-S": "Fewer params (43,113) and higher AP/AUC than CNN-M (+0.001450 AP, +0.003401 AUC), but did not pass literal G3 performance (<= 0.003062 SD) or literal G3 wall-time efficiency (1,491.8s > 1,457.9s).",
            "T11-MLP-M-LR3E3": "Passed G3 performance (+0.000668 > 0.000473 SD) without G2 warning, but dominated by T11-MLP-S on AP, F1, F2, macro cell AP, and parameter count.",
        },
    }
    (OUT_DIR / "candidate_shortlist.json").write_text(
        json.dumps(shortlist_payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    # --- 8. source_evidence_register.json ---
    source_paths = [
        PROJECT_ROOT / "reports" / "task_11_experimental_design.md",
        PROJECT_ROOT / "reports" / "task_11_decisions.md",
        PROJECT_ROOT / "reports" / "task_11_experiment_matrix.csv",
        BENCH_PATH,
        T13I_DIR / "matrix_results.json",
        T13I_DIR / "resource_runtime_summary.json",
        T13I_DIR / "TASK_13I_REPORT.md",
        T13J1_DIR / "README.md",
        T13J1_DIR / "TASK_13J_1A_CHECKPOINT_AUDIT.md",
        T13J1_DIR / "TASK_13J_1B_HISTORY_METRIC_AUDIT.md",
        T13J1_DIR / "TASK_13J_1C_VALIDATION_INFERENCE_AUDIT.md",
        T13J1_DIR / "TASK_13J_1D_BOOTSTRAP_AND_CNN_AUDIT.md",
        T13J2_DIR / "TASK_13J_2B_BASELINE_EVALUATION_REPORT.md",
        T13J2_DIR / "baseline_results.json",
        T13J2_DIR / "baseline_validation_metrics.csv",
        T13J2_DIR / "baseline_per_cell_metrics.csv",
        T13J2_DIR / "baseline_spatial_fold_metrics.csv",
        T13J2_DIR / "execution_audit.json",
        T13J2_DIR / "checksums.sha256",
    ] + [T13I_DIR / "runs" / r["run_id"] / "result.json" for r in mr["runs"]]

    evidence_reg = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "total_source_files_registered": len(source_paths),
        "sources": [
            {"path": rel_path(p), "size_bytes": p.stat().st_size, "sha256": sha256_file(p)}
            for p in source_paths
        ],
    }
    (OUT_DIR / "source_evidence_register.json").write_text(
        json.dumps(evidence_reg, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    # --- 9. execution_audit.json ---
    audit_payload = {
        "task": "Task 13J.3B — Candidate Comparison, Evidence Scorecards and Shortlisting",
        "started_utc": started_utc,
        "completed_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_seconds": round(time.time() - t0, 3),
        "environment": {
            "python_version": platform.python_version(),
            "numpy_version": np.__version__,
            "platform": platform.platform(),
            "dont_write_bytecode": bool(sys.dont_write_bytecode),
        },
        "restrictions_verified": {
            "models_trained_or_retrained": False,
            "new_inference_executed": False,
            "test_data_accessed": False,
            "bootstrap_executed_or_reconstructed": False,
            "previous_task_artifacts_modified": False,
            "final_production_winner_declared": False,
        },
        "task13_benchmark_estimate_reference": {
            "source": rel_path(BENCH_PATH),
            "note": "Task 13 benchmark estimates are strictly separated from Task 13I measured training runtimes.",
            "p1p2_estimated_hours": bench.get("matrix_estimate"),
        },
        "observed_task13i_total_wall_hours": rr["observed_total_wall_hours"],
        "bootstrap_provenance_note": (
            "Task 13J.1D summary intervals are reused strictly from TASK_13J_1D_BOOTSTRAP_AND_CNN_AUDIT.md. "
            "Original bootstrap day-multiplicity matrices and per-replicate arrays were not persisted. "
            "Baselines (Option 2) and Spatial Protocol C folds have no bootstrap intervals (marked N/A)."
        ),
    }
    (OUT_DIR / "execution_audit.json").write_text(
        json.dumps(audit_payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print("BUILD_COMPARISON_DONE elapsed_sec=", audit_payload["elapsed_seconds"])


if __name__ == "__main__":
    main()
