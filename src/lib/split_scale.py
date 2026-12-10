from __future__ import annotations

import csv
import hashlib
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from src.lib.scaling import GlobalObservationScaler
from src.lib.spatial_dataset import (
    SpatialPatchDataset,
    cnn_contract,
    cnn_lstm_contract,
    convlstm_contract,
    mlp_contract,
)
from src.lib.settings import (
    GEOGRAPHIC_MASKS_DIR,
    PROCESSED_DIR,
    REPO_ROOT,
    REPORT_ROOT,
)

PROJECT_ROOT = REPO_ROOT
DATA_DIR = PROCESSED_DIR
OUT_DATA_DIR = DATA_DIR / "task_10d"
OUT_REPORT_DIR = REPORT_ROOT / "task_10d"
MLP_DIR = OUT_DATA_DIR / "mlp"
SPATIAL_DIR = OUT_DATA_DIR / "spatial"
CLASS_DIR = OUT_DATA_DIR / "class_balance"

SERIES_PATH = DATA_DIR / "imerg_v07_manabi_timeseries.npz"
THRESHOLDS_PATH = DATA_DIR / "imerg_v07_manabi_thresholds.npz"
LABELS_PATH = DATA_DIR / "imerg_v07_manabi_labels.npz"
SAMPLE_INDEX_PATH = DATA_DIR / "task_10c" / "sample_index.npz"
MLP_RAW_PATH = DATA_DIR / "task_10c" / "mlp_inputs_raw.npz"
TASK10C_METADATA_PATH = DATA_DIR / "task_10c" / "task_10c_metadata.json"
LAND_MASK_PATH = GEOGRAPHIC_MASKS_DIR / "land_mask.npz"
GEO_MASK_PATH = GEOGRAPHIC_MASKS_DIR / "geographic_target_mask.npz"
PATCH_EXTRACTOR_PATH = PROJECT_ROOT / "src" / "lib" / "patch_extractor.py"
TASK10C_CHECKSUMS_PATH = REPORT_ROOT / "task_10c" / "checksums.sha256"

INPUT_SPECS = [
    ("timeseries", SERIES_PATH, "157a004b076ef40714e4e5d64f51f108e5f61fb30e32fa9a6da6a1b959cfe017"),
    ("thresholds", THRESHOLDS_PATH, "960f02baaeaf7e27a41c5d12ce4ddbb9f44357695dc18f9717d9303b1aa1014e"),
    ("labels", LABELS_PATH, "fa38dc43655e3e2204d7ac10f1152c68070a62e7a6eb7dd1c4474dd9cae5cdc8"),
    ("sample_index", SAMPLE_INDEX_PATH, "e9a629b377b7f60dd71025d1bdeae75612bd61c2cc88d829abaf398f97191da0"),
    ("mlp_inputs_raw", MLP_RAW_PATH, "51f53e3201fbc0211ae39b763069373575d7ae6e5228e92701715f8e2a65a7f6"),
    ("geographic_target_mask", GEO_MASK_PATH, "e3effb88bed57e0d6f215b824db289cb9556f8a625ffa27f0e876f60e0b7329c"),
    ("land_mask", LAND_MASK_PATH, "9a651e9817aa16425dfbaefde007fd8120972dbcedde308ce453ba1f213d1899"),
    ("patch_extractor", PATCH_EXTRACTOR_PATH, "a7cdca2e2bd2229082a2ec34fa775f550e6d64aac7bd867e58ee5f3e3fa4e5ed"),
]

EXPECTED_SPLITS = {
    "train": (1145786, 57302, 1088484),
    "validation": (228278, 8508, 219770),
    "test": (213834, 10487, 203347),
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def relative_path(path: Path) -> str:
    return str(path.resolve().relative_to(PROJECT_ROOT.resolve())).replace("\\", "/")


def read_checksum_manifest(path: Path) -> list[tuple[str, str]]:
    entries: list[tuple[str, str]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        digest, name = line.split(None, 1)
        entries.append((name.strip(), digest))
    return entries


def verify_inputs() -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for role, path, expected in INPUT_SPECS:
        if not path.exists():
            raise FileNotFoundError(f"missing input {role}: {path}")
        actual = sha256_file(path)
        verified = actual == expected
        rows.append(
            {
                "role": role,
                "path": relative_path(path),
                "sha256": actual,
                "expected_sha256": expected,
                "bytes": path.stat().st_size,
                "verified": verified,
            }
        )
        if not verified:
            raise RuntimeError(f"input hash mismatch for {role}: {actual} != {expected}")
    return rows


def snapshot_paths(paths: list[Path]) -> dict[str, str]:
    return {relative_path(path): sha256_file(path) for path in paths}


def verify_prior_checksums() -> dict[str, object]:
    entries = read_checksum_manifest(TASK10C_CHECKSUMS_PATH)
    results = []
    for name, expected in entries:
        path = PROJECT_ROOT / name
        if not path.exists():
            raise FileNotFoundError(f"missing prior artifact: {path}")
        actual = sha256_file(path)
        passed = actual == expected
        results.append({"path": name, "expected": expected, "actual": actual, "pass": passed})
        if not passed:
            raise RuntimeError(f"prior artifact changed: {name}")
    return {"manifest": relative_path(TASK10C_CHECKSUMS_PATH), "entries": results, "pass": True}


def write_json(path: Path, payload: object) -> None:
    path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, object]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def build_mlp_outputs() -> tuple[dict[str, object], dict[str, object], np.ndarray, np.ndarray, np.ndarray]:
    raw = np.load(MLP_RAW_PATH, allow_pickle=False)
    index = np.load(SAMPLE_INDEX_PATH, allow_pickle=False)
    X = raw["X"].astype(np.float32, copy=False)
    y = raw["y"].astype(np.int8, copy=False)
    split = index["split"].astype(str)
    labels = index["labels"].astype(np.int8, copy=False)
    if X.shape != (1587898, 7):
        raise RuntimeError(f"unexpected MLP X shape: {X.shape}")
    if y.shape != (1587898,) or labels.shape != (1587898,):
        raise RuntimeError("unexpected MLP label shapes")
    if not np.array_equal(y, labels):
        raise RuntimeError("MLP labels do not match Task 10C sample index")
    if not np.all(np.isfinite(X)):
        raise RuntimeError("MLP raw inputs contain non-finite values")
    if not np.all(np.isin(y, np.array([0, 1], dtype=np.int8))):
        raise RuntimeError("MLP labels are not binary")

    split_counts: dict[str, dict[str, int]] = {}
    train_indices = np.empty(0, dtype=np.int64)
    for name, expected in EXPECTED_SPLITS.items():
        indices = np.flatnonzero(split == name)
        positives = int(np.sum(y[indices] == 1))
        negatives = int(np.sum(y[indices] == 0))
        counts = (int(indices.size), positives, negatives)
        if counts != expected:
            raise RuntimeError(f"unexpected {name} counts: {counts} != {expected}")
        split_counts[name] = {
            "samples": int(indices.size),
            "positive": positives,
            "negative": negatives,
            "prevalence": float(positives / indices.size),
        }
        if name == "train":
            train_indices = indices

    scaler = GlobalObservationScaler.fit(X[train_indices], pre_transform="log1p")
    X_scaled = scaler.transform(X).astype(np.float32)
    if not np.all(np.isfinite(X_scaled)):
        raise RuntimeError("scaled MLP inputs contain non-finite values")

    for name in EXPECTED_SPLITS:
        indices = np.flatnonzero(split == name)
        output_path = MLP_DIR / f"mlp_{name}.npz"
        np.savez_compressed(
            output_path,
            X=X_scaled[indices],
            y=y[indices],
            sample_index=indices.astype(np.int32),
        )

    train_log = np.log1p(X[train_indices].astype(np.float64))
    train_scaled = scaler.transform(X[train_indices])
    all_scaled = X_scaled.astype(np.float64)
    scaler_payload = scaler.to_dict()
    scaler_payload.update(
        {
            "schema_version": "1.0",
            "scaler_name": "mlp_global_log1p_standard",
            "fit_split": "train",
            "fit_samples": int(train_indices.size),
            "n_features": 7,
            "epsilon": 0.0,
        }
    )
    write_json(MLP_DIR / "mlp_scaler.json", scaler_payload)

    metadata = {
        "status": "PASS",
        "method": "log1p followed by global z-score standardization",
        "scaler_type": "global observation scaler",
        "fit_split": "train",
        "fit_samples": int(train_indices.size),
        "fit_observations": int(train_log.size),
        "fit_lags_per_sample": 7,
        "fit_observation_unit": "each (train sample, lag) value",
        "validation_or_test_used_in_fit": False,
        "labels_used_in_fit": False,
        "pre_transform": "log1p",
        "standardization": "(log1p(x) - mean) / std",
        "ddof": 0,
        "mean": scaler.mean,
        "mean_hex": float(scaler.mean).hex(),
        "std": scaler.std,
        "std_hex": float(scaler.std).hex(),
        "epsilon": 0.0,
        "raw_train_min": float(np.min(X[train_indices])),
        "raw_train_max": float(np.max(X[train_indices])),
        "log1p_train_min": float(np.min(train_log)),
        "log1p_train_max": float(np.max(train_log)),
        "train_scaled_min": float(np.min(train_scaled)),
        "train_scaled_max": float(np.max(train_scaled)),
        "all_scaled_min": float(np.min(all_scaled)),
        "all_scaled_max": float(np.max(all_scaled)),
        "all_scaled_finite": bool(np.all(np.isfinite(all_scaled))),
        "zero_std_guard": "raise ValueError when std == 0",
        "scaler_parameter_file": "mlp_scaler.json",
        "output_split_files": {
            "train": "mlp_train.npz",
            "validation": "mlp_validation.npz",
            "test": "mlp_test.npz",
        },
        "split_counts": split_counts,
        "input_mlp_raw_sha256": sha256_file(MLP_RAW_PATH),
        "input_sample_index_sha256": sha256_file(SAMPLE_INDEX_PATH),
    }
    write_json(MLP_DIR / "mlp_scaler_metadata.json", metadata)

    scaler_audit = {
        "status": "PASS",
        "mlp": {
            "method": metadata["method"],
            "fit_split": "train",
            "fit_samples": metadata["fit_samples"],
            "fit_observations": metadata["fit_observations"],
            "mean": metadata["mean"],
            "std": metadata["std"],
            "ddof": 0,
            "pre_transform": "log1p",
            "validation_or_test_used": False,
            "labels_used": False,
            "zero_std_guard": True,
            "all_scaled_finite": metadata["all_scaled_finite"],
            "train_scaled_min": metadata["train_scaled_min"],
            "train_scaled_max": metadata["train_scaled_max"],
        },
        "spatial": None,
        "train_only": True,
        "validation_or_test_used": False,
        "labels_used_for_scalers": False,
        "zero_std_guard": True,
    }
    return scaler_audit, metadata, X, y, split


def build_spatial_outputs() -> tuple[dict[str, object], dict[str, object]]:
    series = np.load(SERIES_PATH, allow_pickle=False)
    index = np.load(SAMPLE_INDEX_PATH, allow_pickle=False)
    land = np.load(LAND_MASK_PATH, allow_pickle=False)["land_mask"].astype(bool)
    precipitation = series["precipitation"].astype(np.float32, copy=False)
    precipitation_cnt = series["precipitation_cnt"]
    dates = series["dates"].astype(str)
    valid_precipitation = (
        np.isfinite(precipitation)
        & (precipitation != np.float32(-9999.9))
        & (precipitation >= 0.0)
        & (precipitation_cnt > 0)
    )
    split = index["split"].astype(str)
    train_indices = np.flatnonzero(split == "train")
    rows = index["target_storage_rows"].astype(np.int16)
    cols = index["target_storage_cols"].astype(np.int16)
    history = index["history_indices"].astype(np.int32)
    centers = np.unique(np.stack([rows[train_indices], cols[train_indices]], axis=1), axis=0)
    if centers.shape[0] != 157:
        raise RuntimeError(f"unexpected train target cell count: {centers.shape[0]}")
    fit_context_mask = np.zeros(land.shape, dtype=bool)
    for row, col in centers:
        rows_axis = np.arange(int(row) - 3, int(row) + 4)
        cols_axis = np.arange(int(col) - 3, int(col) + 4)
        inside = (
            (rows_axis[:, None] >= 0)
            & (rows_axis[:, None] < land.shape[0])
            & (cols_axis[None, :] >= 0)
            & (cols_axis[None, :] < land.shape[1])
        )
        if not np.all(inside):
            raise RuntimeError("context patch includes padding; Task 10C invariant failed")
        fit_context_mask[np.ix_(rows_axis, cols_axis)] = True
    fit_context_mask &= land
    fit_cells = int(np.sum(fit_context_mask))
    if fit_cells != 309:
        raise RuntimeError(f"unexpected fit context cell count: {fit_cells}")

    train_history_dates = np.unique(history[train_indices].reshape(-1))
    validation_test_dates = np.unique(history[split != "train"].reshape(-1))
    if np.intersect1d(train_history_dates, validation_test_dates).size != 0:
        raise RuntimeError("train spatial context dates overlap validation/test dates")
    fit_values = precipitation[train_history_dates][:, fit_context_mask]
    fit_valid = valid_precipitation[train_history_dates][:, fit_context_mask]
    observations = fit_values[fit_valid].astype(np.float64)
    if observations.size == 0:
        raise RuntimeError("empty spatial scaler fit observations")
    if observations.size != int(train_history_dates.size * fit_cells):
        raise RuntimeError("spatial fit observations are incomplete")
    scaler = GlobalObservationScaler.fit(observations, pre_transform="none")
    scaled_observations = scaler.transform(observations)
    if not np.all(np.isfinite(scaled_observations)):
        raise RuntimeError("scaled spatial observations contain non-finite values")

    context_mask_path = SPATIAL_DIR / "spatial_fit_context_mask.npz"
    np.savez_compressed(
        context_mask_path,
        fit_context_mask=fit_context_mask,
        fit_history_date_indices=train_history_dates.astype(np.int32),
        train_target_rows=centers[:, 0].astype(np.int16),
        train_target_cols=centers[:, 1].astype(np.int16),
        fit_date_count=np.int64(train_history_dates.size),
        fit_cell_count=np.int64(fit_cells),
        fit_observation_count=np.int64(observations.size),
    )
    context_mask_sha = sha256_file(context_mask_path)

    scaler_payload = scaler.to_dict()
    scaler_payload.update(
        {
            "schema_version": "1.0",
            "scaler_name": "spatial_global_standard",
            "fit_split": "train",
            "fit_dates": int(train_history_dates.size),
            "fit_cells": fit_cells,
            "fit_unit": "unique (history date, land context cell) pairs",
            "pre_transform": "none",
        }
    )
    write_json(SPATIAL_DIR / "spatial_scaler.json", scaler_payload)

    metadata = {
        "status": "PASS",
        "method": "global z-score standardization of raw precipitation",
        "scaler_type": "independent spatial observation scaler",
        "pre_transform": "none",
        "standardization": "(x - mean) / std",
        "ddof": 0,
        "mean": scaler.mean,
        "mean_hex": float(scaler.mean).hex(),
        "std": scaler.std,
        "std_hex": float(scaler.std).hex(),
        "epsilon": 0.0,
        "fit_split": "train",
        "fit_history_date_count": int(train_history_dates.size),
        "fit_history_date_start": str(dates[int(train_history_dates[0])]),
        "fit_history_date_end": str(dates[int(train_history_dates[-1])]),
        "fit_context_cell_count": fit_cells,
        "fit_observation_count": int(observations.size),
        "fit_observation_unit": "unique (history date, land context cell) pairs; each counted once",
        "deduplication": "unique train history dates times union of 7x7 train target windows; no duplicated sample weighting",
        "validation_or_test_used_in_fit": False,
        "padding_included_in_fit": False,
        "missing_or_invalid_included_in_fit": False,
        "context_mask_is_scaled": False,
        "raw_min": float(np.min(observations)),
        "raw_max": float(np.max(observations)),
        "scaled_min": float(np.min(scaled_observations)),
        "scaled_max": float(np.max(scaled_observations)),
        "all_scaled_finite": bool(np.all(np.isfinite(scaled_observations))),
        "fit_context_mask_file": "spatial_fit_context_mask.npz",
        "fit_context_mask_sha256": context_mask_sha,
        "zero_std_guard": "raise ValueError when std == 0",
        "input_series_sha256": sha256_file(SERIES_PATH),
        "input_sample_index_sha256": sha256_file(SAMPLE_INDEX_PATH),
        "input_land_mask_sha256": sha256_file(LAND_MASK_PATH),
    }
    write_json(SPATIAL_DIR / "spatial_scaler_metadata.json", metadata)

    return metadata, scaler_payload


def build_class_weights(y: np.ndarray, split: np.ndarray) -> dict[str, object]:
    train_indices = np.flatnonzero(split == "train")
    train_labels = y[train_indices]
    positive = int(np.sum(train_labels == 1))
    negative = int(np.sum(train_labels == 0))
    total = int(train_labels.size)
    if total != positive + negative:
        raise RuntimeError("unexpected train class counts")
    prevalence = positive / total
    inverse_frequency = {
        "negative": total / negative,
        "positive": total / positive,
    }
    balanced = {
        "negative": total / (2.0 * negative),
        "positive": total / (2.0 * positive),
    }
    pos_weight = negative / positive
    payload = {
        "status": "PASS",
        "task": "10D",
        "fit_split": "train",
        "samples": total,
        "positive": positive,
        "negative": negative,
        "prevalence": prevalence,
        "inverse_frequency": inverse_frequency,
        "balanced_class_weights": balanced,
        "pos_weight": pos_weight,
        "formula_balanced": "weight_c = n_total / (2 * count_c)",
        "formula_pos_weight": "negative / positive",
        "applied_to_training_automatically": False,
        "validation_test_used": False,
        "resampling": False,
        "oversampling": False,
        "undersampling": False,
        "smote": False,
        "note": "Class weights are provided as metadata only; no training or resampling is performed in Task 10D.",
    }
    write_json(CLASS_DIR / "train_class_weights.json", payload)
    audit = {
        "status": "PASS",
        "split": "train",
        "samples": total,
        "positive": positive,
        "negative": negative,
        "prevalence": prevalence,
        "balanced_class_weights": balanced,
        "inverse_frequency": inverse_frequency,
        "pos_weight": pos_weight,
        "validation_test_used": False,
        "resampling": False,
        "oversampling": False,
        "undersampling": False,
        "smote": False,
        "original_samples_preserved": True,
    }
    return audit


def build_contract_audit() -> list[dict[str, object]]:
    mlp_raw = np.load(MLP_RAW_PATH, allow_pickle=False)
    index = np.load(SAMPLE_INDEX_PATH, allow_pickle=False)
    split = index["split"].astype(str)
    train_indices = np.flatnonzero(split == "train")[:8]
    dataset = SpatialPatchDataset(
        sample_indices=train_indices,
        scaler_path=SPATIAL_DIR / "spatial_scaler.json",
    )
    patches, labels = dataset.get_batch(list(range(len(train_indices))))
    X = mlp_raw["X"][train_indices]
    y = mlp_raw["y"][train_indices]
    rows: list[dict[str, object]] = []

    features, mlp_labels = mlp_contract(X, y)
    rows.append(
        {
            "contract": "MLP",
            "expected": "X=(B,7), y=(B,); float32 log1p standardized",
            "actual": f"X={tuple(features.shape)}, y={tuple(mlp_labels.shape)}, dtype={features.dtype}",
            "pass": features.shape == (8, 7) and mlp_labels.shape == (8,),
            "notes": "seven lag features; train-only global scaler",
        }
    )
    cnn = cnn_contract(patches)
    rows.append(
        {
            "contract": "CNN",
            "expected": "(B,7,2,7,7) -> (B,14,7,7)",
            "actual": f"{tuple(patches.shape)} -> {tuple(cnn.shape)}",
            "pass": cnn.shape == (8, 14, 7, 7),
            "notes": "C-order time-major channels; axis-1 index = time * 2 + channel",
        }
    )
    lstm = cnn_lstm_contract(patches)
    rows.append(
        {
            "contract": "CNN-LSTM",
            "expected": "(B,7,2,7,7)",
            "actual": str(tuple(lstm.shape)),
            "pass": lstm.shape == (8, 7, 2, 7, 7),
            "notes": "preserve time, channel, height, width; do not flatten",
        }
    )
    convlstm = convlstm_contract(patches)
    rows.append(
        {
            "contract": "ConvLSTM",
            "expected": "(B,7,2,7,7)",
            "actual": str(tuple(convlstm.shape)),
            "pass": convlstm.shape == (8, 7, 2, 7, 7),
            "notes": "same physical layout as CNN-LSTM; ConvLSTM consumes (B,T,C,H,W)",
        }
    )
    rows.append(
        {
            "contract": "Sample patch",
            "expected": "(7,2,7,7)",
            "actual": str(tuple(dataset.scaled_patch(0).shape)),
            "pass": dataset.scaled_patch(0).shape == (7, 2, 7, 7),
            "notes": "lazy on-demand extraction; mask channel unchanged; invalid precipitation re-zeroed",
        }
    )
    return rows


def build_input_register(rows: list[dict[str, object]]) -> None:
    write_csv(
        OUT_REPORT_DIR / "input_register.csv",
        ["role", "path", "sha256", "expected_sha256", "bytes", "verified"],
        rows,
    )


def build_output_register() -> list[dict[str, object]]:
    paths = [
        MLP_DIR / "mlp_scaler.json",
        MLP_DIR / "mlp_scaler_metadata.json",
        MLP_DIR / "mlp_train.npz",
        MLP_DIR / "mlp_validation.npz",
        MLP_DIR / "mlp_test.npz",
        SPATIAL_DIR / "spatial_scaler.json",
        SPATIAL_DIR / "spatial_scaler_metadata.json",
        SPATIAL_DIR / "spatial_fit_context_mask.npz",
        CLASS_DIR / "train_class_weights.json",
        OUT_REPORT_DIR / "input_register.csv",
        OUT_REPORT_DIR / "scaler_audit.json",
        OUT_REPORT_DIR / "class_balance_audit.json",
        OUT_REPORT_DIR / "data_contract_audit.csv",
        OUT_REPORT_DIR / "warnings_and_limitations.md",
    ]
    rows = []
    for path in paths:
        rows.append(
            {
                "path": relative_path(path),
                "sha256": sha256_file(path),
                "bytes": path.stat().st_size,
            }
        )
    write_csv(OUT_REPORT_DIR / "output_register.csv", ["path", "sha256", "bytes"], rows)
    return rows


def main() -> None:
    for directory in (MLP_DIR, SPATIAL_DIR, CLASS_DIR, OUT_REPORT_DIR):
        directory.mkdir(parents=True, exist_ok=True)

    prior = verify_prior_checksums()
    input_rows = verify_inputs()
    snapshot_paths_list = [path for _, path, _ in INPUT_SPECS] + [
        PROJECT_ROOT / name for name, _ in read_checksum_manifest(TASK10C_CHECKSUMS_PATH)
    ]
    before = snapshot_paths(snapshot_paths_list)

    scaler_audit, mlp_metadata, X, y, split = build_mlp_outputs()
    spatial_metadata, spatial_scaler = build_spatial_outputs()
    scaler_audit["spatial"] = {
        "method": spatial_metadata["method"],
        "fit_split": "train",
        "fit_history_dates": spatial_metadata["fit_history_date_count"],
        "fit_context_cells": spatial_metadata["fit_context_cell_count"],
        "fit_observations": spatial_metadata["fit_observation_count"],
        "mean": spatial_metadata["mean"],
        "std": spatial_metadata["std"],
        "ddof": 0,
        "pre_transform": "none",
        "validation_or_test_used": False,
        "deduplicated_date_cell_unit": True,
        "missing_or_padding_in_fit": False,
        "all_scaled_finite": spatial_metadata["all_scaled_finite"],
    }
    write_json(OUT_REPORT_DIR / "scaler_audit.json", scaler_audit)
    class_audit = build_class_weights(y, split)
    write_json(OUT_REPORT_DIR / "class_balance_audit.json", class_audit)
    contract_rows = build_contract_audit()
    write_csv(
        OUT_REPORT_DIR / "data_contract_audit.csv",
        ["contract", "expected", "actual", "pass", "notes"],
        contract_rows,
    )
    build_input_register(input_rows)

    warnings = """# Task 10D - Advertencias y limitaciones

- El escalador MLP se ajusto exclusivamente con las 1,145,786 muestras de entrenamiento; no uso etiquetas ni datos de validacion/prueba.
- El escalador espacial es independiente del MLP. Se ajusto con 2,256,936 observaciones unicas de contextos terrestres de 7,304 fechas historicas de entrenamiento, sin padding ni valores faltantes.
- El escalador espacial aplica z-score sobre precipitacion cruda; no aplica `log1p`, porque esa transformacion solo fue especificada para MLP.
- La mascara contextual no se escala y las posiciones con mascara cero se reponen a cero despues de escalar.
- No se materializaron parches para las 1,587,898 muestras. `SpatialPatchDataset` extrae cada parche bajo demanda desde el artefacto Task 09 y el indice Task 10C.
- El dataset espacial carga la serie completa y el indice de muestras en memoria, pero no mantiene una cache de parches ni crea el dataset espacial completo.
- No se entreno, ajusto ni evaluo ningun modelo; no se calcularon metricas predictivas.
- No se aplicaron pesos de clase automaticamente y no se hizo oversampling, undersampling ni SMOTE.
- Las particiones temporales y los artefactos de Task 09/10A/10B/10C permanecen sin modificaciones.
"""
    (OUT_REPORT_DIR / "warnings_and_limitations.md").write_text(warnings, encoding="utf-8")

    output_rows = build_output_register()
    after = snapshot_paths(snapshot_paths_list)
    if before != after:
        changed = [name for name in before if before[name] != after.get(name)]
        raise RuntimeError(f"prior artifacts changed during Task 10D build: {changed}")

    output_hashes = {row["path"]: row["sha256"] for row in output_rows}
    summary = {
        "task": "10D",
        "status": "PASS",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "project_root": str(PROJECT_ROOT),
        "python_executable": sys.executable,
        "scope": "train-only scalers, lazy spatial access, data contracts, class weights",
        "training_performed": False,
        "tuning_performed": False,
        "metrics_computed": False,
        "task_10e_started": False,
        "downloads_performed": False,
        "resampling_performed": False,
        "prior_artifacts_modified": False,
        "inputs": {row["role"]: row for row in input_rows},
        "prior_task_10c_checksums": prior,
        "preexisting_before": before,
        "preexisting_after": after,
        "preexisting_unchanged": before == after,
        "split_counts": mlp_metadata["split_counts"],
        "mlp": {
            "scaler": mlp_metadata,
            "train_shape": [int(EXPECTED_SPLITS["train"][0]), 7],
            "validation_shape": [int(EXPECTED_SPLITS["validation"][0]), 7],
            "test_shape": [int(EXPECTED_SPLITS["test"][0]), 7],
        },
        "spatial": {
            "scaler": spatial_metadata,
            "scaler_parameters": spatial_scaler,
        },
        "class_balance": class_audit,
        "contracts": contract_rows,
        "outputs": output_hashes,
        "output_register": relative_path(OUT_REPORT_DIR / "output_register.csv"),
        "no_cleanup": True,
        "no_deletions": True,
        "no_renames": True,
    }
    write_json(OUT_REPORT_DIR / "build_summary.json", summary)
    print(json.dumps({"status": "PASS", "summary": relative_path(OUT_REPORT_DIR / "build_summary.json")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
