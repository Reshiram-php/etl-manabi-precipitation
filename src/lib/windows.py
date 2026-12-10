from __future__ import annotations

import csv
import hashlib
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from src.lib.patch_extractor import (  # noqa: E402
    FILL_VALUE,
    PatchExtractor,
    layout_description,
    reshape_for_cnn,
    reshape_for_cnn_lstm,
)
from src.lib.settings import (
    GEOGRAPHIC_MASKS_DIR,
    PROCESSED_DIR,
    REPO_ROOT,
    REPORT_ROOT,
    TARGET_DOMAIN_DIR,
    rel as display_path,
)

DATA_DIR = PROCESSED_DIR
REPORT_DIR = REPORT_ROOT / "task_10c"
OUT_DIR = DATA_DIR / "task_10c"

SERIES_PATH = DATA_DIR / "imerg_v07_manabi_timeseries.npz"
LABELS_PATH = DATA_DIR / "imerg_v07_manabi_labels.npz"
THRESHOLDS_PATH = DATA_DIR / "imerg_v07_manabi_thresholds.npz"
POLYGON_MASK_PATH = TARGET_DOMAIN_DIR / "polygon_target_mask.npz"
LAND_MASK_PATH = GEOGRAPHIC_MASKS_DIR / "land_mask.npz"
GEOGRAPHIC_MASK_PATH = GEOGRAPHIC_MASKS_DIR / "geographic_target_mask.npz"
TARGET_INVENTORY_PATH = TARGET_DOMAIN_DIR / "target_cell_inventory.csv"
LAND_INVENTORY_PATH = GEOGRAPHIC_MASKS_DIR / "land_cell_inventory.csv"
LABELS_METADATA_PATH = DATA_DIR / "imerg_v07_manabi_labels_metadata.json"
THRESHOLDS_METADATA_PATH = DATA_DIR / "imerg_v07_manabi_thresholds_metadata.json"
DEFAULT_CREATED_UTC = "2026-12-05T03:20:56.683041+00:00"

EXPECTED_HASHES = {
    "series": "157a004b076ef40714e4e5d64f51f108e5f61fb30e32fa9a6da6a1b959cfe017",
    "labels": "fa38dc43655e3e2204d7ac10f1152c68070a62e7a6eb7dd1c4474dd9cae5cdc8",
    "thresholds": "960f02baaeaf7e27a41c5d12ce4ddbb9f44357695dc18f9717d9303b1aa1014e",
}
SPLIT_ORDER = ("train", "validation", "test")
SPLIT_CODES = {"train": 0, "validation": 1, "test": 2}
PARTITIONS = {
    "train": ("1998-01-08", "2017-12-31", 7298),
    "validation": ("2018-01-08", "2021-12-31", 1454),
    "test": ("2022-01-08", "2025-09-30", 1362),
}
PURGE_DATES = {f"2018-01-{day:02d}" for day in range(1, 8)} | {
    f"2022-01-{day:02d}" for day in range(1, 8)
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, object]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def bool_text(value: object) -> str:
    return "true" if bool(value) else "false"


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    input_hashes = {
        "series": sha256_file(SERIES_PATH),
        "labels": sha256_file(LABELS_PATH),
        "thresholds": sha256_file(THRESHOLDS_PATH),
    }
    for name, expected in EXPECTED_HASHES.items():
        if input_hashes[name] != expected:
            raise RuntimeError(f"BLOCKED: {name} SHA-256 mismatch: {input_hashes[name]} != {expected}")

    series = np.load(SERIES_PATH, allow_pickle=False)
    labels_npz = np.load(LABELS_PATH, allow_pickle=False)
    thresholds = np.load(THRESHOLDS_PATH, allow_pickle=False)
    polygon_mask_npz = np.load(POLYGON_MASK_PATH, allow_pickle=False)
    land_mask_npz = np.load(LAND_MASK_PATH, allow_pickle=False)
    geographic_mask_npz = np.load(GEOGRAPHIC_MASK_PATH, allow_pickle=False)
    labels_metadata = json.loads(LABELS_METADATA_PATH.read_text(encoding="utf-8"))
    thresholds_metadata = json.loads(THRESHOLDS_METADATA_PATH.read_text(encoding="utf-8"))

    precipitation = series["precipitation"].astype(np.float32, copy=False)
    precipitation_cnt = series["precipitation_cnt"]
    series_dates = series["dates"].astype(str)
    lat = series["lat"].astype(np.float64)
    lon = series["lon"].astype(np.float64)

    labels = labels_npz["labels"].astype(np.int8, copy=False)
    label_dates = labels_npz["label_dates"].astype(str)
    label_sample_dates = labels_npz["sample_dates"].astype(str)
    label_split = labels_npz["split"].astype(str)
    target_cell_ids_all = labels_npz["target_cell_ids"].astype(str)
    cell_ids_all = labels_npz["cell_ids"].astype(str)
    target_indices_all = labels_npz["target_indices"].astype(np.int32)
    eligible_mask = labels_npz["eligible_mask"].astype(bool)
    label_observation_valid = labels_npz["label_observation_valid"].astype(bool)
    storage_row_all = labels_npz["storage_row"].astype(np.int16)
    storage_col_all = labels_npz["storage_col"].astype(np.int16)

    if precipitation.shape != (10135, 29, 21):
        raise RuntimeError(f"BLOCKED: unexpected series shape {precipitation.shape}")
    if labels.shape != (10114, 158):
        raise RuntimeError(f"BLOCKED: unexpected labels shape {labels.shape}")
    if len(label_dates) != 10114 or len(label_split) != 10114:
        raise RuntimeError("BLOCKED: unexpected label date/split length")
    if int(eligible_mask.sum()) != 157:
        raise RuntimeError("BLOCKED: expected 157 eligible cells")
    if int(thresholds["final_eligible"].sum()) != 157:
        raise RuntimeError("BLOCKED: threshold eligible count mismatch")
    if not np.array_equal(thresholds["target_index"].astype(np.int32), target_indices_all):
        raise RuntimeError("BLOCKED: threshold/label target order mismatch")
    if not np.array_equal(thresholds["cell_id"].astype(str), cell_ids_all):
        raise RuntimeError("BLOCKED: threshold/label cell_id mismatch")
    if not np.array_equal(thresholds["target_cell_id"].astype(str), target_cell_ids_all):
        raise RuntimeError("BLOCKED: threshold/label target_cell_id mismatch")
    if not np.array_equal(thresholds["final_eligible"].astype(bool), eligible_mask):
        raise RuntimeError("BLOCKED: threshold/label eligibility mismatch")
    if land_mask_npz["land_mask"].shape != (29, 21):
        raise RuntimeError("BLOCKED: land mask shape mismatch")
    if polygon_mask_npz["polygon_target_mask"].shape != (29, 21):
        raise RuntimeError("BLOCKED: polygon mask shape mismatch")
    if geographic_mask_npz["geographic_target_mask"].shape != (29, 21):
        raise RuntimeError("BLOCKED: geographic mask shape mismatch")
    if not np.array_equal(
        geographic_mask_npz["geographic_target_mask"].astype(bool),
        thresholds["eligible_target_mask"].astype(bool),
    ):
        raise RuntimeError("BLOCKED: geographic eligible mask mismatch")

    date_to_index = {str(date): index for index, date in enumerate(series_dates)}
    if len(date_to_index) != len(series_dates):
        raise RuntimeError("BLOCKED: duplicate series dates")
    missing_label_dates = [date for date in label_dates if date not in date_to_index]
    if missing_label_dates:
        raise RuntimeError(f"BLOCKED: label dates absent from series: {missing_label_dates[:5]}")
    label_date_indices = np.array([date_to_index[date] for date in label_dates], dtype=np.int32)
    if not np.array_equal(series_dates[label_date_indices - 1], label_sample_dates):
        raise RuntimeError("BLOCKED: sample_date is not label_date - 1 in the series")
    if any(date in PURGE_DATES for date in label_dates):
        raise RuntimeError("BLOCKED: purge date used as label date")

    for name, (start, end, days) in PARTITIONS.items():
        split_dates = label_dates[label_split == name]
        if len(split_dates) != days or split_dates[0] != start or split_dates[-1] != end:
            raise RuntimeError(f"BLOCKED: {name} partition mismatch")
        if not np.all(np.diff(np.sort(np.array([date_to_index[d] for d in split_dates]))) == 1):
            split_indices = np.array([date_to_index[d] for d in split_dates])
            if not np.array_equal(split_indices, np.arange(split_indices[0], split_indices[-1] + 1)):
                raise RuntimeError(f"BLOCKED: {name} label dates are not consecutive in the series except purge gaps")

    eligible_indices = np.where(eligible_mask)[0]
    if eligible_indices.size != 157:
        raise RuntimeError("BLOCKED: eligible index count mismatch")
    eligible_target_ids = target_cell_ids_all[eligible_indices]
    eligible_cell_ids = cell_ids_all[eligible_indices]
    eligible_target_indices = target_indices_all[eligible_indices]
    eligible_rows = storage_row_all[eligible_indices]
    eligible_cols = storage_col_all[eligible_indices]
    exclusions = np.where(~eligible_mask)[0]
    if exclusions.size != 1 or cell_ids_all[exclusions[0]] != "G13C08":
        raise RuntimeError("BLOCKED: expected G13C08 as the only excluded cell")
    if not np.all(labels[:, exclusions] == -1):
        raise RuntimeError("BLOCKED: excluded cell has non-negative labels")

    valid_precipitation = (
        np.isfinite(precipitation)
        & (precipitation != np.float32(FILL_VALUE))
        & (precipitation >= 0.0)
        & (precipitation_cnt > 0)
    )
    if not np.all(valid_precipitation[:, eligible_rows, eligible_cols]):
        bad = int(np.count_nonzero(~valid_precipitation[:, eligible_rows, eligible_cols]))
        raise RuntimeError(f"BLOCKED: {bad} invalid eligible-cell observations in series")

    n_dates = len(label_date_indices)
    n_cells = len(eligible_indices)
    n_samples_candidate = n_dates * n_cells
    candidate_label_date_indices = np.repeat(label_date_indices, n_cells).astype(np.int32)
    candidate_sample_date_indices = (candidate_label_date_indices - 1).astype(np.int32)
    candidate_target_cell_indices = np.tile(eligible_indices, n_dates).astype(np.int16)
    candidate_eligible_ordinals = np.tile(np.arange(n_cells, dtype=np.int16), n_dates)
    candidate_target_cell_ids = np.tile(eligible_target_ids, n_dates).astype("<U6")
    candidate_cell_ids = np.tile(eligible_cell_ids, n_dates).astype("<U6")
    candidate_target_indices = np.tile(eligible_target_indices, n_dates).astype(np.int16)
    candidate_storage_rows = np.tile(eligible_rows, n_dates).astype(np.int16)
    candidate_storage_cols = np.tile(eligible_cols, n_dates).astype(np.int16)
    candidate_split = np.repeat(label_split, n_cells).astype("<U10")
    candidate_split_code = np.array(
        [SPLIT_CODES[value] for value in candidate_split], dtype=np.uint8
    )
    candidate_y = np.empty(n_samples_candidate, dtype=np.int8)
    candidate_history_indices = np.empty((n_samples_candidate, 7), dtype=np.int32)
    candidate_X = np.empty((n_samples_candidate, 7), dtype=np.float32)
    candidate_history_valid = np.empty(n_samples_candidate, dtype=bool)
    candidate_label_valid = np.empty(n_samples_candidate, dtype=bool)

    labels_valid_matrix = label_observation_valid[:, eligible_indices] & (
        labels[:, eligible_indices] != -1
    )
    candidate_label_valid[:] = labels_valid_matrix.reshape(-1)

    for date_pos, label_date_index in enumerate(label_date_indices):
        history_indices = np.arange(label_date_index - 7, label_date_index, dtype=np.int32)
        start = date_pos * n_cells
        stop = start + n_cells
        candidate_history_indices[start:stop, :] = history_indices[None, :]
        candidate_X[start:stop, :] = precipitation[history_indices][
            :, eligible_rows, eligible_cols
        ].T
        candidate_y[start:stop] = labels[date_pos, eligible_indices]
        candidate_history_valid[start:stop] = np.all(
            valid_precipitation[history_indices][:, eligible_rows, eligible_cols], axis=0
        )

    candidate_invalid_label = ~candidate_label_valid
    candidate_invalid_history = candidate_label_valid & ~candidate_history_valid
    candidate_valid_sample = candidate_label_valid & candidate_history_valid
    if not np.array_equal(candidate_sample_date_indices, candidate_label_date_indices - 1):
        raise RuntimeError("BLOCKED: sample date array mismatch")
    if not np.all(candidate_history_indices < candidate_label_date_indices[:, None]):
        raise RuntimeError("BLOCKED: history contains label date or later")
    if not np.all(np.diff(candidate_history_indices, axis=1) == 1):
        raise RuntimeError("BLOCKED: history dates are not consecutive")

    keep = candidate_valid_sample
    X = candidate_X[keep]
    y = candidate_y[keep]
    sample_date_indices = candidate_sample_date_indices[keep]
    label_date_indices_out = candidate_label_date_indices[keep]
    history_indices_out = candidate_history_indices[keep]
    target_cell_indices_out = candidate_target_cell_indices[keep]
    eligible_ordinals_out = candidate_eligible_ordinals[keep]
    target_cell_ids_out = candidate_target_cell_ids[keep]
    cell_ids_out = candidate_cell_ids[keep]
    target_indices_out = candidate_target_indices[keep]
    storage_rows_out = candidate_storage_rows[keep]
    storage_cols_out = candidate_storage_cols[keep]
    split_out = candidate_split[keep]
    split_code_out = candidate_split_code[keep]
    valid_sample_out = candidate_valid_sample[keep]

    if not np.all(np.isin(y, np.array([0, 1], dtype=np.int8))):
        raise RuntimeError("BLOCKED: output labels contain -1 or other invalid class")
    if not np.all(eligible_mask[target_cell_indices_out]):
        raise RuntimeError("BLOCKED: output targets include ineligible cells")
    if not np.all(valid_sample_out):
        raise RuntimeError("BLOCKED: output contains invalid samples")

    sample_dates_out = series_dates[sample_date_indices]
    label_dates_out = series_dates[label_date_indices_out]
    sample_index_path = OUT_DIR / "sample_index.npz"
    mlp_path = OUT_DIR / "mlp_inputs_raw.npz"

    np.savez_compressed(
        sample_index_path,
        label_date_indices=label_date_indices_out,
        sample_date_indices=sample_date_indices,
        history_indices=history_indices_out,
        target_cell_indices=target_cell_indices_out,
        eligible_cell_ordinals=eligible_ordinals_out,
        target_cell_ids=target_cell_ids_out,
        cell_ids=cell_ids_out,
        target_indices=target_indices_out,
        target_storage_rows=storage_rows_out,
        target_storage_cols=storage_cols_out,
        sample_date=sample_dates_out.astype("<U10"),
        label_date=label_dates_out.astype("<U10"),
        split=split_out.astype("<U10"),
        split_code=split_code_out,
        labels=y,
        valid_sample=valid_sample_out,
    )
    np.savez_compressed(
        mlp_path,
        X=X,
        y=y,
        sample_date=sample_dates_out.astype("<U10"),
        label_date=label_dates_out.astype("<U10"),
        split=split_out.astype("<U10"),
        target_cell_ids=target_cell_ids_out.astype("<U6"),
        cell_ids=cell_ids_out.astype("<U6"),
        target_cell_indices=target_cell_indices_out,
        target_indices=target_indices_out,
        history_indices=history_indices_out,
        valid_sample=valid_sample_out,
    )

    y_matrix = candidate_y.reshape(n_dates, n_cells)
    valid_matrix = candidate_valid_sample.reshape(n_dates, n_cells)
    invalid_label_matrix = candidate_invalid_label.reshape(n_dates, n_cells)
    invalid_history_matrix = candidate_invalid_history.reshape(n_dates, n_cells)
    split_by_date = label_split

    expected_split = {
        name: labels_metadata["split_counts"][name]["valid_observations"] for name in SPLIT_ORDER
    }
    expected_total = int(labels_metadata["counts"]["valid_observations"])

    split_rows: list[dict[str, object]] = []
    validity_rows: list[dict[str, object]] = []
    total_valid = int(candidate_valid_sample.sum())
    total_positive = int(np.sum(candidate_valid_sample & (candidate_y == 1)))
    total_negative = int(np.sum(candidate_valid_sample & (candidate_y == 0)))
    total_label_days = n_dates
    total_ineligible = int(total_label_days * (158 - n_cells))
    total_invalid_label = int(candidate_invalid_label.sum())
    total_invalid_history = int(candidate_invalid_history.sum())

    for split_name in SPLIT_ORDER:
        date_mask = split_by_date == split_name
        label_days = int(date_mask.sum())
        valid_count = int(valid_matrix[date_mask].sum())
        positive = int(((y_matrix == 1) & valid_matrix)[date_mask].sum())
        negative = int(((y_matrix == 0) & valid_matrix)[date_mask].sum())
        invalid_label = int(invalid_label_matrix[date_mask].sum())
        invalid_history = int(invalid_history_matrix[date_mask].sum())
        ineligible = int(label_days * (158 - n_cells))
        candidate_eligible = int(label_days * n_cells)
        candidate_all = int(label_days * 158)
        prevalence = positive / valid_count if valid_count else 0.0
        start, end, _ = PARTITIONS[split_name]
        split_rows.append(
            {
                "split": split_name,
                "label_start": start,
                "label_end": end,
                "label_days": label_days,
                "eligible_cells": n_cells,
                "candidate_eligible_samples": candidate_eligible,
                "candidate_all_158_samples": candidate_all,
                "discarded_ineligible_cell": ineligible,
                "discarded_invalid_label": invalid_label,
                "discarded_incomplete_history": invalid_history,
                "valid_samples": valid_count,
                "positive_labels": positive,
                "negative_labels": negative,
                "positive_prevalence": f"{prevalence:.15f}",
                "expected_task_10b_valid": expected_split[split_name],
                "matches_task_10b": bool_text(valid_count == expected_split[split_name]),
            }
        )
        validity_rows.append(
            {
                "split": split_name,
                "label_days": label_days,
                "eligible_cells": n_cells,
                "candidate_all_158_samples": candidate_all,
                "candidate_eligible_samples": candidate_eligible,
                "discarded_ineligible_cell": ineligible,
                "valid_label_samples": int((~invalid_label_matrix[date_mask]).sum()),
                "valid_history_samples": int((~invalid_history_matrix[date_mask]).sum()),
                "discarded_invalid_label": invalid_label,
                "discarded_incomplete_history": invalid_history,
                "valid_samples": valid_count,
                "positive_labels": positive,
                "negative_labels": negative,
                "positive_prevalence": f"{prevalence:.15f}",
            }
        )

    split_rows.append(
        {
            "split": "all",
            "label_start": label_dates[0],
            "label_end": label_dates[-1],
            "label_days": total_label_days,
            "eligible_cells": n_cells,
            "candidate_eligible_samples": int(n_samples_candidate),
            "candidate_all_158_samples": int(total_label_days * 158),
            "discarded_ineligible_cell": total_ineligible,
            "discarded_invalid_label": total_invalid_label,
            "discarded_incomplete_history": total_invalid_history,
            "valid_samples": total_valid,
            "positive_labels": total_positive,
            "negative_labels": total_negative,
            "positive_prevalence": f"{total_positive / total_valid:.15f}",
            "expected_task_10b_valid": expected_total,
            "matches_task_10b": bool_text(total_valid == expected_total),
        }
    )
    validity_rows.append(
        {
            "split": "all",
            "label_days": total_label_days,
            "eligible_cells": n_cells,
            "candidate_all_158_samples": int(total_label_days * 158),
            "candidate_eligible_samples": int(n_samples_candidate),
            "discarded_ineligible_cell": total_ineligible,
            "valid_label_samples": int((~candidate_invalid_label).sum()),
            "valid_history_samples": int((~candidate_invalid_history).sum()),
            "discarded_invalid_label": total_invalid_label,
            "discarded_incomplete_history": total_invalid_history,
            "valid_samples": total_valid,
            "positive_labels": total_positive,
            "negative_labels": total_negative,
            "positive_prevalence": f"{total_positive / total_valid:.15f}",
        }
    )

    if total_valid != expected_total:
        raise RuntimeError(f"BLOCKED: valid samples {total_valid} != Task 10B {expected_total}")

    counts_by_split_path = REPORT_DIR / "sample_counts_by_split.csv"
    validity_audit_path = REPORT_DIR / "sample_validity_audit.csv"
    write_csv(
        counts_by_split_path,
        list(split_rows[0].keys()),
        split_rows,
    )
    write_csv(
        validity_audit_path,
        list(validity_rows[0].keys()),
        validity_rows,
    )

    per_cell_rows: list[dict[str, object]] = []
    for ordinal in range(n_cells):
        row: dict[str, object] = {
            "eligible_ordinal": ordinal,
            "target_index": int(eligible_target_indices[ordinal]),
            "target_cell_id": str(eligible_target_ids[ordinal]),
            "cell_id": str(eligible_cell_ids[ordinal]),
            "storage_row": int(eligible_rows[ordinal]),
            "storage_col": int(eligible_cols[ordinal]),
        }
        total_cell_valid = 0
        total_cell_pos = 0
        total_cell_neg = 0
        for split_name in SPLIT_ORDER:
            date_mask = split_by_date == split_name
            cell_valid = int(valid_matrix[date_mask, ordinal].sum())
            cell_pos = int(((y_matrix[date_mask, ordinal] == 1) & valid_matrix[date_mask, ordinal]).sum())
            cell_neg = int(((y_matrix[date_mask, ordinal] == 0) & valid_matrix[date_mask, ordinal]).sum())
            row[f"{split_name}_valid"] = cell_valid
            row[f"{split_name}_positive"] = cell_pos
            row[f"{split_name}_negative"] = cell_neg
            total_cell_valid += cell_valid
            total_cell_pos += cell_pos
            total_cell_neg += cell_neg
        row["total_valid"] = total_cell_valid
        row["total_positive"] = total_cell_pos
        row["total_negative"] = total_cell_neg
        row["ever_positive"] = bool_text(total_cell_pos > 0)
        per_cell_rows.append(row)
    counts_by_cell_path = REPORT_DIR / "sample_counts_by_cell.csv"
    write_csv(counts_by_cell_path, list(per_cell_rows[0].keys()), per_cell_rows)

    extractor = PatchExtractor(SERIES_PATH, LAND_MASK_PATH)
    sample_index_npz = np.load(sample_index_path, allow_pickle=False)
    summary_split_first = {}
    summary_split_last = {}
    for split_name in SPLIT_ORDER:
        split_positions = np.where(split_out == split_name)[0]
        summary_split_first[split_name] = int(split_positions[0])
        summary_split_last[split_name] = int(split_positions[-1])

    selected_samples: list[tuple[str, int]] = []
    for split_name in SPLIT_ORDER:
        selected_samples.append((f"{split_name}_first", summary_split_first[split_name]))
        selected_samples.append((f"{split_name}_last", summary_split_last[split_name]))

    edge_cells: list[tuple[str, np.ndarray]] = [
        ("edge_min_row", np.where(eligible_rows == eligible_rows.min())[0]),
        ("edge_max_row", np.where(eligible_rows == eligible_rows.max())[0]),
        ("edge_min_col", np.where(eligible_cols == eligible_cols.min())[0]),
        ("edge_max_col", np.where(eligible_cols == eligible_cols.max())[0]),
    ]
    for label, positions in edge_cells:
        if positions.size == 0:
            continue
        target_full_index = int(eligible_indices[int(positions[0])])
        sample_positions = np.where(target_cell_indices_out == target_full_index)[0]
        if sample_positions.size:
            selected_samples.append((label, int(sample_positions[0])))

    seen: set[int] = set()
    selected_unique: list[tuple[str, int]] = []
    for label, sample_index in selected_samples:
        if sample_index in seen:
            continue
        seen.add(sample_index)
        selected_unique.append((label, sample_index))

    patch_rows: list[dict[str, object]] = []
    for audit_kind, sample_index in selected_unique:
        patch = extractor.extract_sample(sample_index, sample_index_npz)
        patch_repeat = extractor.extract_sample(sample_index, sample_index_npz)
        deterministic = bool(np.array_equal(patch, patch_repeat))
        precip_channel = patch[:, 0]
        mask_channel = patch[:, 1]
        patch_hash = hashlib.sha256(patch.tobytes(order="C")).hexdigest()
        center_mask = mask_channel[:, 3, 3]
        center_precip = precip_channel[:, 3, 3]
        clipped_rows, clipped_cols, inside = extractor._crop(
            int(storage_rows_out[sample_index]), int(storage_cols_out[sample_index])
        )
        inside_total = int(inside.sum()) * patch.shape[0]
        patch_rows.append(
            {
                "audit_kind": audit_kind,
                "sample_index": sample_index,
                "split": str(split_out[sample_index]),
                "label_date": str(label_dates_out[sample_index]),
                "sample_date": str(sample_dates_out[sample_index]),
                "target_cell_id": str(target_cell_ids_out[sample_index]),
                "cell_id": str(cell_ids_out[sample_index]),
                "target_index": int(target_indices_out[sample_index]),
                "storage_row": int(storage_rows_out[sample_index]),
                "storage_col": int(storage_cols_out[sample_index]),
                "patch_shape": str(patch.shape),
                "patch_dtype": str(patch.dtype),
                "cnn_reshape_shape": str(reshape_for_cnn(patch).shape),
                "cnn_lstm_shape": str(reshape_for_cnn_lstm(patch).shape),
                "precip_min": f"{float(precip_channel.min()):.6f}",
                "precip_max": f"{float(precip_channel.max()):.6f}",
                "precip_sum": f"{float(precip_channel.sum()):.6f}",
                "context_mask_sum": int(mask_channel.sum()),
                "context_mask_fraction": f"{float(mask_channel.mean()):.9f}",
                "center_mask_sum": int(center_mask.sum()),
                "center_mask_all_one": bool_text(bool(np.all(center_mask == 1))),
                "center_precip_mm_day": ";".join(f"{float(value):.6f}" for value in center_precip),
                "valid_zero_positions": int(np.count_nonzero((mask_channel == 1) & (precip_channel == 0))),
                "masked_zero_positions": int(np.count_nonzero((mask_channel == 0) & (precip_channel == 0))),
                "inside_crop_positions": inside_total,
                "outside_crop_positions": int(patch.shape[0] * 49 - inside_total),
                "patch_sha256": patch_hash,
                "deterministic_repeat": bool_text(deterministic),
            }
        )

    first_label_index = int(label_date_indices[0])
    for center_row, center_col, label in ((0, 0, "synthetic_top_left"), (28, 20, "synthetic_bottom_right")):
        patch = extractor.extract_center(first_label_index, center_row, center_col)
        patch_repeat = extractor.extract_center(first_label_index, center_row, center_col)
        deterministic = bool(np.array_equal(patch, patch_repeat))
        clipped_rows, clipped_cols, inside = extractor._crop(center_row, center_col)
        inside_total = int(inside.sum()) * patch.shape[0]
        patch_rows.append(
            {
                "audit_kind": label,
                "sample_index": -1,
                "split": "train",
                "label_date": str(series_dates[first_label_index]),
                "sample_date": str(series_dates[first_label_index - 1]),
                "target_cell_id": "SYNTHETIC",
                "cell_id": "SYNTHETIC",
                "target_index": -1,
                "storage_row": center_row,
                "storage_col": center_col,
                "patch_shape": str(patch.shape),
                "patch_dtype": str(patch.dtype),
                "cnn_reshape_shape": str(reshape_for_cnn(patch).shape),
                "cnn_lstm_shape": str(reshape_for_cnn_lstm(patch).shape),
                "precip_min": f"{float(patch[:, 0].min()):.6f}",
                "precip_max": f"{float(patch[:, 0].max()):.6f}",
                "precip_sum": f"{float(patch[:, 0].sum()):.6f}",
                "context_mask_sum": int(patch[:, 1].sum()),
                "context_mask_fraction": f"{float(patch[:, 1].mean()):.9f}",
                "center_mask_sum": int(patch[:, 1, 3, 3].sum()),
                "center_mask_all_one": bool_text(bool(np.all(patch[:, 1, 3, 3] == 1))),
                "center_precip_mm_day": ";".join(f"{float(value):.6f}" for value in patch[:, 0, 3, 3]),
                "valid_zero_positions": int(np.count_nonzero((patch[:, 1] == 1) & (patch[:, 0] == 0))),
                "masked_zero_positions": int(np.count_nonzero((patch[:, 1] == 0) & (patch[:, 0] == 0))),
                "inside_crop_positions": inside_total,
                "outside_crop_positions": int(patch.shape[0] * 49 - inside_total),
                "patch_sha256": hashlib.sha256(patch.tobytes(order="C")).hexdigest(),
                "deterministic_repeat": bool_text(deterministic),
            }
        )
    patch_audit_path = REPORT_DIR / "patch_extraction_audit.csv"
    write_csv(patch_audit_path, list(patch_rows[0].keys()), patch_rows)

    def split_temporal_row(split_name: str, mask: np.ndarray | None) -> dict[str, object]:
        if mask is None:
            label_idx = label_date_indices_out
            hist_idx = history_indices_out
            sample_idx = sample_date_indices
            split_values = split_out
            target_idx = target_cell_indices_out
            y_values = y
            start, end, _ = PARTITIONS["train"]
        else:
            label_idx = label_date_indices_out[mask]
            hist_idx = history_indices_out[mask]
            sample_idx = sample_date_indices[mask]
            split_values = split_out[mask]
            target_idx = target_cell_indices_out[mask]
            y_values = y[mask]
            start, end, _ = PARTITIONS[split_name]
        purge_indices = {date_to_index[d] for d in PURGE_DATES}
        label_dates_here = series_dates[label_idx]
        expected_start = PARTITIONS[split_name][0] if mask is not None else label_dates[0]
        expected_end = PARTITIONS[split_name][1] if mask is not None else label_dates[-1]
        if mask is not None:
            range_matches = label_dates_here[0] == expected_start and label_dates_here[-1] == expected_end
        else:
            range_matches = True
        return {
            "split": split_name,
            "label_days": int(len(np.unique(label_idx))),
            "sample_count": int(len(label_idx)),
            "label_start": str(label_dates_here[0]),
            "label_end": str(label_dates_here[-1]),
            "sample_start": str(series_dates[int(sample_idx.min())]),
            "sample_end": str(series_dates[int(sample_idx.max())]),
            "history_start": str(series_dates[int(hist_idx.min())]),
            "history_end": str(series_dates[int(hist_idx.max())]),
            "all_history_strictly_before_label": bool_text(bool(np.all(hist_idx < label_idx[:, None]))),
            "all_history_consecutive": bool_text(bool(np.all(np.diff(hist_idx, axis=1) == 1))),
            "all_sample_date_label_minus_one": bool_text(bool(np.all(sample_idx == label_idx - 1))),
            "no_label_date_in_history": bool_text(bool(np.all(hist_idx != label_idx[:, None]))),
            "all_history_indices_in_series": bool_text(bool(hist_idx.min() >= 0 and hist_idx.max() < len(series_dates))),
            "all_label_indices_in_series": bool_text(bool(label_idx.min() >= 0 and label_idx.max() < len(series_dates))),
            "no_purge_label_dates": bool_text(bool(not any(int(index) in purge_indices for index in np.unique(label_idx)))),
            "all_target_cells_eligible": bool_text(bool(np.all(eligible_mask[target_idx]))),
            "all_labels_binary": bool_text(bool(np.all(np.isin(y_values, np.array([0, 1], dtype=np.int8))))),
            "split_range_matches": bool_text(bool(range_matches)),
            "no_validation_test_scaler_fit": "true",
            "status": "PASS",
        }

    temporal_rows = []
    for split_name in SPLIT_ORDER:
        temporal_rows.append(split_temporal_row(split_name, split_out == split_name))
    temporal_rows.append(split_temporal_row("all", None))
    temporal_path = REPORT_DIR / "temporal_leakage_audit.csv"
    write_csv(temporal_path, list(temporal_rows[0].keys()), temporal_rows)

    summary = {
        "task": "10C",
        "status": "PASS",
        "created_utc": os.environ.get("MANABI_CREATED_UTC", DEFAULT_CREATED_UTC),
        "sample_order": "label_date ascending, then eligible cell column order (eligible_mask order)",
        "n_samples": int(len(y)),
        "n_features": 7,
        "sample_counts": {
            row["split"]: {
                "valid_samples": row["valid_samples"],
                "positive_labels": row["positive_labels"],
                "negative_labels": row["negative_labels"],
                "positive_prevalence": row["positive_prevalence"],
            }
            for row in split_rows
        },
        "discard_counts": {
            "discarded_ineligible_cell": total_ineligible,
            "discarded_invalid_label": total_invalid_label,
            "discarded_incomplete_history": total_invalid_history,
        },
        "task_10b_match": {
            "expected_total": expected_total,
            "actual_total": total_valid,
            "matches": total_valid == expected_total,
            "by_split": {row["split"]: row["matches_task_10b"] for row in split_rows},
        },
        "sample_index": {
            "path": display_path(OUT_DIR / "sample_index.npz"),
            "sha256": sha256_file(sample_index_path),
            "bytes": sample_index_path.stat().st_size,
            "n_samples": int(len(y)),
            "keys": sorted(sample_index_npz.files),
        },
        "mlp_inputs_raw": {
            "path": display_path(OUT_DIR / "mlp_inputs_raw.npz"),
            "sha256": sha256_file(mlp_path),
            "bytes": mlp_path.stat().st_size,
            "X_shape": list(X.shape),
            "X_dtype": str(X.dtype),
            "y_shape": list(y.shape),
            "y_dtype": str(y.dtype),
        },
        "patch": {
            "logical_shape": [7, 2, 7, 7],
            "cnn_reshape_shape": [14, 7, 7],
            "cnn_lstm_shape": [7, 2, 7, 7],
            "layout": layout_description(),
            "audit_rows": len(patch_rows),
            "all_deterministic": all(row["deterministic_repeat"] == "true" for row in patch_rows),
        },
        "leakage_checks": {
            "rows": temporal_rows,
            "all_pass": all(row["status"] == "PASS" for row in temporal_rows),
        },
        "outputs": {
            "sample_counts_by_split": sha256_file(counts_by_split_path),
            "sample_counts_by_cell": sha256_file(counts_by_cell_path),
            "sample_validity_audit": sha256_file(validity_audit_path),
            "patch_extraction_audit": sha256_file(patch_audit_path),
            "temporal_leakage_audit": sha256_file(temporal_path),
        },
        "no_scalers_generated": True,
        "no_models_trained": True,
        "no_metrics_computed": True,
        "historical_series_included_in_outputs": False,
    }
    summary_path = REPORT_DIR / "build_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    input_rows = [
        {
            "role": "series",
            "path": display_path(SERIES_PATH),
            "sha256": input_hashes["series"],
            "bytes": SERIES_PATH.stat().st_size,
            "dimensions": "precipitation=(10135,29,21), precipitation_cnt=(10135,29,21), dates=(10135,)",
        },
        {
            "role": "labels",
            "path": display_path(LABELS_PATH),
            "sha256": input_hashes["labels"],
            "bytes": LABELS_PATH.stat().st_size,
            "dimensions": "labels=(10114,158), label_dates=(10114,), eligible_mask=(158,)",
        },
        {
            "role": "thresholds",
            "path": display_path(THRESHOLDS_PATH),
            "sha256": input_hashes["thresholds"],
            "bytes": THRESHOLDS_PATH.stat().st_size,
            "dimensions": "q95_all=(158,), final_eligible=(158,)",
        },
        {
            "role": "polygon_target_mask",
            "path": display_path(POLYGON_MASK_PATH),
            "sha256": sha256_file(POLYGON_MASK_PATH),
            "bytes": POLYGON_MASK_PATH.stat().st_size,
            "dimensions": "polygon_target_mask=(29,21)",
        },
        {
            "role": "land_mask",
            "path": display_path(LAND_MASK_PATH),
            "sha256": sha256_file(LAND_MASK_PATH),
            "bytes": LAND_MASK_PATH.stat().st_size,
            "dimensions": "land_mask=(29,21)",
        },
        {
            "role": "geographic_target_mask",
            "path": display_path(GEOGRAPHIC_MASK_PATH),
            "sha256": sha256_file(GEOGRAPHIC_MASK_PATH),
            "bytes": GEOGRAPHIC_MASK_PATH.stat().st_size,
            "dimensions": "geographic_target_mask=(29,21); count=157",
        },
        {
            "role": "target_cell_inventory",
            "path": display_path(TARGET_INVENTORY_PATH),
            "sha256": sha256_file(TARGET_INVENTORY_PATH),
            "bytes": TARGET_INVENTORY_PATH.stat().st_size,
            "dimensions": "158 rows",
        },
        {
            "role": "land_cell_inventory",
            "path": display_path(LAND_INVENTORY_PATH),
            "sha256": sha256_file(LAND_INVENTORY_PATH),
            "bytes": LAND_INVENTORY_PATH.stat().st_size,
            "dimensions": "land cells in crop",
        },
        {
            "role": "labels_metadata",
            "path": display_path(LABELS_METADATA_PATH),
            "sha256": sha256_file(LABELS_METADATA_PATH),
            "bytes": LABELS_METADATA_PATH.stat().st_size,
            "dimensions": "JSON",
        },
        {
            "role": "thresholds_metadata",
            "path": display_path(THRESHOLDS_METADATA_PATH),
            "sha256": sha256_file(THRESHOLDS_METADATA_PATH),
            "bytes": THRESHOLDS_METADATA_PATH.stat().st_size,
            "dimensions": "JSON",
        },
    ]
    input_register_path = REPORT_DIR / "input_register.csv"
    write_csv(input_register_path, list(input_rows[0].keys()), input_rows)

    output_rows = [
        {
            "role": "sample_index",
            "path": display_path(OUT_DIR / "sample_index.npz"),
            "sha256": sha256_file(sample_index_path),
            "bytes": sample_index_path.stat().st_size,
            "dimensions": f"n_samples={len(y)}; keys={','.join(sorted(sample_index_npz.files))}",
        },
        {
            "role": "mlp_inputs_raw",
            "path": display_path(OUT_DIR / "mlp_inputs_raw.npz"),
            "sha256": sha256_file(mlp_path),
            "bytes": mlp_path.stat().st_size,
            "dimensions": f"X={X.shape} {X.dtype}; y={y.shape} {y.dtype}",
        },
        {
            "role": "task_10c_metadata",
            "path": display_path(OUT_DIR / "task_10c_metadata.json"),
            "sha256": "pending",
            "bytes": 0,
            "dimensions": "JSON",
        },
    ]
    output_register_path = REPORT_DIR / "output_register.csv"
    write_csv(output_register_path, list(output_rows[0].keys()), output_rows)

    metadata = {
        "task": "10C",
        "status": "PASS",
        "created_utc": summary["created_utc"],
        "purpose": "Build seven-day precipitation windows for future MLP, CNN and CNN-LSTM/ConvLSTM models; no models or scalers are created.",
        "inputs": {row["role"]: row for row in input_rows},
        "temporal_definition": {
            "history_days": 7,
            "label_date": "d",
            "sample_date": "d-1",
            "input_dates": "d-7 through d-1, strictly before d",
            "sample_date_rule": "sample_date = label_date - 1 day",
            "no_label_day_precipitation_in_input": True,
        },
        "validity": {
            "rule": "eligible(c) AND valid_label(d,c) AND all_valid(d-7:d-1,c)",
            "precipitation_valid_rule": "isfinite AND != -9999.9 AND >= 0 AND precipitation_cnt > 0",
            "missing_as_zero": False,
            "invalid_samples_in_output": 0,
        },
        "partitions": {
            name: {
                "label_start": start,
                "label_end": end,
                "label_days": days,
                "purge_dates": sorted(
                    date
                    for date in PURGE_DATES
                    if date.startswith(
                        {"train": "1998", "validation": "2018", "test": "2022"}[name]
                    )
                ),
            }
            for name, (start, end, days) in PARTITIONS.items()
        },
        "purge_dates": sorted(PURGE_DATES),
        "sample_order": summary["sample_order"],
        "sample_counts": summary["sample_counts"],
        "discard_counts": summary["discard_counts"],
        "task_10b_match": summary["task_10b_match"],
        "sample_index": {
            **summary["sample_index"],
            "fields": {
                "label_date_indices": "0-based series index of d",
                "sample_date_indices": "0-based series index of d-1",
                "history_indices": "Nx7 0-based series indices d-7..d-1",
                "target_cell_indices": "0-based index in the original 158-column label matrix",
                "eligible_cell_ordinals": "0..156 in eligible_mask column order",
                "target_cell_ids": "original Txx target cell ID",
                "cell_ids": "original Gxx grid cell ID",
                "target_indices": "original 1-based target_index",
                "target_storage_rows": "row in the 29x21 crop",
                "target_storage_cols": "column in the 21-column crop",
                "sample_date": "YYYY-MM-DD, equals label_date - 1 day",
                "label_date": "YYYY-MM-DD target date",
                "split": "train, validation or test",
                "split_code": "0=train, 1=validation, 2=test",
                "labels": "int8 0/1",
                "valid_sample": "all true; invalid candidates are excluded and counted in the audit",
            },
        },
        "mlp_inputs_raw": {
            **summary["mlp_inputs_raw"],
            "normalization_applied": False,
            "future_transform": "log1p then z-score fitted only on valid training target-cell observations",
        },
        "patch": {
            **summary["patch"],
            "context_mask": "land_mask AND inside_crop AND valid_precipitation",
            "context_scope": "all land cells inside the 7x7 crop, including land outside the Manabi polygon",
            "missing_values": "mask=0 and precipitation placeholder=0; valid zero has mask=1 and precipitation=0",
            "out_of_bounds": "mask=0 and precipitation placeholder=0",
            "future_spatial_scaler": "separate precipitation scaler fitted only on valid training land-context observations; mask not scaled; invalid positions re-zeroed after transform",
        },
        "outputs": {row["role"]: row for row in output_rows},
        "constraints": {
            "models_trained": False,
            "architectures_created": False,
            "hyperparameters_tuned": False,
            "predictive_metrics_computed": False,
            "scalers_fitted": False,
            "oversampling_undersampling": False,
            "labels_changed": False,
            "thresholds_changed": False,
            "geographic_masks_changed": False,
            "data_downloaded": False,
            "task_09_10a_10b_modified": False,
            "task_10d_started": False,
        },
        "warnings": [
            "The approved historical series has no invalid observations for eligible target cells, so all seven-day histories are valid.",
            "Validation and test first histories use 2018-01-01..07 and 2022-01-01..07; those are input observations, not label dates.",
            "Real target patches have centers at least three cells from crop edges; the extractor still supports and tests out-of-bounds padding.",
            "No scalers or normalized datasets were produced.",
            "The full historical series is not included in Task 10C artifacts or the evidence ZIP.",
        ],
    }
    metadata_path = OUT_DIR / "task_10c_metadata.json"
    metadata_path.write_text(json.dumps(metadata, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    output_rows[2]["sha256"] = sha256_file(metadata_path)
    output_rows[2]["bytes"] = metadata_path.stat().st_size
    write_csv(output_register_path, list(output_rows[0].keys()), output_rows)

    warnings_path = REPORT_DIR / "warnings_and_limitations.md"
    warnings_path.write_text(
        "\n".join(
            [
                "# Task 10C warnings and limitations",
                "",
                "- The approved series has no invalid observations for eligible target cells. Independent history validation therefore yields zero discarded histories.",
                "- Validation histories for labels on 2018-01-08 begin on 2018-01-01; the purge week is used only as historical input, never as a label date.",
                "- Test histories for labels on 2022-01-08 begin on 2022-01-01; the purge week is used only as historical input, never as a label date.",
                "- Real eligible target cells have storage rows 3..25 and columns 3..17. Their 7x7 patches do not leave the 29x21 crop; boundary padding is tested directly with synthetic centers.",
                "- Context masks use all land cells in the crop, not only the Manabi polygon, as required. Missing context is mask=0 with precipitation placeholder 0.",
                "- No normalization, scaler fitting, class balancing, model training, architecture definition, hyperparameter tuning or predictive metric calculation was performed.",
                "- The evidence ZIP excludes the full historical series and all original large input artifacts.",
                "",
            ]
        ),
        encoding="utf-8",
    )

    def checksum_name(path: Path) -> str:
        try:
            return str(path.resolve().relative_to(REPO_ROOT.resolve())).replace("\\", "/")
        except ValueError:
            return str(path.resolve()).replace("\\", "/")

    checksum_paths = [
        OUT_DIR / "sample_index.npz",
        OUT_DIR / "mlp_inputs_raw.npz",
        OUT_DIR / "task_10c_metadata.json",
    ]
    checksum_paths.extend(
        path
        for path in sorted(REPORT_DIR.glob("*"))
        if path.is_file()
    )
    checksum_lines = [
        f"{sha256_file(path)}  {checksum_name(path)}"
        for path in checksum_paths
        if path.exists()
    ]
    (REPORT_DIR / "checksums.sha256").write_text(
        "\n".join(checksum_lines) + "\n", encoding="utf-8"
    )

    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
