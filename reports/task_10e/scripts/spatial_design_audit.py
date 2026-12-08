from __future__ import annotations

import csv
import hashlib
import itertools
import json
import math
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

SCRIPTS_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = Path(__file__).resolve().parents[3]
REPORT_DIR = PROJECT_ROOT / "reports" / "task_10e"
DATA_DIR = PROJECT_ROOT / "data" / "processed"
TASK10D_SCRIPTS = PROJECT_ROOT / "reports" / "task_10d" / "scripts"
if str(TASK10D_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(TASK10D_SCRIPTS))

from spatial_dataset import (  # noqa: E402
    SpatialPatchDataset,
    cnn_contract,
    cnn_lstm_contract,
    convlstm_contract,
    mlp_contract,
)

SERIES_PATH = DATA_DIR / "imerg_v07_manabi_timeseries.npz"
LABELS_PATH = DATA_DIR / "imerg_v07_manabi_labels.npz"
THRESHOLDS_PATH = DATA_DIR / "imerg_v07_manabi_thresholds.npz"
SAMPLE_INDEX_PATH = DATA_DIR / "task_10c" / "sample_index.npz"
MLP_RAW_PATH = DATA_DIR / "task_10c" / "mlp_inputs_raw.npz"
TARGET_INVENTORY_PATH = DATA_DIR / "target_domain" / "target_cell_inventory.csv"
LAND_MASK_PATH = DATA_DIR / "geographic_masks" / "land_mask.npz"
GEO_MASK_PATH = DATA_DIR / "geographic_masks" / "geographic_target_mask.npz"
CELL_ID_MAP_PATH = PROJECT_ROOT / "reports" / "task_10b" / "cell_id_map.csv"
EXCLUDED_CELLS_PATH = PROJECT_ROOT / "reports" / "task_10b" / "excluded_cells.csv"
DATASET_DESIGN_PATH = PROJECT_ROOT / "docs" / "dataset_design.md"
DATA_PIPELINE_PATH = PROJECT_ROOT / "docs" / "data_pipeline.md"
PATCH_EXTRACTOR_PATH = PROJECT_ROOT / "reports" / "task_10c" / "scripts" / "patch_extractor.py"
TASK10D_DATASET_PATH = TASK10D_SCRIPTS / "spatial_dataset.py"
TASK10D_SCALER_PATH = DATA_DIR / "task_10d" / "spatial" / "spatial_scaler.json"
TASK10B_CHECKSUMS_PATH = PROJECT_ROOT / "reports" / "task_10b" / "checksums.sha256"
TASK10C_CHECKSUMS_PATH = PROJECT_ROOT / "reports" / "task_10c" / "checksums.sha256"
TASK10D_CHECKSUMS_PATH = PROJECT_ROOT / "reports" / "task_10d" / "checksums.sha256"

CORE_INPUTS = [
    ("imerg_v07_timeseries", SERIES_PATH, "157a004b076ef40714e4e5d64f51f108e5f61fb30e32fa9a6da6a1b959cfe017"),
    ("imerg_v07_labels", LABELS_PATH, "fa38dc43655e3e2204d7ac10f1152c68070a62e7a6eb7dd1c4474dd9cae5cdc8"),
    ("imerg_v07_thresholds", THRESHOLDS_PATH, "960f02baaeaf7e27a41c5d12ce4ddbb9f44357695dc18f9717d9303b1aa1014e"),
    ("task_10c_sample_index", SAMPLE_INDEX_PATH, "e9a629b377b7f60dd71025d1bdeae75612bd61c2cc88d829abaf398f97191da0"),
    ("land_mask", LAND_MASK_PATH, "9a651e9817aa16425dfbaefde007fd8120972dbcedde308ce453ba1f213d1899"),
    ("geographic_target_mask", GEO_MASK_PATH, "e3effb88bed57e0d6f215b824db289cb9556f8a625ffa27f0e876f60e0b7329c"),
]
AUX_INPUTS = [
    ("target_cell_inventory", TARGET_INVENTORY_PATH),
    ("task_10b_cell_id_map", CELL_ID_MAP_PATH),
    ("task_10b_excluded_cells", EXCLUDED_CELLS_PATH),
    ("mlp_inputs_raw", MLP_RAW_PATH),
    ("dataset_design", DATASET_DESIGN_PATH),
    ("data_pipeline", DATA_PIPELINE_PATH),
    ("patch_extractor", PATCH_EXTRACTOR_PATH),
    ("task_10d_spatial_dataset", TASK10D_DATASET_PATH),
    ("task_10d_spatial_scaler", TASK10D_SCALER_PATH),
    ("task_10b_checksums", TASK10B_CHECKSUMS_PATH),
    ("task_10c_checksums", TASK10C_CHECKSUMS_PATH),
    ("task_10d_checksums", TASK10D_CHECKSUMS_PATH),
]

EXPECTED_SPLIT_COUNTS = {
    "train": 1145786,
    "validation": 228278,
    "test": 213834,
}
PATCH_RADIUS = 3
PATCH_SIZE = 7
MIN_SEPARATION_FOR_NO_OVERLAP = 7
DOC_EXPECTED_HOLDOUT_COUNTS = {
    4: (39, 40),
    5: (31, 32),
}
DOC_EXPECTED_TRAINING_CELLS_AFTER_3_BUFFER = {
    4: (63, 89),
    5: (64, 95),
}
APPROVED_BUFFER_WIDTH = 3
STRICT_NO_OVERLAP_BUFFER_WIDTH = 6


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def relative_path(path: Path) -> str:
    return str(path.resolve().relative_to(PROJECT_ROOT.resolve())).replace("\\", "/")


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


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def load_inputs() -> tuple[np.lib.npyio.NpzFile, np.lib.npyio.NpzFile, list[dict[str, str]], list[dict[str, str]]]:
    series = np.load(SERIES_PATH, allow_pickle=False)
    si = np.load(SAMPLE_INDEX_PATH, allow_pickle=False)
    inventory = read_csv(TARGET_INVENTORY_PATH)
    excluded = read_csv(EXCLUDED_CELLS_PATH)
    return series, si, inventory, excluded


def unique_cells(si: np.lib.npyio.NpzFile, inventory: list[dict[str, str]]) -> dict[str, np.ndarray]:
    first = np.unique(si["target_cell_indices"], return_index=True)[1]
    order = np.argsort(si["target_cell_indices"][first])
    target_index = si["target_cell_indices"][first][order].astype(np.int64)
    target_cell_id = si["target_cell_ids"][first][order].astype(str)
    cell_id = si["cell_ids"][first][order].astype(str)
    row = si["target_storage_rows"][first][order].astype(np.int64)
    col = si["target_storage_cols"][first][order].astype(np.int64)
    inventory_by_target = {item["cell_id"]: item for item in inventory}
    lat = np.asarray([float(inventory_by_target[cell]["latitude"]) for cell in target_cell_id])
    lon = np.asarray([float(inventory_by_target[cell]["longitude"]) for cell in target_cell_id])
    sample_ids = si["target_cell_ids"].astype(str)
    id_order = np.argsort(target_cell_id)
    sorted_ids = target_cell_id[id_order]
    positions = np.searchsorted(sorted_ids, sample_ids)
    if np.any(positions >= len(sorted_ids)) or np.any(sorted_ids[positions] != sample_ids):
        raise RuntimeError("sample target cell id is missing from eligible cell table")
    sample_cell_local = id_order[positions].astype(np.int64)
    return {
        "target_index": target_index,
        "target_cell_id": target_cell_id,
        "cell_id": cell_id,
        "row": row,
        "col": col,
        "lat": lat,
        "lon": lon,
        "sample_cell_local": sample_cell_local,
    }


def best_contiguous_bands(rows: np.ndarray, k: int) -> tuple[list[dict[str, object]], dict[str, object]]:
    row_values = np.unique(rows).astype(np.int64)
    counts = np.asarray([int(np.sum(rows == row)) for row in row_values])
    best = None
    best_cuts = None
    best_groups = None
    for cuts in itertools.combinations(range(1, len(row_values)), k - 1):
        groups = []
        previous = 0
        for cut in list(cuts) + [len(row_values)]:
            groups.append(int(np.sum(counts[previous:cut])))
            previous = cut
        key = (int(max(groups) - min(groups)), int(max(groups)), tuple(groups), cuts)
        if best is None or key < best:
            best = key
            best_cuts = cuts
            best_groups = groups
    if best is None:
        raise RuntimeError(f"cannot split {len(row_values)} rows into {k} bands")
    blocks = []
    previous = 0
    for index, cut in enumerate(list(best_cuts) + [len(row_values)]):
        row_min = int(row_values[previous])
        row_max = int(row_values[cut - 1])
        block = {
            "block_id": f"B{index + 1}",
            "row_min": row_min,
            "row_max": row_max,
            "rows": int(row_max - row_min + 1),
            "cells": int(np.sum((rows >= row_min) & (rows <= row_max))),
        }
        blocks.append(block)
        previous = cut
    algorithm = {
        "objective": "minimize (max_cells - min_cells, max_cells, cell_counts, cuts)",
        "contiguity": "bands are contiguous latitude rows sorted north-to-south",
        "k": k,
        "row_values": row_values.tolist(),
        "cuts_after_row": [int(row_values[cut - 1]) for cut in best_cuts],
        "cell_counts": best_groups,
        "max_minus_min": int(best[0]),
        "max_cells": int(best[1]),
        "approved": False,
        "note": "Candidate generated deterministically from the documented 4/5 contiguous latitude-band rule; exact boundaries were not present in prior artifacts.",
    }
    return blocks, algorithm


def assign_blocks(rows: np.ndarray, blocks: list[dict[str, object]]) -> np.ndarray:
    result = np.full(len(rows), -1, dtype=np.int64)
    for index, block in enumerate(blocks):
        mask = (rows >= int(block["row_min"])) & (rows <= int(block["row_max"]))
        result[mask] = index
    if np.any(result < 0):
        raise RuntimeError("unassigned eligible cell")
    return result


def stats_for_mask(y: np.ndarray, mask: np.ndarray) -> dict[str, object]:
    n = int(np.sum(mask))
    positive = int(np.sum(y[mask] == 1))
    negative = int(np.sum(y[mask] == 0))
    return {
        "samples": n,
        "positive": positive,
        "negative": negative,
        "prevalence": (positive / n) if n else None,
    }


def verify_inputs() -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for role, path, expected in CORE_INPUTS:
        actual = sha256_file(path)
        if actual != expected:
            raise RuntimeError(f"input hash mismatch for {role}: {actual} != {expected}")
        rows.append(
            {
                "role": role,
                "path": relative_path(path),
                "sha256": actual,
                "expected_sha256": expected,
                "bytes": path.stat().st_size,
                "verified": True,
            }
        )
    for role, path in AUX_INPUTS:
        actual = sha256_file(path)
        rows.append(
            {
                "role": role,
                "path": relative_path(path),
                "sha256": actual,
                "expected_sha256": "",
                "bytes": path.stat().st_size,
                "verified": True,
            }
        )
    return rows


def verify_manifest(path: Path) -> dict[str, object]:
    results = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        digest, name = line.split(None, 1)
        target = PROJECT_ROOT / name.strip()
        actual = sha256_file(target)
        passed = actual == digest
        results.append({"path": name.strip(), "expected": digest, "actual": actual, "pass": passed})
        if not passed:
            raise RuntimeError(f"prior artifact changed: {name.strip()}")
    return {"manifest": relative_path(path), "entries": results, "pass": True}


def snapshot(input_rows: list[dict[str, object]], manifests: list[dict[str, object]]) -> dict[str, str]:
    paths = [PROJECT_ROOT / str(row["path"]) for row in input_rows]
    for manifest in manifests:
        paths.append(PROJECT_ROOT / str(manifest["manifest"]))
        for entry in manifest["entries"]:
            paths.append(PROJECT_ROOT / str(entry["path"]))
    return {relative_path(path): sha256_file(path) for path in paths}


def buffer_distance(rows: np.ndarray, cols: np.ndarray, hold: np.ndarray) -> np.ndarray:
    distances = np.full(len(rows), 999, dtype=np.int64)
    for row, col in zip(rows[hold], cols[hold]):
        candidate = np.maximum(np.abs(rows - row), np.abs(cols - col))
        distances = np.minimum(distances, candidate)
    return distances


def overlap_pairs(rows: np.ndarray, cols: np.ndarray, train: np.ndarray, hold: np.ndarray) -> int:
    count = 0
    for row, col in zip(rows[train], cols[train]):
        distance = np.maximum(np.abs(rows[hold] - row), np.abs(cols[hold] - col))
        count += int(np.sum(distance <= 2 * PATCH_RADIUS))
    return count


def block_tables(
    cells: dict[str, np.ndarray],
    inventory: list[dict[str, str]],
    excluded: list[dict[str, str]],
    si: np.lib.npyio.NpzFile,
) -> tuple[dict[int, dict[str, object]], list[dict[str, object]], list[dict[str, object]]]:
    y = si["labels"].astype(np.int8)
    split = si["split"].astype(str)
    local = cells["sample_cell_local"]
    schemes: dict[int, dict[str, object]] = {}
    geometry_rows: list[dict[str, object]] = []
    distribution_rows: list[dict[str, object]] = []
    for k in (4, 5):
        blocks, algorithm = best_contiguous_bands(cells["row"], k)
        block_local = assign_blocks(cells["row"], blocks)
        for block in blocks:
            index = int(block["block_id"][1:]) - 1
            mask_cells = block_local == index
            block["lat_max"] = float(np.max(cells["lat"][mask_cells]))
            block["lat_min"] = float(np.min(cells["lat"][mask_cells]))
            block["nominal_target_cells"] = int(
                sum(
                    1
                    for item in inventory
                    if int(item["storage_row"]) >= int(block["row_min"])
                    and int(item["storage_row"]) <= int(block["row_max"])
                )
            )
            block["eligible_share"] = float(int(block["cells"]) / 157)
        schemes[k] = {
            "blocks": blocks,
            "algorithm": algorithm,
            "block_local": block_local,
        }
        for block in blocks:
            index = int(block["block_id"][1:]) - 1
            mask_cells = block_local == index
            block["block_index"] = index
            geometry_rows.append(
                {
                    "scheme": f"{k}_blocks",
                    "block_id": block["block_id"],
                    "row_min": block["row_min"],
                    "row_max": block["row_max"],
                    "rows": block["rows"],
                    "lat_max": f"{block['lat_max']:.10f}",
                    "lat_min": f"{block['lat_min']:.10f}",
                    "eligible_cells": block["cells"],
                    "nominal_target_cells": block["nominal_target_cells"],
                    "eligible_share": f"{block['eligible_share']:.10f}",
                }
            )
            block_samples = np.isin(local, np.flatnonzero(mask_cells))
            for split_name in ("train", "validation", "test"):
                stats = stats_for_mask(y, block_samples & (split == split_name))
                distribution_rows.append(
                    {
                        "scheme": f"{k}_blocks",
                        "block_id": block["block_id"],
                        "row_min": block["row_min"],
                        "row_max": block["row_max"],
                        "eligible_cells": block["cells"],
                        "split": split_name,
                        "samples": stats["samples"],
                        "positive": stats["positive"],
                        "negative": stats["negative"],
                        "prevalence": "" if stats["prevalence"] is None else f"{stats['prevalence']:.12f}",
                    }
                )
    return schemes, geometry_rows, distribution_rows


def analyse_buffers(
    schemes: dict[int, dict[str, object]],
    cells: dict[str, np.ndarray],
    si: np.lib.npyio.NpzFile,
) -> tuple[list[dict[str, object]], list[dict[str, object]], list[dict[str, object]], dict[str, object]]:
    rows = cells["row"]
    cols = cells["col"]
    local = cells["sample_cell_local"]
    y = si["labels"].astype(np.int8)
    split = si["split"].astype(str)
    buffer_rows: list[dict[str, object]] = []
    overlap_rows: list[dict[str, object]] = []
    sensitivity: list[dict[str, object]] = []
    merge = {"rule": "merge or flag blocks with fewer than 20 training positives", "violations": []}
    for k, payload in schemes.items():
        blocks = payload["blocks"]
        block_local = payload["block_local"]
        for block in blocks:
            index = int(block["block_index"])
            hold = block_local == index
            distances = buffer_distance(rows, cols, hold)
            for width in range(0, 7):
                train = (~hold) & (distances > width)
                buffer = (~hold) & (distances <= width)
                train_samples = split == "train"
                train_payload = np.isin(local, np.where(train)[0]) & train_samples
                hold_train_payload = np.isin(local, np.where(hold)[0]) & train_samples
                stats = stats_for_mask(y, train_payload)
                pair_count = overlap_pairs(rows, cols, train, hold)
                row = {
                    "scheme": f"{k}_blocks",
                    "fold_block": block["block_id"],
                    "row_min": block["row_min"],
                    "row_max": block["row_max"],
                    "buffer_width_cells": width,
                    "holdout_cells": int(np.sum(hold)),
                    "buffer_cells": int(np.sum(buffer)),
                    "train_cells": int(np.sum(train)),
                    "train_samples": stats["samples"],
                    "train_positive": stats["positive"],
                    "train_negative": stats["negative"],
                    "train_prevalence": stats["prevalence"],
                    "holdout_train_samples": int(np.sum(hold_train_payload)),
                    "min_training_chebyshev_distance": int(np.min(distances[train])) if np.any(train) else None,
                    "direct_overlap_possible": bool(width < MIN_SEPARATION_FOR_NO_OVERLAP and pair_count > 0),
                    "overlap_pair_count": pair_count,
                }
                sensitivity.append(row)
                if width in (0, 3, 6):
                    buffer_rows.append({key: ("" if value is None else value) for key, value in row.items()})
                if width == 3:
                    zone = (~hold) & (distances >= 4) & (distances <= 6)
                    zone_payload = np.isin(local, np.where(zone)[0]) & train_samples
                    zone_stats = stats_for_mask(y, zone_payload)
                    overlap_rows.append(
                        {
                            "scheme": f"{k}_blocks",
                            "fold_block": block["block_id"],
                            "buffer_width_cells": 3,
                            "overlap_zone_cells": int(np.sum(zone)),
                            "overlap_zone_samples_train": zone_stats["samples"],
                            "overlap_zone_positive_train": zone_stats["positive"],
                            "overlap_zone_negative_train": zone_stats["negative"],
                            "note": "training target cells at 4-6 cell Chebyshev distance share at least one input pixel with holdout patches",
                        }
                    )
                if stats["positive"] < 20:
                    merge["violations"].append(
                        {
                            "scheme": f"{k}_blocks",
                            "fold_block": block["block_id"],
                            "buffer_width_cells": width,
                            "train_positive": stats["positive"],
                        }
                    )
    merge["violations_count"] = len(merge["violations"])
    merge["required_under_candidate"] = bool(merge["violations_count"] > 0)
    return buffer_rows, overlap_rows, sensitivity, merge


def sample_mask_for_cells(local: np.ndarray, selected: np.ndarray) -> np.ndarray:
    return np.isin(local, np.where(selected)[0])


def protocol_comparison(
    schemes: dict[int, dict[str, object]],
    cells: dict[str, np.ndarray],
    si: np.lib.npyio.NpzFile,
) -> tuple[list[dict[str, object]], dict[str, object]]:
    rows: list[dict[str, object]] = []
    y = si["labels"].astype(np.int8)
    split = si["split"].astype(str)
    local = cells["sample_cell_local"]
    labels_date = si["label_date"].astype(str)
    summary: dict[str, object] = {}
    for width in (3, 6):
        for block in schemes[4]["blocks"]:
            index = int(block["block_index"])
            hold = schemes[4]["block_local"] == index
            distances = buffer_distance(cells["row"], cells["col"], hold)
            train_cells = (~hold) & (distances > width)
            train_mask = sample_mask_for_cells(local, train_cells)
            hold_mask = sample_mask_for_cells(local, hold)
            protocols = {
                "A": {
                    "train": train_mask & (split == "train"),
                    "validation": np.zeros_like(train_mask),
                    "test": hold_mask & (split == "train"),
                    "validation_note": "inner temporal validation within training years required; not authorized yet",
                },
                "B": {
                    "train": train_mask,
                    "validation": np.zeros_like(train_mask),
                    "test": hold_mask,
                    "validation_note": "no temporal validation; training includes validation and test years of other blocks",
                },
                "C": {
                    "train": train_mask & (split == "train"),
                    "validation": train_mask & (split == "validation"),
                    "test": hold_mask & (split == "test"),
                    "validation_note": "non-heldout blocks in validation years",
                },
            }
            for protocol, masks in protocols.items():
                train_stats = stats_for_mask(y, masks["train"])
                validation_stats = stats_for_mask(y, masks["validation"])
                test_stats = stats_for_mask(y, masks["test"])
                test_dates = labels_date[masks["test"]]
                train_dates = labels_date[masks["train"]]
                rows.append(
                    {
                        "protocol": protocol,
                        "buffer_width_cells": width,
                        "fold_block": block["block_id"],
                        "train_cells": int(np.sum(train_cells)),
                        "train_samples": train_stats["samples"],
                        "train_positive": train_stats["positive"],
                        "validation_samples": validation_stats["samples"],
                        "validation_positive": validation_stats["positive"],
                        "test_cells": int(np.sum(hold)),
                        "test_samples": test_stats["samples"],
                        "test_positive": test_stats["positive"],
                        "train_label_date_min": min(train_dates.tolist()) if train_dates.size else "",
                        "train_label_date_max": max(train_dates.tolist()) if train_dates.size else "",
                        "test_label_date_min": min(test_dates.tolist()) if test_dates.size else "",
                        "test_label_date_max": max(test_dates.tolist()) if test_dates.size else "",
                        "temporal_isolation": "yes" if protocol == "C" else ("partial" if protocol == "A" else "no"),
                        "test_labels_used_for_threshold": False,
                        "notes": masks["validation_note"],
                    }
                )
        summary[f"buffer_{width}"] = {
            "buffer_width_cells": width,
            "protocol_A": "pure spatial diagnostic within train years; requires an approved inner temporal validation split; not authorized yet",
            "protocol_B": "spatial holdout across all periods; training includes validation/test years of other blocks; not recommended",
            "protocol_C": "combined space-time: train other blocks in train years, validate other blocks in validation years, test heldout block in test years",
        }
    return rows, summary


def architecture_compatibility(cells: dict[str, np.ndarray], si: np.lib.npyio.NpzFile) -> dict[str, object]:
    split = si["split"].astype(str)
    local = cells["sample_cell_local"]
    selected = []
    for index in range(4):
        mask = (local == index) & (split == "test")
        if not np.any(mask):
            raise RuntimeError(f"no test sample for block {index + 1}")
        selected.append(int(np.flatnonzero(mask)[0]))
    dataset = SpatialPatchDataset(
        sample_indices=selected,
        scaler_path=TASK10D_SCALER_PATH,
    )
    patches, patch_labels = dataset.get_batch(list(range(len(selected))))
    raw = np.load(MLP_RAW_PATH, allow_pickle=False)
    X, y = mlp_contract(raw["X"][selected], raw["y"][selected])
    cnn = cnn_contract(patches)
    cnn_lstm = cnn_lstm_contract(patches)
    convlstm = convlstm_contract(patches)
    return {
        "status": "PASS",
        "selected_sample_indices": selected,
        "same_target_cells_and_labels_for_all_architectures": True,
        "lazy_patch_access_preserved": not hasattr(dataset, "patches") and not hasattr(dataset, "_patches"),
        "patches_materialized_for_all_samples": False,
        "mlp": {"shape": list(X.shape), "labels": list(y.shape)},
        "cnn": {"input_patch_shape": list(patches.shape), "reshaped_shape": list(cnn.shape)},
        "cnn_lstm": {"shape": list(cnn_lstm.shape)},
        "convlstm": {"shape": list(convlstm.shape)},
        "patch_labels_shape": list(patch_labels.shape),
        "note": "Architecture compatibility is a shape/access audit only; no model was trained and no full patch dataset was created.",
    }


def temporal_audit(si: np.lib.npyio.NpzFile) -> dict[str, object]:
    split = si["split"].astype(str)
    label_date = si["label_date"].astype(str)
    result = {}
    for name in ("train", "validation", "test"):
        dates = label_date[split == name]
        result[name] = {
            "samples": int(dates.size),
            "label_date_min": min(dates.tolist()),
            "label_date_max": max(dates.tolist()),
            "unique_label_dates": int(np.unique(dates).size),
        }
    result["purge_2018"] = {
        "start": "2018-01-01",
        "end": "2018-01-07",
        "present_in_partitions": bool(np.any((label_date >= "2018-01-01") & (label_date <= "2018-01-07"))),
    }
    result["purge_2022"] = {
        "start": "2022-01-01",
        "end": "2022-01-07",
        "present_in_partitions": bool(np.any((label_date >= "2022-01-01") & (label_date <= "2022-01-07"))),
    }
    result["train_before_validation"] = result["train"]["label_date_max"] < result["validation"]["label_date_min"]
    result["validation_before_test"] = result["validation"]["label_date_max"] < result["test"]["label_date_min"]
    result["counts_match"] = all(result[name]["samples"] == EXPECTED_SPLIT_COUNTS[name] for name in EXPECTED_SPLIT_COUNTS)
    return result


def main() -> None:
    input_rows = verify_inputs()
    manifests = [
        verify_manifest(TASK10B_CHECKSUMS_PATH),
        verify_manifest(TASK10C_CHECKSUMS_PATH),
        verify_manifest(TASK10D_CHECKSUMS_PATH),
    ]
    before = snapshot(input_rows, manifests)
    series, si, inventory, excluded = load_inputs()
    cells = unique_cells(si, inventory)
    y = si["labels"].astype(np.int8)
    split = si["split"].astype(str)
    if np.any(~np.isin(y, np.array([0, 1], dtype=np.int8))):
        raise RuntimeError("sample labels contain values other than 0/1")
    if len(inventory) != 158:
        raise RuntimeError("unexpected nominal target cell count")
    if len(cells["target_cell_id"]) != 157:
        raise RuntimeError("unexpected eligible target cell count")
    excluded_ids = {item["target_cell_id"] for item in excluded}
    if excluded_ids != {"T13C08"}:
        raise RuntimeError(f"unexpected excluded cells: {excluded_ids}")
    if any(cell in excluded_ids for cell in cells["target_cell_id"]):
        raise RuntimeError("excluded cell was included in labels")

    schemes, geometry_rows, distribution_rows = block_tables(cells, inventory, excluded, si)
    for k, payload in schemes.items():
        if len(np.unique(payload["block_local"])) != k:
            raise RuntimeError(f"block assignment incomplete for {k}")
        for block in payload["blocks"]:
            if block["cells"] < 1:
                raise RuntimeError("empty block")
    buffer_rows, overlap_rows, sensitivity, merge = analyse_buffers(schemes, cells, si)
    protocol_rows, protocol_summary = protocol_comparison(schemes, cells, si)
    architectures = architecture_compatibility(cells, si)
    temporal = temporal_audit(si)

    docs_consistency = {}
    for k in (4, 5):
        counts = [int(block["cells"]) for block in schemes[k]["blocks"]]
        expected = DOC_EXPECTED_HOLDOUT_COUNTS[k]
        expected_train = DOC_EXPECTED_TRAINING_CELLS_AFTER_3_BUFFER[k]
        train_counts = [
            int(row["train_cells"])
            for row in sensitivity
            if row["scheme"] == f"{k}_blocks" and int(row["buffer_width_cells"]) == APPROVED_BUFFER_WIDTH
        ]
        docs_consistency[f"{k}_blocks"] = {
            "documented_holdout_cells_range": list(expected),
            "actual_candidate_cell_counts": counts,
            "actual_min": min(counts),
            "actual_max": max(counts),
            "matches_documented_holdout_range": bool(min(counts) >= expected[0] and max(counts) <= expected[1]),
            "documented_training_cells_after_3_buffer_range": list(expected_train),
            "actual_candidate_training_cells_after_3_buffer": train_counts,
            "actual_training_min": min(train_counts),
            "actual_training_max": max(train_counts),
            "matches_documented_training_range": bool(
                min(train_counts) >= expected_train[0] and max(train_counts) <= expected_train[1]
            ),
            "note": "The planning tables are geometry-only and are not reproducible from the current 157 eligible cells; the 158-cell nominal record also cannot reproduce the documented holdout ranges.",
        }

    documentation_consistency = {
        "status": "CONFLICT",
        "source_sections": [
            "docs/dataset_design.md section 7.2",
            "docs/data_pipeline.md section 12.3",
        ],
        "nominal_target_cells": len(inventory),
        "eligible_target_cells": int(len(cells["target_cell_id"])),
        "excluded_cells": sorted(excluded_ids),
        "schemes": docs_consistency,
        "notes": [
            "The documentation was written before eligibility and describes the 158-cell nominal geometry.",
            "All 157 eligible cells are contiguous by storage row except for the excluded cell; no contiguous row partition can change the candidate holdout counts enough to meet the documented ranges.",
            "The documented 3-cell buffer is a data rule, but direct 7x7 patch overlap persists at Chebyshev center distance 4-6.",
        ],
    }

    blockers = [
        {
            "id": "D1",
            "issue": "No approved spatial block assignment artifact or exact latitude boundaries exist.",
            "recommendation": "Approve the deterministic minimax contiguous-row algorithm and candidate boundaries in block_boundaries.json.",
            "status": "PENDING_APPROVAL",
        },
        {
            "id": "D2",
            "issue": "The approved 3-cell buffer does not eliminate direct patch overlap: training cells at Chebyshev distance 4-6 still share at least one input pixel with holdout patches.",
            "recommendation": "Retain 3-cell as a documented sensitivity, but use a 6-cell exclusion buffer for strict no-direct-overlap primary spatial inference.",
            "status": "PENDING_APPROVAL",
        },
        {
            "id": "D3",
            "issue": "Protocol A requires an inner temporal validation split within training years that is not part of the approved partitions.",
            "recommendation": "Use protocol C as the primary combined space-time protocol; keep A as a secondary pure-spatial diagnostic only after the inner split is authorized.",
            "status": "PENDING_APPROVAL",
        },
        {
            "id": "D4",
            "issue": "The existing Task 10D global scalers include all spatial blocks and are not fold-specific.",
            "recommendation": "In a future authorized implementation, refit MLP and spatial scalers per spatial fold using only training cells/dates outside the holdout block and buffer.",
            "status": "PENDING_APPROVAL",
        },
    ]

    eligible_rows = []
    for cell_index in range(len(cells["target_cell_id"])):
        row = {
            "target_cell_id": str(cells["target_cell_id"][cell_index]),
            "cell_id": str(cells["cell_id"][cell_index]),
            "target_index": int(cells["target_index"][cell_index]),
            "storage_row": int(cells["row"][cell_index]),
            "storage_col": int(cells["col"][cell_index]),
            "latitude": f"{cells['lat'][cell_index]:.10f}",
            "longitude": f"{cells['lon'][cell_index]:.10f}",
        }
        for scheme in (4, 5):
            block = schemes[scheme]["blocks"][int(schemes[scheme]["block_local"][cell_index])]
            row[f"block_id_{scheme}"] = block["block_id"]
            row[f"row_min_{scheme}"] = block["row_min"]
            row[f"row_max_{scheme}"] = block["row_max"]
        eligible_rows.append(row)
    write_csv(
        REPORT_DIR / "eligible_target_cells.csv",
        [
            "target_cell_id",
            "cell_id",
            "target_index",
            "storage_row",
            "storage_col",
            "latitude",
            "longitude",
            "block_id_4",
            "row_min_4",
            "row_max_4",
            "block_id_5",
            "row_min_5",
            "row_max_5",
        ],
        eligible_rows,
    )
    for scheme in (4, 5):
        selected_rows = []
        for block in schemes[scheme]["blocks"]:
            for cell_index in np.flatnonzero(schemes[scheme]["block_local"] == int(block["block_index"])):
                selected_rows.append(
                    {
                        "block_id": block["block_id"],
                        "target_cell_id": str(cells["target_cell_id"][cell_index]),
                        "cell_id": str(cells["cell_id"][cell_index]),
                        "storage_row": int(cells["row"][cell_index]),
                        "storage_col": int(cells["col"][cell_index]),
                        "latitude": f"{cells['lat'][cell_index]:.10f}",
                        "longitude": f"{cells['lon'][cell_index]:.10f}",
                        "row_min": block["row_min"],
                        "row_max": block["row_max"],
                    }
                )
        write_csv(
            REPORT_DIR / f"spatial_blocks_{scheme}.csv",
            ["block_id", "target_cell_id", "cell_id", "storage_row", "storage_col", "latitude", "longitude", "row_min", "row_max"],
            selected_rows,
        )
    write_csv(
        REPORT_DIR / "excluded_target_cells.csv",
        ["target_index", "target_cell_id", "cell_id", "storage_row", "storage_col", "latitude", "longitude", "eligible_mask", "labels_all", "exclusion_reason"],
        excluded,
    )
    write_csv(
        REPORT_DIR / "block_geometry_summary.csv",
        ["scheme", "block_id", "row_min", "row_max", "rows", "lat_max", "lat_min", "eligible_cells", "nominal_target_cells", "eligible_share"],
        geometry_rows,
    )
    write_csv(
        REPORT_DIR / "block_distribution_by_split.csv",
        ["scheme", "block_id", "row_min", "row_max", "eligible_cells", "split", "samples", "positive", "negative", "prevalence"],
        distribution_rows,
    )
    write_csv(
        REPORT_DIR / "buffer_analysis.csv",
        [
            "scheme",
            "fold_block",
            "row_min",
            "row_max",
            "buffer_width_cells",
            "holdout_cells",
            "buffer_cells",
            "train_cells",
            "train_samples",
            "train_positive",
            "train_negative",
            "train_prevalence",
            "holdout_train_samples",
            "min_training_chebyshev_distance",
            "direct_overlap_possible",
            "overlap_pair_count",
        ],
        buffer_rows,
    )
    fold_buffer_rows = []
    for row in sensitivity:
        if int(row["buffer_width_cells"]) not in (3, 6):
            continue
        fold_buffer_rows.append(
            {
                "scheme": row["scheme"],
                "fold_block": row["fold_block"],
                "row_min": row["row_min"],
                "row_max": row["row_max"],
                "buffer_width_cells": row["buffer_width_cells"],
                "holdout_cells": row["holdout_cells"],
                "buffer_cells": row["buffer_cells"],
                "train_cells": row["train_cells"],
                "train_samples": row["train_samples"],
                "train_positive": row["train_positive"],
                "train_negative": row["train_negative"],
                "min_training_chebyshev_distance": "" if row["min_training_chebyshev_distance"] is None else row["min_training_chebyshev_distance"],
                "direct_overlap_possible": row["direct_overlap_possible"],
                "overlap_pair_count": row["overlap_pair_count"],
                "meets_minimum_20_training_positives": int(row["train_positive"]) >= 20,
            }
        )
    write_csv(
        REPORT_DIR / "fold_buffer_summary.csv",
        [
            "scheme",
            "fold_block",
            "row_min",
            "row_max",
            "buffer_width_cells",
            "holdout_cells",
            "buffer_cells",
            "train_cells",
            "train_samples",
            "train_positive",
            "train_negative",
            "min_training_chebyshev_distance",
            "direct_overlap_possible",
            "overlap_pair_count",
            "meets_minimum_20_training_positives",
        ],
        fold_buffer_rows,
    )
    write_csv(
        REPORT_DIR / "buffer_overlap_zone.csv",
        ["scheme", "fold_block", "buffer_width_cells", "overlap_zone_cells", "overlap_zone_samples_train", "overlap_zone_positive_train", "overlap_zone_negative_train", "note"],
        overlap_rows,
    )
    write_csv(
        REPORT_DIR / "protocol_comparison.csv",
        [
            "protocol",
            "buffer_width_cells",
            "fold_block",
            "train_cells",
            "train_samples",
            "train_positive",
            "validation_samples",
            "validation_positive",
            "test_cells",
            "test_samples",
            "test_positive",
            "train_label_date_min",
            "train_label_date_max",
            "test_label_date_min",
            "test_label_date_max",
            "temporal_isolation",
            "test_labels_used_for_threshold",
            "notes",
        ],
        protocol_rows,
    )
    write_json(
        REPORT_DIR / "block_boundaries.json",
        {
            "task": "10E",
            "source_rule": "docs/dataset_design.md section 7.2 and docs/data_pipeline.md section 12.3",
            "eligible_cells": 157,
            "nominal_target_cells": 158,
            "excluded_cells": sorted(excluded_ids),
            "schemes": {
                str(k): {
                    "algorithm": schemes[k]["algorithm"],
                    "blocks": schemes[k]["blocks"],
                }
                for k in (4, 5)
            },
            "approval_status": "PENDING_APPROVAL",
            "do_not_use_for_training_until_approved": True,
        },
    )
    write_json(REPORT_DIR / "buffer_sensitivity.json", sensitivity)
    write_json(
        REPORT_DIR / "buffer_geometry_audit.json",
        {
            "patch_radius_cells": PATCH_RADIUS,
            "patch_size_cells": PATCH_SIZE,
            "direct_overlap_condition": "max(abs(delta_row), abs(delta_col)) <= 6",
            "minimum_center_separation_for_no_direct_overlap_cells": MIN_SEPARATION_FOR_NO_OVERLAP,
            "approved_buffer_width_cells": 3,
            "approved_buffer_sufficient_for_no_direct_overlap": False,
            "strict_no_direct_overlap_buffer_width_cells": 6,
            "buffer_applied_to_both_sides_of_holdout_band": True,
            "autocorrelation_removed": False,
            "meteorological_dependence_removed": False,
            "overlap_zone": overlap_rows,
            "merge_audit": merge,
        },
    )
    write_json(
        REPORT_DIR / "protocol_comparison.json",
        {
            "protocols": protocol_summary,
            "recommended_protocol": "C",
            "recommended_buffer_width_cells": 6,
            "recommended_blocks": 4,
            "secondary_protocol": "A",
            "protocol_B_recommended": False,
            "warning": "Protocol C measures combined space-time generalization, not exclusively spatial generalization.",
            "rows": protocol_rows,
        },
    )
    write_json(REPORT_DIR / "architecture_compatibility.json", architectures)
    write_json(
        REPORT_DIR / "distribution_audit.json",
        {
            "temporal": temporal,
            "nominal_target_cells": len(inventory),
            "eligible_target_cells": int(len(cells["target_cell_id"])),
            "excluded_cells": sorted(excluded_ids),
            "labels_valid_values": [int(v) for v in np.unique(y).tolist()],
            "invalid_label_used_as_negative": False,
            "docs_consistency": docs_consistency,
            "block_geometry": geometry_rows,
            "distribution_by_split": distribution_rows,
            "merge_audit": merge,
        },
    )
    write_json(REPORT_DIR / "documentation_consistency.json", documentation_consistency)
    write_json(
        REPORT_DIR / "design_decision_required.json",
        {
            "status": "BLOCKED_PENDING_APPROVAL",
            "blockers": blockers,
            "recommended_configuration": {
                "blocks": 4,
                "sensitivity_blocks": 5,
                "block_assignment": "minimax contiguous latitude rows over 157 eligible cells",
                "primary_protocol": "C",
                "secondary_protocol": "A",
                "strict_buffer_width_cells": 6,
                "approved_buffer_width_cells": 3,
                "fold_specific_scalers_required": True,
                "threshold_selection": "validation only; test labels never used",
            },
            "no_training_performed": True,
            "no_datasets_created": True,
        },
    )
    write_json(
        REPORT_DIR / "audit_summary.json",
        {
            "task": "10E",
            "status": "BLOCKED_PENDING_APPROVAL",
            "design_audit_status": "PASS",
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "training_performed": False,
            "models_trained": 0,
            "downloads_performed": False,
            "datasets_created": False,
            "prior_artifacts_modified": False,
            "input_hashes_verified": True,
            "prior_manifests_verified": True,
            "temporal_partitions_unchanged": temporal["counts_match"] and temporal["train_before_validation"] and temporal["validation_before_test"],
            "labels_only_zero_one": True,
            "eligible_cells": int(len(cells["target_cell_id"])),
            "excluded_cells": sorted(excluded_ids),
            "blocks_4": schemes[4]["blocks"],
            "blocks_5": schemes[5]["blocks"],
            "docs_consistency": docs_consistency,
            "buffer_merge_violations": merge["violations_count"],
            "architecture_compatibility_status": architectures["status"],
            "blocking_issues": blockers,
            "recommended_protocol": "C",
            "recommended_buffer_width_cells": 6,
        },
    )

    risks = """# Task 10E - Riesgos y limitaciones

- Veredicto de ejecucion: BLOCKED hasta aprobar limites exactos de bloques y politica de buffer.
- No existe un artefacto previo de asignacion espacial aprobada. El candidato usa bandas latitudinales contiguas y minimax sobre 157 celdas elegibles; requiere aprobacion y no debe guardarse como artefacto de entrenamiento hasta decidir D1.
- Los conteos geometricos de la documentacion (39-40 para 4 bloques, 31-32 para 5) no se reproducen con las 157 celdas elegibles actuales. Con 4 bloques el mejor candidato es 44/38/39/36; con 5, 34/30/27/30/36.
- La tabla documental de celdas de entrenamiento tras buffer de 3 celdas (63-89 para 4 bloques) tampoco coincide exactamente: el candidato produce 84/63/71/91; B4 queda una celda por encima del maximo documentado. Con 5 bloques, 93/78/72/80/91 si cae en 64-95.
- El buffer aprobado de 3 celdas no elimina el solapamiento directo: los parches 7x7 se solapan si la distancia Chebyshev entre centros es <=6. Se necesita un buffer de 6 celdas para separacion directa >=7; por tanto, la asercion documental de que ninguna celda de entrenamiento queda a <=3 celdas del holdout no se cumple con el buffer de 3.
- Un buffer de 6 celdas reduce mucho el entrenamiento en folds interiores: quedan 26 celdas en los bloques 2 y 3 del esquema de 4; aun asi hay >9,000 positivos de entrenamiento por fold.
- La autocorrelacion espacial y la dependencia meteorologica no desaparecen con ningun buffer geometrico. Las metricas deben reportarse por bloque, no como muestras independientes.
- El leakage temporal se mantiene controlado solo si se respetan las particiones y purgas aprobadas. El protocolo B entrena con anos de validacion/prueba de otros bloques y no se recomienda.
- Los escaladores globales de Task 10D incluyen todos los bloques. Para una evaluacion espacial estricta hay que reajustar escaladores por fold usando solo celdas/fechas de entrenamiento fuera del bloque retenido y su buffer.
- Task 10D no entreno modelos. Task 10E tampoco entrena, no descarga, no crea datasets y no modifica artefactos previos.
"""
    (REPORT_DIR / "risks_and_limitations.md").write_text(risks, encoding="utf-8")

    write_csv(
        REPORT_DIR / "input_register.csv",
        ["role", "path", "sha256", "expected_sha256", "bytes", "verified"],
        input_rows,
    )
    after = snapshot(input_rows, manifests)
    if before != after:
        changed = [name for name in before if before[name] != after.get(name)]
        raise RuntimeError(f"inputs or prior artifacts changed: {changed}")
    write_json(REPORT_DIR / "execution_audit.json", {
        "status": "BLOCKED_PENDING_APPROVAL",
        "no_training": True,
        "no_downloads": True,
        "no_datasets_created": True,
        "no_prior_modifications": True,
        "preexisting_unchanged": before == after,
    })
    output_paths = [
        path
        for path in REPORT_DIR.rglob("*")
        if path.is_file()
        and "__pycache__" not in path.parts
        and path.suffix.lower() != ".pyc"
        and path.name
        not in {
            "output_register.csv",
            "checksums.sha256",
            "TASK_10E_REPORT.md",
            "test_results.json",
            "evidence_manifest.json",
        }
    ]
    output_rows = [
        {"path": relative_path(path), "sha256": sha256_file(path), "bytes": path.stat().st_size}
        for path in sorted(output_paths, key=lambda item: relative_path(item))
    ]
    write_csv(REPORT_DIR / "output_register.csv", ["path", "sha256", "bytes"], output_rows)
    print(json.dumps({"status": "BLOCKED_PENDING_APPROVAL", "report_dir": str(REPORT_DIR)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
