from __future__ import annotations

import csv
import hashlib
import json
import math
from collections import Counter
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import numpy as np

from src.lib.settings import (
    DATA_ROOT,
    GEOGRAPHIC_MASKS_DIR,
    PROCESSED_DIR,
    REPO_ROOT,
    REPORT_ROOT,
    TARGET_DOMAIN_DIR,
)

ROOT = REPO_ROOT
PROCESSED = PROCESSED_DIR
TARGET_DOMAIN = TARGET_DOMAIN_DIR
GEO = GEOGRAPHIC_MASKS_DIR
REPORTS = REPORT_ROOT / "task_10b"
SCRIPTS = REPORTS / "scripts"
TESTS = REPORTS / "tests"

SERIES = PROCESSED / "imerg_v07_manabi_timeseries.npz"
SERIES_SHA = PROCESSED / "imerg_v07_manabi_timeseries.sha256"
SERIES_META = PROCESSED / "imerg_v07_manabi_timeseries_metadata.json"
THRESH_NPZ = PROCESSED / "imerg_v07_manabi_thresholds.npz"
THRESH_META = PROCESSED / "imerg_v07_manabi_thresholds_metadata.json"
THRESH_SHA = PROCESSED / "imerg_v07_manabi_thresholds.sha256"
TARGET_MASK = TARGET_DOMAIN / "polygon_target_mask.npz"
TARGET_INV = TARGET_DOMAIN / "target_cell_inventory.csv"
TARGET_META = TARGET_DOMAIN / "target_mask_metadata.json"
LAND_MASK = GEO / "land_mask.npz"
GEO_MASK = GEO / "geographic_target_mask.npz"
LAND_INV = GEO / "land_cell_inventory.csv"
GEO_CONFLICTS = GEO / "geographic_conflicts.csv"
GEO_CHECKSUMS = GEO / "checksums.sha256"
GEO_META = GEO / "geographic_mask_metadata.json"
TASK10A_CHECKSUMS = DATA_ROOT / "task_10a_threshold_analysis" / "checksums.sha256"

LABELS_NPZ = PROCESSED / "imerg_v07_manabi_labels.npz"
LABELS_META = PROCESSED / "imerg_v07_manabi_labels_metadata.json"
LABELS_BY_CELL = REPORTS / "labels_by_cell.csv"
LABELS_BY_SPLIT = REPORTS / "labels_by_split.csv"
TEMPORAL_AUDIT = REPORTS / "temporal_audit.csv"
TEMPORAL_AUDIT_SUMMARY = REPORTS / "temporal_audit_summary.json"
CELL_MAP = REPORTS / "cell_id_map.csv"
EXCLUDED_CELLS = REPORTS / "excluded_cells.csv"
INPUT_HASHES = REPORTS / "input_hashes.csv"
BLOCKED_REPORT = REPORTS / "BLOCKED_REPORT.md"

EXPECTED_SERIES_SHA = "157a004b076ef40714e4e5d64f51f108e5f61fb30e32fa9a6da6a1b959cfe017"
EXPECTED_THRESH_SHA = "960f02baaeaf7e27a41c5d12ce4ddbb9f44357695dc18f9717d9303b1aa1014e"
EXPECTED_TARGET_MASK_SHA = "596629f77548f6df7cb5dae3b0cf57e93836f624569b38503e850e4ad879b039"
EXPECTED_TARGET_INV_SHA = "63c059c2e6ab95610773ba103945df189bcd65bcb544f1986a060e082325b81d"
EXPECTED_LAND_SHA = "9a651e9817aa16425dfbaefde007fd8120972dbcedde308ce453ba1f213d1899"
EXPECTED_GEO_SHA = "e3effb88bed57e0d6f215b824db289cb9556f8a625ffa27f0e876f60e0b7329c"
EXPECTED_CONFLICTS_SHA = "bef561b70802c3773498335791a2e467ffb91f23d82f6426c713cc4dfc18f492"

FILL_VALUE = np.float32(-9999.9)
FILL_VALUE_TEXT = "-9999.9"
TRAIN_START = "1998-01-08"
TRAIN_END = "2017-12-31"
WET_THRESHOLD = 1.0

PARTITIONS = (
    ("train", date(1998, 1, 8), date(2017, 12, 31), 7298),
    ("validation", date(2018, 1, 8), date(2021, 12, 31), 1454),
    ("test", date(2022, 1, 8), date(2025, 9, 30), 1362),
)
PURGE_RANGES = (
    (date(2018, 1, 1), date(2018, 1, 7)),
    (date(2022, 1, 1), date(2022, 1, 7)),
)


class PreflightError(RuntimeError):
    pass


def require(condition: bool, message: str) -> None:
    if not condition:
        raise PreflightError(message)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def rel(path: Path) -> str:
    return path.resolve().relative_to(ROOT).as_posix()


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def parse_manifest(path: Path) -> dict[str, str]:
    entries: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        digest, relpath = line.split("  ", 1)
        entries[relpath] = digest
    return entries


def verify_manifest_entry(entries: dict[str, str], path: Path) -> None:
    key = rel(path)
    if key not in entries and path.name in entries:
        key = path.name
    require(key in entries, f"manifest does not contain {key}")
    actual = sha256_file(path)
    require(actual == entries[key], f"hash mismatch for {key}: {actual} != {entries[key]}")


def fmt(value: float) -> str:
    if value is None or not math.isfinite(float(value)):
        return ""
    return f"{float(value):.10f}"


def fmt_g(value: float) -> str:
    if value is None or not math.isfinite(float(value)):
        return ""
    return f"{float(value):.12g}"


def date_range(start: date, end: date) -> list[str]:
    return [(start + timedelta(days=offset)).isoformat() for offset in range((end - start).days + 1)]


def purge_dates() -> list[str]:
    result = []
    for start, end in PURGE_RANGES:
        result.extend(date_range(start, end))
    return result


def fail_report(error: Exception) -> None:
    REPORTS.mkdir(parents=True, exist_ok=True)
    text = "\n".join(
        [
            "# Task 10B - BLOCKED",
            "",
            "**Verdict: BLOCKED**",
            "",
            "The label generator stopped before writing final artifacts because a mandatory preflight check failed.",
            "",
            "## Blocking reason",
            "",
            "```text",
            str(error),
            "```",
            "",
            "## Inputs inspected",
            "",
            f"- series: `{rel(SERIES)}`",
            f"- thresholds: `{rel(THRESH_NPZ)}`",
            f"- threshold metadata: `{rel(THRESH_META)}`",
            f"- target mask: `{rel(TARGET_MASK)}`",
            f"- target inventory: `{rel(TARGET_INV)}`",
            f"- land mask: `{rel(LAND_MASK)}`",
            f"- geographic target mask: `{rel(GEO_MASK)}`",
            "",
            "No thresholds, masks, series data or previous task artifacts were modified.",
            "",
        ]
    )
    BLOCKED_REPORT.write_text(text, encoding="utf-8")
    print(f"BLOCKED: {error}")
    print(f"Blocking report: {BLOCKED_REPORT}")


def preflight() -> dict[str, object]:
    required_paths = [
        SERIES,
        SERIES_SHA,
        SERIES_META,
        THRESH_NPZ,
        THRESH_META,
        THRESH_SHA,
        TARGET_MASK,
        TARGET_INV,
        TARGET_META,
        LAND_MASK,
        GEO_MASK,
        LAND_INV,
        GEO_CONFLICTS,
        GEO_CHECKSUMS,
        GEO_META,
        TASK10A_CHECKSUMS,
    ]
    missing = [path for path in required_paths if not path.exists()]
    require(not missing, "missing required inputs: " + "; ".join(str(path) for path in missing))

    series_sha = sha256_file(SERIES)
    require(series_sha == EXPECTED_SERIES_SHA, f"series SHA-256 mismatch: {series_sha}")
    require(THRESH_NPZ.exists(), "threshold NPZ missing")
    threshold_sha = sha256_file(THRESH_NPZ)
    require(threshold_sha == EXPECTED_THRESH_SHA, f"threshold NPZ SHA-256 mismatch: {threshold_sha}")
    require(sha256_file(TARGET_MASK) == EXPECTED_TARGET_MASK_SHA, "target mask SHA-256 mismatch")
    require(sha256_file(TARGET_INV) == EXPECTED_TARGET_INV_SHA, "target inventory SHA-256 mismatch")
    require(sha256_file(LAND_MASK) == EXPECTED_LAND_SHA, "land mask SHA-256 mismatch")
    require(sha256_file(GEO_MASK) == EXPECTED_GEO_SHA, "geographic target mask SHA-256 mismatch")
    require(sha256_file(GEO_CONFLICTS) == EXPECTED_CONFLICTS_SHA, "geographic conflicts SHA-256 mismatch")

    series_manifest = parse_manifest(SERIES_SHA)
    verify_manifest_entry(series_manifest, SERIES)
    threshold_manifest = parse_manifest(THRESH_SHA)
    verify_manifest_entry(threshold_manifest, THRESH_NPZ)
    task10a_manifest = parse_manifest(TASK10A_CHECKSUMS)
    for path in (THRESH_NPZ, THRESH_META, THRESH_SHA):
        verify_manifest_entry(task10a_manifest, path)
    geo_manifest = parse_manifest(GEO_CHECKSUMS)
    for path in (LAND_MASK, GEO_MASK, GEO_CONFLICTS, LAND_INV, GEO_META):
        verify_manifest_entry(geo_manifest, path)

    target_meta = json.loads(TARGET_META.read_text(encoding="utf-8"))
    require(target_meta["verdict"].startswith("PASS"), "target mask metadata verdict is not PASS")
    require(target_meta["scope"]["target_count"] == 158, "target mask metadata target count mismatch")
    require(target_meta["artifacts"]["polygon_target_mask.npz"]["sha256"] == EXPECTED_TARGET_MASK_SHA, "target mask metadata hash mismatch")
    require(target_meta["artifacts"]["target_cell_inventory.csv"]["sha256"] == EXPECTED_TARGET_INV_SHA, "target inventory metadata hash mismatch")

    threshold_meta = json.loads(THRESH_META.read_text(encoding="utf-8"))
    require(threshold_meta["status"] == "PASS", "threshold metadata status is not PASS")
    require(threshold_meta["training_label_dates"]["start"] == TRAIN_START, "threshold training start mismatch")
    require(threshold_meta["training_label_dates"]["end"] == TRAIN_END, "threshold training end mismatch")
    require(threshold_meta["training_label_dates"]["days"] == 7298, "threshold training day count mismatch")
    require(threshold_meta["quantile_method"] == "numpy.percentile(method='linear')", "unexpected quantile method")
    require(threshold_meta["counts"]["final_eligible_cells"] == 157, "threshold final eligibility count mismatch")
    require(threshold_meta["thresholds"]["npz_sha256"] == threshold_sha, "threshold metadata hash mismatch")
    require((DATA_ROOT / "task_10a_threshold_analysis" / "thresholds_metadata.json").read_bytes() == THRESH_META.read_bytes(), "threshold metadata copies differ")

    target = np.load(TARGET_MASK, allow_pickle=False)
    land = np.load(LAND_MASK, allow_pickle=False)
    geographic = np.load(GEO_MASK, allow_pickle=False)
    thresholds = np.load(THRESH_NPZ, allow_pickle=False)
    series = np.load(SERIES, allow_pickle=False)
    require("polygon_target_mask" in target.files, "target mask key missing")
    require("land_mask" in land.files, "land mask key missing")
    require("geographic_target_mask" in geographic.files, "geographic mask key missing")
    polygon_mask = target["polygon_target_mask"].astype(bool)
    land_mask = land["land_mask"].astype(bool)
    geographic_mask = geographic["geographic_target_mask"].astype(bool)
    require(polygon_mask.shape == (29, 21), "unexpected target mask shape")
    require(land_mask.shape == (29, 21), "unexpected land mask shape")
    require(geographic_mask.shape == (29, 21), "unexpected geographic mask shape")
    require(int(polygon_mask.sum()) == 158, "unexpected polygon target count")
    require(int(land_mask.sum()) == 400, "unexpected land count")
    require(int(geographic_mask.sum()) == 157, "unexpected geographic target count")
    require(np.array_equal(geographic_mask, polygon_mask & land_mask), "geographic target mask is not polygon AND land")
    require(np.array_equal(geographic["polygon_target_mask"], polygon_mask), "embedded polygon mask differs")
    require(np.array_equal(geographic["land_mask"], land_mask), "embedded land mask differs")
    require([tuple(map(int, item)) for item in np.argwhere(polygon_mask & ~land_mask).tolist()] == [(13, 8)], "unexpected target-land conflicts")

    lat = series["lat"].astype(np.float64)
    lon = series["lon"].astype(np.float64)
    dates = series["dates"].astype(str)
    precipitation = series["precipitation"]
    precipitation_count = series["precipitation_cnt"]
    require(dates.shape == (10135,), "unexpected date vector shape")
    require(precipitation.shape == (10135, 29, 21), "unexpected precipitation shape")
    require(precipitation_count.shape == (10135, 29, 21), "unexpected count shape")
    require(dates[0] == "1998-01-01" and dates[-1] == "2025-09-30", "unexpected series date bounds")
    require(np.all(dates[1:] > dates[:-1]), "series dates are not strictly increasing")
    require(len(set(dates.tolist())) == len(dates), "duplicate series dates")
    require(np.all(np.diff(lat) < 0), "latitude is not descending")
    require(np.all(np.diff(lon) > 0), "longitude is not ascending")
    require(np.array_equal(lat, target["lat"].astype(np.float64)), "series/target-mask latitude mismatch")
    require(np.array_equal(lon, target["lon"].astype(np.float64)), "series/target-mask longitude mismatch")
    require(np.array_equal(lat, geographic["lat"].astype(np.float64)), "series/geographic-mask latitude mismatch")
    require(np.array_equal(lon, geographic["lon"].astype(np.float64)), "series/geographic-mask longitude mismatch")

    inventory = read_csv(TARGET_INV)
    require(len(inventory) == 158, f"expected 158 inventory rows, found {len(inventory)}")
    inventory.sort(key=lambda row: int(row["target_index"]))
    target_index = np.array([int(row["target_index"]) for row in inventory], dtype=np.int64)
    storage_row = np.array([int(row["storage_row"]) for row in inventory], dtype=np.int64)
    storage_col = np.array([int(row["storage_col"]) for row in inventory], dtype=np.int64)
    dap4_lat_index = np.array([int(row["dap4_lat_index"]) for row in inventory], dtype=np.int64)
    dap4_lon_index = np.array([int(row["dap4_lon_index"]) for row in inventory], dtype=np.int64)
    latitude = np.array([float(row["latitude"]) for row in inventory], dtype=np.float64)
    longitude = np.array([float(row["longitude"]) for row in inventory], dtype=np.float64)
    target_cell_ids = np.array([row["cell_id"] for row in inventory], dtype="<U6")
    cell_ids = np.array([f"G{int(row['storage_row']):02d}C{int(row['storage_col']):02d}" for row in inventory], dtype="<U6")
    require(np.array_equal(target_index, np.arange(1, 159)), "inventory target_index is not 1..158")
    require(len(set(target_cell_ids.tolist())) == 158, "duplicate original target cell identifiers")
    require(len(set(cell_ids.tolist())) == 158, "duplicate geographic cell identifiers")
    require(np.all(polygon_mask[storage_row, storage_col]), "inventory cell outside polygon target mask")
    require(np.allclose(latitude, lat[storage_row], rtol=0.0, atol=1e-10), "inventory latitude mismatch")
    require(np.allclose(longitude, lon[storage_col], rtol=0.0, atol=1e-10), "inventory longitude mismatch")

    threshold_index = thresholds["target_index"].astype(np.int64)
    threshold_cell_ids = thresholds["cell_id"].astype(str)
    threshold_target_ids = thresholds["target_cell_id"].astype(str)
    threshold_row = thresholds["storage_row"].astype(np.int64)
    threshold_col = thresholds["storage_col"].astype(np.int64)
    threshold_lat = thresholds["latitude"].astype(np.float64)
    threshold_lon = thresholds["longitude"].astype(np.float64)
    q95_all = thresholds["q95_all"].astype(np.float64)
    final_eligible = thresholds["final_eligible"].astype(bool)
    require(np.array_equal(threshold_index, np.arange(1, 159)), "threshold target_index is not 1..158")
    require(np.array_equal(threshold_cell_ids, cell_ids), "threshold geographic cell order mismatch")
    require(np.array_equal(threshold_target_ids, target_cell_ids), "threshold original target order mismatch")
    require(np.array_equal(threshold_row, storage_row), "threshold storage_row order mismatch")
    require(np.array_equal(threshold_col, storage_col), "threshold storage_col order mismatch")
    require(np.allclose(threshold_lat, latitude, rtol=0.0, atol=1e-10), "threshold latitude order mismatch")
    require(np.allclose(threshold_lon, longitude, rtol=0.0, atol=1e-10), "threshold longitude order mismatch")
    require(q95_all.shape == (158,), "threshold q95_all shape mismatch")
    require(np.all(np.isfinite(q95_all)), "non-finite q95_all threshold")
    require(np.all(q95_all > 0), "non-positive q95_all threshold")
    require(int(final_eligible.sum()) == 157, "threshold final eligibility count mismatch")
    g13_index = int(np.where(cell_ids == "G13C08")[0][0])
    require(g13_index == 65, f"G13C08 index mismatch: {g13_index}")
    require(target_index[g13_index] == 66 and target_cell_ids[g13_index] == "T13C08", "G13C08 inventory mapping mismatch")
    require(not bool(final_eligible[g13_index]), "G13C08 must not be final eligible")
    require(bool(geographic_mask[storage_row[g13_index], storage_col[g13_index]]) is False, "G13C08 must be outside geographic mask")
    require(np.array_equal(final_eligible, geographic_mask[storage_row, storage_col]), "threshold final eligibility does not match geographic mask")
    require(int(np.asarray(thresholds["eligible_target_mask"]).sum()) == 157, "eligible_target_mask count mismatch")

    label_dates: list[str] = []
    split_values: list[str] = []
    for name, start, end, expected_days in PARTITIONS:
        values = date_range(start, end)
        require(len(values) == expected_days, f"{name} expected {expected_days} days, got {len(values)}")
        label_dates.extend(values)
        split_values.extend([name] * len(values))
    purge = purge_dates()
    require(len(label_dates) == 10114, f"expected 10114 label dates, got {len(label_dates)}")
    require(len(set(label_dates)) == 10114, "duplicate label dates")
    require(label_dates == sorted(label_dates), "label dates are not chronological")
    require(not (set(label_dates) & set(purge)), "purge dates present in label dates")
    missing_dates = [value for value in label_dates if value not in set(dates.tolist())]
    require(not missing_dates, f"label dates missing from series: {missing_dates[:5]}")
    sample_dates = [(date.fromisoformat(value) - timedelta(days=1)).isoformat() for value in label_dates]
    require(all(value in set(dates.tolist()) for value in sample_dates), "sample dates missing from series")
    require(sample_dates[0] == "1998-01-07" and sample_dates[-1] == "2025-09-29", "unexpected sample date bounds")

    conflict = next((row for row in read_csv(GEO_CONFLICTS) if row.get("cell_id") == "G13C08"), None)
    require(conflict is not None, "G13C08 missing from geographic conflicts")
    require(conflict["target_index"] == "66" and conflict["storage_row"] == "13" and conflict["storage_col"] == "8", "G13C08 conflict mapping mismatch")

    return {
        "series_sha": series_sha,
        "threshold_sha": threshold_sha,
        "threshold_meta_sha": sha256_file(THRESH_META),
        "threshold_meta": threshold_meta,
        "polygon_mask": polygon_mask,
        "land_mask": land_mask,
        "geographic_mask": geographic_mask,
        "lat": lat,
        "lon": lon,
        "dates": dates,
        "precipitation": precipitation,
        "precipitation_count": precipitation_count,
        "inventory": inventory,
        "target_index": target_index,
        "storage_row": storage_row,
        "storage_col": storage_col,
        "dap4_lat_index": dap4_lat_index,
        "dap4_lon_index": dap4_lon_index,
        "latitude": latitude,
        "longitude": longitude,
        "target_cell_ids": target_cell_ids,
        "cell_ids": cell_ids,
        "q95_all": q95_all,
        "final_eligible": final_eligible,
        "g13_index": g13_index,
        "label_dates": label_dates,
        "sample_dates": sample_dates,
        "split_values": split_values,
        "purge": purge,
        "conflict": conflict,
    }


def main() -> int:
    destinations = [
        LABELS_NPZ,
        LABELS_META,
        LABELS_BY_CELL,
        LABELS_BY_SPLIT,
        TEMPORAL_AUDIT,
        TEMPORAL_AUDIT_SUMMARY,
        CELL_MAP,
        EXCLUDED_CELLS,
        INPUT_HASHES,
    ]
    existing = [path for path in destinations if path.exists()]
    if existing:
        for path in existing:
            print(f"STOP: destination exists: {path}")
        return 2

    try:
        context = preflight()
    except PreflightError as error:
        fail_report(error)
        return 2

    if BLOCKED_REPORT.exists():
        BLOCKED_REPORT.unlink()
    REPORTS.mkdir(parents=True, exist_ok=True)
    SCRIPTS.mkdir(parents=True, exist_ok=True)
    TESTS.mkdir(parents=True, exist_ok=True)

    try:
        series = np.load(SERIES, allow_pickle=False)
        dates = context["dates"]
        precipitation = context["precipitation"]
        precipitation_count = context["precipitation_count"]
        target_index = context["target_index"]
        storage_row = context["storage_row"]
        storage_col = context["storage_col"]
        dap4_lat_index = context["dap4_lat_index"]
        dap4_lon_index = context["dap4_lon_index"]
        latitude = context["latitude"]
        longitude = context["longitude"]
        target_cell_ids = context["target_cell_ids"]
        cell_ids = context["cell_ids"]
        q95_all = context["q95_all"]
        eligible_mask = context["final_eligible"].astype(bool)
        g13_index = int(context["g13_index"])
        label_dates = np.array(context["label_dates"], dtype="<U10")
        sample_dates = np.array(context["sample_dates"], dtype="<U10")
        split = np.array(context["split_values"], dtype="<U10")
        threshold_sha = context["threshold_sha"]
        threshold_meta = context["threshold_meta"]
        purge = context["purge"]
        conflict = context["conflict"]

        date_index = {value: index for index, value in enumerate(dates.tolist())}
        selected = np.array([date_index[value] for value in label_dates.tolist()], dtype=np.int64)
        precip_labels = precipitation[selected][:, storage_row, storage_col].astype(np.float64)
        count_labels = precipitation_count[selected][:, storage_row, storage_col]
        valid_observations = (
            np.isfinite(precip_labels)
            & (precip_labels != float(FILL_VALUE))
            & (precip_labels >= 0.0)
            & (count_labels > 0)
        )
        eligible_indices = np.where(eligible_mask)[0]
        label_observation_valid = valid_observations & eligible_mask[None, :]
        labels = np.full((len(label_dates), 158), -1, dtype=np.int8)
        for cell_index in eligible_indices:
            cell_valid = label_observation_valid[:, cell_index]
            labels[cell_valid, cell_index] = (
                precip_labels[cell_valid, cell_index] > q95_all[cell_index]
            ).astype(np.int8)

        require(bool(np.all(np.isin(labels, [-1, 0, 1]))), "labels contain values outside -1,0,1")
        require(bool(np.all(labels[~label_observation_valid] == -1)), "invalid observations received labels 0/1")
        require(bool(np.all(labels[:, g13_index] == -1)), "G13C08 does not have all -1 labels")
        require(bool(np.all(labels[:, eligible_indices] != -1)), "eligible cells contain -1 labels despite fully valid observations")
        positive_positions = labels == 1
        require(bool(np.all(precip_labels[positive_positions] > np.broadcast_to(q95_all[None, :], labels.shape)[positive_positions])), "positive label does not exceed q95")
        negative_mask = labels == 0
        require(bool(np.all(precip_labels[negative_mask] <= np.broadcast_to(q95_all[None, :], labels.shape)[negative_mask])), "negative label exceeds q95")

        np.savez_compressed(
            LABELS_NPZ,
            labels=labels,
            label_dates=label_dates,
            sample_dates=sample_dates,
            split=split,
            target_cell_ids=target_cell_ids,
            cell_ids=cell_ids,
            target_indices=target_index,
            eligible_mask=eligible_mask,
            label_observation_valid=label_observation_valid,
            q95_all=q95_all,
            threshold_source_hash=np.array(threshold_sha),
            storage_row=storage_row,
            storage_col=storage_col,
            dap4_lat_index=dap4_lat_index,
            dap4_lon_index=dap4_lon_index,
            latitude=latitude,
            longitude=longitude,
            label_rule=np.array("precipitation(label_date, cell) > q95_all(cell)"),
            strict_comparison=np.array(">"),
            product=np.array(threshold_meta.get("product", "GPM IMERG Final Precipitation L3 1 day 0.1 degree x 0.1 degree V07B")),
        )

        split_masks = {name: split == name for name, _start, _end, _days in PARTITIONS}
        split_rows = []
        for name, start, end, expected_days in PARTITIONS:
            mask = split_masks[name]
            labels_split = labels[mask][:, eligible_indices]
            valid_count = int((labels_split != -1).sum())
            positive = int((labels_split == 1).sum())
            negative = int((labels_split == 0).sum())
            invalid = int(labels_split.size - valid_count)
            positives_per_cell = (labels_split == 1).sum(axis=0)
            sample_values = sample_dates[mask]
            split_rows.append(
                {
                    "split": name,
                    "label_start": start.isoformat(),
                    "label_end": end.isoformat(),
                    "sample_start": sample_values[0],
                    "sample_end": sample_values[-1],
                    "expected_days": expected_days,
                    "n_dates": int(mask.sum()),
                    "n_eligible_cells": int(len(eligible_indices)),
                    "total_eligible_cell_dates": int(labels_split.size),
                    "valid_observations": valid_count,
                    "positive_labels": positive,
                    "negative_labels": negative,
                    "invalid_observations": invalid,
                    "positive_prevalence": fmt_g(positive / valid_count if valid_count else float("nan")),
                    "negative_prevalence": fmt_g(negative / valid_count if valid_count else float("nan")),
                    "min_positives_per_cell": int(positives_per_cell.min()),
                    "median_positives_per_cell": fmt_g(float(np.median(positives_per_cell))),
                    "max_positives_per_cell": int(positives_per_cell.max()),
                }
            )
        write_csv(
            LABELS_BY_SPLIT,
            [
                "split",
                "label_start",
                "label_end",
                "sample_start",
                "sample_end",
                "expected_days",
                "n_dates",
                "n_eligible_cells",
                "total_eligible_cell_dates",
                "valid_observations",
                "positive_labels",
                "negative_labels",
                "invalid_observations",
                "positive_prevalence",
                "negative_prevalence",
                "min_positives_per_cell",
                "median_positives_per_cell",
                "max_positives_per_cell",
            ],
            split_rows,
        )

        by_cell_rows = []
        for cell_index in eligible_indices:
            row = {
                "target_index": int(target_index[cell_index]),
                "target_cell_id": str(target_cell_ids[cell_index]),
                "cell_id": str(cell_ids[cell_index]),
                "storage_row": int(storage_row[cell_index]),
                "storage_col": int(storage_col[cell_index]),
                "latitude": fmt(latitude[cell_index]),
                "longitude": fmt(longitude[cell_index]),
                "q95_all": fmt(q95_all[cell_index]),
            }
            for name, _start, _end, _days in PARTITIONS:
                mask = split_masks[name]
                values = labels[mask, cell_index]
                valid_count = int((values != -1).sum())
                positive = int((values == 1).sum())
                negative = int((values == 0).sum())
                row[f"{name}_valid"] = valid_count
                row[f"{name}_positive"] = positive
                row[f"{name}_negative"] = negative
                row[f"{name}_positive_prevalence"] = fmt_g(positive / valid_count if valid_count else float("nan"))
            by_cell_rows.append(row)
        write_csv(
            LABELS_BY_CELL,
            [
                "target_index",
                "target_cell_id",
                "cell_id",
                "storage_row",
                "storage_col",
                "latitude",
                "longitude",
                "q95_all",
                "train_valid",
                "train_positive",
                "train_negative",
                "train_positive_prevalence",
                "validation_valid",
                "validation_positive",
                "validation_negative",
                "validation_positive_prevalence",
                "test_valid",
                "test_positive",
                "test_negative",
                "test_positive_prevalence",
            ],
            by_cell_rows,
        )

        purge_set = set(purge)
        audit_rows = []
        for name, start, end, expected_days in PARTITIONS:
            mask = split_masks[name]
            values = label_dates[mask].tolist()
            samples = sample_dates[mask].tolist()
            value_dates = [date.fromisoformat(value) for value in values]
            continuous = all((value_dates[index + 1] - value_dates[index]).days == 1 for index in range(len(value_dates) - 1))
            other_dates = set(label_dates[~mask].tolist())
            overlaps_other = bool(set(values) & other_dates)
            sample_offset_ok = all(
                (date.fromisoformat(label_value) - date.fromisoformat(sample_value)).days == 1
                for label_value, sample_value in zip(values, samples)
            )
            audit_rows.append(
                {
                    "split": name,
                    "label_start": values[0],
                    "label_end": values[-1],
                    "sample_start": samples[0],
                    "sample_end": samples[-1],
                    "expected_days": expected_days,
                    "actual_rows": len(values),
                    "unique_rows": len(set(values)),
                    "continuous_calendar": continuous,
                    "purge_dates_present": len(set(values) & purge_set),
                    "sample_date_offset_ok": sample_offset_ok,
                    "overlaps_other_partitions": overlaps_other,
                    "chronological": values == sorted(values),
                }
            )
        write_csv(
            TEMPORAL_AUDIT,
            [
                "split",
                "label_start",
                "label_end",
                "sample_start",
                "sample_end",
                "expected_days",
                "actual_rows",
                "unique_rows",
                "continuous_calendar",
                "purge_dates_present",
                "sample_date_offset_ok",
                "overlaps_other_partitions",
                "chronological",
            ],
            audit_rows,
        )
        write_json(
            TEMPORAL_AUDIT_SUMMARY,
            {
                "total_label_rows": len(label_dates),
                "unique_label_dates": len(set(label_dates.tolist())),
                "chronological": label_dates.tolist() == sorted(label_dates.tolist()),
                "purge_dates_present": sorted(set(label_dates.tolist()) & purge_set),
                "sample_date_offset_ok": all(
                    (date.fromisoformat(label_value) - date.fromisoformat(sample_value)).days == 1
                    for label_value, sample_value in zip(label_dates.tolist(), sample_dates.tolist())
                ),
                "partition_overlap_count": sum(
                    1
                    for left_index in range(len(PARTITIONS))
                    for right_index in range(left_index + 1, len(PARTITIONS))
                    if set(label_dates[split_masks[PARTITIONS[left_index][0]]].tolist())
                    & set(label_dates[split_masks[PARTITIONS[right_index][0]]].tolist())
                ),
                "partitions": audit_rows,
            },
        )

        cell_map_rows = []
        for index in range(158):
            cell_map_rows.append(
                {
                    "target_index": int(target_index[index]),
                    "target_cell_id": str(target_cell_ids[index]),
                    "cell_id": str(cell_ids[index]),
                    "storage_row": int(storage_row[index]),
                    "storage_col": int(storage_col[index]),
                    "latitude": fmt(latitude[index]),
                    "longitude": fmt(longitude[index]),
                    "polygon_target": bool(context["polygon_mask"][storage_row[index], storage_col[index]]),
                    "geographic_eligible": bool(context["geographic_mask"][storage_row[index], storage_col[index]]),
                    "final_eligible": bool(eligible_mask[index]),
                    "exclusion_reason": "" if bool(eligible_mask[index]) else "not_in_geographic_target_mask",
                }
            )
        write_csv(
            CELL_MAP,
            [
                "target_index",
                "target_cell_id",
                "cell_id",
                "storage_row",
                "storage_col",
                "latitude",
                "longitude",
                "polygon_target",
                "geographic_eligible",
                "final_eligible",
                "exclusion_reason",
            ],
            cell_map_rows,
        )
        write_csv(
            EXCLUDED_CELLS,
            [
                "target_index",
                "target_cell_id",
                "cell_id",
                "storage_row",
                "storage_col",
                "latitude",
                "longitude",
                "eligible_mask",
                "labels_all",
                "exclusion_reason",
            ],
            [
                {
                    "target_index": int(target_index[g13_index]),
                    "target_cell_id": str(target_cell_ids[g13_index]),
                    "cell_id": str(cell_ids[g13_index]),
                    "storage_row": int(storage_row[g13_index]),
                    "storage_col": int(storage_col[g13_index]),
                    "latitude": fmt(latitude[g13_index]),
                    "longitude": fmt(longitude[g13_index]),
                    "eligible_mask": False,
                    "labels_all": "-1",
                    "exclusion_reason": "not_in_geographic_target_mask",
                }
            ],
        )

        input_paths = [
            ("series", SERIES),
            ("series_checksum", SERIES_SHA),
            ("series_metadata", SERIES_META),
            ("threshold_npz", THRESH_NPZ),
            ("threshold_metadata", THRESH_META),
            ("threshold_checksum", THRESH_SHA),
            ("target_mask", TARGET_MASK),
            ("target_inventory", TARGET_INV),
            ("target_metadata", TARGET_META),
            ("land_mask", LAND_MASK),
            ("geographic_target_mask", GEO_MASK),
            ("land_inventory", LAND_INV),
            ("geographic_conflicts", GEO_CONFLICTS),
            ("geographic_checksums", GEO_CHECKSUMS),
            ("geographic_metadata", GEO_META),
            ("task_10a_checksums", TASK10A_CHECKSUMS),
        ]
        input_rows = []
        for role, path in input_paths:
            input_rows.append({"role": role, "path": rel(path), "sha256": sha256_file(path), "bytes": path.stat().st_size})
        write_csv(INPUT_HASHES, ["role", "path", "sha256", "bytes"], input_rows)

        eligible_labels = labels[:, eligible_indices]
        valid_total = int((eligible_labels != -1).sum())
        positive_total = int((eligible_labels == 1).sum())
        negative_total = int((eligible_labels == 0).sum())
        invalid_total = int(eligible_labels.size - valid_total)
        positives_by_cell = (eligible_labels == 1).sum(axis=0)
        metadata = {
            "task": "10B",
            "status": "PASS",
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "product": {
                "name": "GPM IMERG Final Precipitation L3 1 day 0.1 degree x 0.1 degree",
                "short_name": "GPM_3IMERGDF",
                "version": "V07B",
                "doi": "10.5067/GPM/IMERGDF/DAY/07",
                "precipitation_units": "mm/day",
            },
            "label_definition": "1 if precipitation(label_date, cell) > q95_all(cell); 0 if valid and <= q95_all(cell); -1 if invalid, purged/excluded, or cell not eligible",
            "comparison": "strict greater-than (>)",
            "strict_comparison": True,
            "threshold_source": {
                "path": rel(THRESH_NPZ),
                "sha256": threshold_sha,
                "metadata_path": rel(THRESH_META),
                "metadata_sha256": context["threshold_meta_sha"],
                "training_label_dates": threshold_meta["training_label_dates"],
                "quantile_method": threshold_meta["quantile_method"],
                "recalculated": False,
            },
            "partitions": {
                "train": {"label_start": "1998-01-08", "label_end": "2017-12-31", "days": 7298, "sample_start": "1998-01-07", "sample_end": "2017-12-30"},
                "validation": {"label_start": "2018-01-08", "label_end": "2021-12-31", "days": 1454, "sample_start": "2018-01-07", "sample_end": "2021-12-30"},
                "test": {"label_start": "2022-01-08", "label_end": "2025-09-30", "days": 1362, "sample_start": "2022-01-07", "sample_end": "2025-09-29"},
            },
            "purge_dates": purge,
            "purge_days": len(purge),
            "total_label_dates": int(len(label_dates)),
            "cell_id_convention": {
                "target_cell_ids": "original target_cell_inventory.csv cell_id, e.g. T13C08",
                "cell_ids": "geographic grid ID derived from storage_row/storage_col, e.g. G13C08; same column order",
                "target_indices": "original inventory target_index 1..158",
            },
            "counts": {
                "original_cells": 158,
                "eligible_cells": int(eligible_mask.sum()),
                "excluded_cells": int((~eligible_mask).sum()),
                "total_eligible_cell_dates": int(eligible_labels.size),
                "valid_observations": valid_total,
                "positive_labels": positive_total,
                "negative_labels": negative_total,
                "invalid_observations": invalid_total,
                "positive_prevalence": float(positive_total / valid_total) if valid_total else None,
                "positive_prevalence_denominator": "valid observations only; labels -1 excluded",
                "min_positives_per_cell": int(positives_by_cell.min()),
                "median_positives_per_cell": float(np.median(positives_by_cell)),
                "max_positives_per_cell": int(positives_by_cell.max()),
            },
            "split_counts": {
                row["split"]: {
                    "dates": row["n_dates"],
                    "valid_observations": row["valid_observations"],
                    "positive_labels": row["positive_labels"],
                    "negative_labels": row["negative_labels"],
                    "invalid_observations": row["invalid_observations"],
                    "positive_prevalence": float(row["positive_prevalence"]),
                }
                for row in split_rows
            },
            "excluded_cell": {
                "target_index": int(target_index[g13_index]),
                "target_cell_id": str(target_cell_ids[g13_index]),
                "cell_id": str(cell_ids[g13_index]),
                "storage_row": int(storage_row[g13_index]),
                "storage_col": int(storage_col[g13_index]),
                "latitude": float(latitude[g13_index]),
                "longitude": float(longitude[g13_index]),
                "eligible_mask": False,
                "labels": "-1 on every label date",
                "reason": "not_in_geographic_target_mask",
                "conflict_record": conflict,
            },
            "validity_criterion": "isfinite(precipitation) AND precipitation != -9999.9 AND precipitation >= 0 AND precipitation_cnt > 0",
            "count_semantics": "precipitation_cnt is a retrieval-coverage indicator, not an accuracy measure; approved rule is count > 0",
            "dimensions": {
                "labels": [int(labels.shape[0]), int(labels.shape[1])],
                "label_dates": [int(label_dates.shape[0])],
                "sample_dates": [int(sample_dates.shape[0])],
                "split": [int(split.shape[0])],
                "target_cell_ids": [int(target_cell_ids.shape[0])],
                "eligible_mask": [int(eligible_mask.shape[0])],
                "label_observation_valid": [int(label_observation_valid.shape[0]), int(label_observation_valid.shape[1])],
                "q95_all": [int(q95_all.shape[0])],
            },
            "data_types": {
                "labels": str(labels.dtype),
                "label_dates": str(label_dates.dtype),
                "sample_dates": str(sample_dates.dtype),
                "split": str(split.dtype),
                "target_cell_ids": str(target_cell_ids.dtype),
                "cell_ids": str(cell_ids.dtype),
                "target_indices": str(target_index.dtype),
                "eligible_mask": str(eligible_mask.dtype),
                "label_observation_valid": str(label_observation_valid.dtype),
                "q95_all": str(q95_all.dtype),
                "threshold_source_hash": "str",
            },
            "hashes": {
                "labels_npz": sha256_file(LABELS_NPZ),
                "labels_by_cell_csv": sha256_file(LABELS_BY_CELL),
                "labels_by_split_csv": sha256_file(LABELS_BY_SPLIT),
                "temporal_audit_csv": sha256_file(TEMPORAL_AUDIT),
                "temporal_audit_summary_json": sha256_file(TEMPORAL_AUDIT_SUMMARY),
                "cell_id_map_csv": sha256_file(CELL_MAP),
                "excluded_cells_csv": sha256_file(EXCLUDED_CELLS),
                "input_hashes_csv": sha256_file(INPUT_HASHES),
            },
            "software": {"python": "3.11", "numpy": np.__version__},
            "warnings": [
                "Labels use only validity of the label-date observation; seven-day input-window validity belongs to a later dataset-building task.",
                "G13C08 remains in the 158-column matrix with labels -1 and eligible_mask False; it is excluded from all eligible-cell statistics.",
                "All 1,587,898 eligible cell-dates have valid label observations in this historical series; invalid_observations is zero.",
                "Purge dates are excluded from the label matrix; sample_date is label_date - 1, so the first validation/test sample_date falls inside the nominal purge range by design, while no label date does.",
                "Thresholds were loaded frozen from Task 10A and were not recalculated.",
                "precipitation_cnt documents retrieval coverage, not accuracy; the approved criterion is count > 0.",
            ],
        }
        write_json(LABELS_META, metadata)

        print("Task 10B labels generated")
        print(f"Rows x columns: {labels.shape[0]} x {labels.shape[1]}")
        print(f"Eligible cells: {int(eligible_mask.sum())}; excluded: {int((~eligible_mask).sum())}")
        print(f"Valid observations: {valid_total}; positive: {positive_total}; negative: {negative_total}; invalid: {invalid_total}")
        print(f"Positive prevalence: {positive_total / valid_total:.12f}")
        print(f"Labels NPZ SHA-256: {metadata['hashes']['labels_npz']}")
        return 0
    except PreflightError as error:
        fail_report(error)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
