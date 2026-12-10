from __future__ import annotations

import csv
import hashlib
import json
import math
import os
from collections import Counter
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import netCDF4
import numpy as np

from src.lib.settings import (
    ACQUISITION_DIR,
    COORDINATES_PATH,
    DATA_ROOT,
    INTERIM_DIR,
    MANIFEST_PATH,
    REPO_ROOT,
    REPORT_ROOT,
)

ROOT = REPO_ROOT
ACQ = ACQUISITION_DIR
ORIG_NPZ = INTERIM_DIR / "imerg_v07_manabi"
AUDIT = DATA_ROOT / "task_08b1_audit"
MANIFEST = MANIFEST_PATH
CHECKSUMS = ACQ / "checksums.sha256"
T08B_REPORT = REPORT_ROOT / "task_08b_historical_acquisition.md"
T08B_SIDECAR = REPORT_ROOT / "task_08b_historical_acquisition.sha256"
REF_COORDS = COORDINATES_PATH
YEARS = list(range(1998, 2026))
FILL = np.float32(-9999.9)
SENTINEL = FILL


def utcnow() -> str:
    return datetime.now(timezone.utc).isoformat()


def rel(path: Path) -> str:
    return path.relative_to(ROOT).as_posix()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def year_dates(year: int) -> list[str]:
    start = date(year, 1, 1)
    end = date(year, 12, 31) if year < 2025 else date(2025, 9, 30)
    out = []
    d = start
    while d <= end:
        out.append(d.isoformat())
        d += timedelta(days=1)
    return out


def orientation(values: np.ndarray) -> str:
    diffs = np.diff(values)
    if np.all(diffs > 0):
        return "ascending"
    if np.all(diffs < 0):
        return "descending"
    return "mixed"


def median_from_hist(hist: dict[int, int]) -> float | None:
    total = sum(hist.values())
    if total == 0:
        return None
    target = (total - 1) // 2
    seen = 0
    for value in sorted(hist):
        seen += hist[value]
        if seen > target:
            return float(value)
    return None


def main() -> int:
    if AUDIT.exists():
        raise RuntimeError(f"Audit output already exists: {AUDIT}")
    AUDIT.mkdir(parents=True)

    checksum_lines = [line for line in CHECKSUMS.read_text(encoding="utf-8").splitlines() if line.strip()]
    checksum_map = {}
    checksum_bad = []
    checksum_entries = []
    for line in checksum_lines:
        expected, relp = line.split("  ", 1)
        path = ROOT / relp
        if not path.exists():
            checksum_bad.append({"path": relp, "problem": "missing"})
            checksum_entries.append({"path": relp, "expected": expected, "actual": None, "ok": False})
            continue
        actual = sha256_file(path)
        ok = actual == expected
        checksum_map[relp] = expected
        checksum_entries.append({"path": relp, "expected": expected, "actual": actual, "ok": ok})
        if not ok:
            checksum_bad.append({"path": relp, "problem": "hash_mismatch", "expected": expected, "actual": actual})

    extra_hashes = {
        rel(MANIFEST): sha256_file(MANIFEST),
        rel(CHECKSUMS): sha256_file(CHECKSUMS),
        rel(T08B_REPORT): sha256_file(T08B_REPORT),
        rel(T08B_SIDECAR): sha256_file(T08B_SIDECAR),
        rel(REF_COORDS): sha256_file(REF_COORDS),
    }
    sidecar_line = T08B_SIDECAR.read_text(encoding="utf-8").strip()
    sidecar_hash, sidecar_relp = sidecar_line.split("  ", 1)
    sidecar_ok = sidecar_relp == rel(T08B_REPORT) and sidecar_hash == extra_hashes[rel(T08B_REPORT)]

    with open(MANIFEST, "r", encoding="utf-8", newline="") as f:
        manifest_rows = list(csv.DictReader(f))
    manifest_by_date = {row["date"]: row for row in manifest_rows}
    if len(manifest_rows) != 10135:
        raise RuntimeError(f"Manifest rows {len(manifest_rows)} != 10135")

    ref = np.load(REF_COORDS, allow_pickle=False)
    ref_lat = np.asarray(ref["lat"], dtype=np.float64)
    ref_lon = np.asarray(ref["lon"], dtype=np.float64)
    ref_time = np.asarray(ref["time"], dtype=np.float64)

    orig_npz = sorted(ORIG_NPZ.glob("*.npz"))
    expected_npz = [ORIG_NPZ / f"{year}.npz" for year in YEARS]
    npz_inventory_ok = orig_npz == expected_npz
    if not npz_inventory_ok:
        raise RuntimeError("Unexpected original NPZ inventory")

    original_npz_hashes = {rel(p): sha256_file(p) for p in orig_npz}
    for relp, digest in original_npz_hashes.items():
        if checksum_map.get(relp) != digest:
            checksum_bad.append({"path": relp, "problem": "npz_hash_not_in_checksums", "expected": checksum_map.get(relp), "actual": digest})

    global_count_hist: Counter[int] = Counter()
    global_sum = 0.0
    global_sumsq = 0.0
    global_count = 0
    global_min = None
    global_max = None
    global_zero = 0
    global_negative = 0
    global_sentinel = 0
    global_nan = 0
    global_inf = 0
    global_missing = 0
    global_original_masked = 0
    global_original_sentinel = 0
    global_original_nan = 0
    global_original_inf = 0
    global_original_negative = 0
    global_original_count_masked = 0
    all_valid_values = []
    cell_missing = np.zeros((29, 21), dtype=np.int64)
    per_year = {}
    examples = []
    direct_dates = 0
    coord_dates_checked = 0
    data_dates_checked = 0
    data_mismatch_dates = []
    count_mismatch_dates = []
    coord_mismatch_dates = []
    alt_match_dates = []
    state_issues = []
    states_checked = 0
    state_model_ok = 0

    for year in YEARS:
        npz_path = ORIG_NPZ / f"{year}.npz"
        with np.load(npz_path, allow_pickle=False) as z:
            keys = set(z.files)
            precipitation = np.asarray(z["precipitation"])
            precipitation_cnt = np.asarray(z["precipitation_cnt"])
            dates = np.asarray(z["dates"]).astype(str)
            lat = np.asarray(z["lat"], dtype=np.float64)
            lon = np.asarray(z["lon"], dtype=np.float64)

        expected_dates = year_dates(year)
        shape_ok = precipitation.shape == (len(expected_dates), 29, 21) and precipitation_cnt.shape == (len(expected_dates), 29, 21)
        dtype_ok = precipitation.dtype == np.dtype("float32") and precipitation_cnt.dtype == np.dtype("int8")
        dates_ok = list(dates) == expected_dates
        lat_matches_original = np.array_equal(lat, ref_lat)
        lat_matches_reversed = np.array_equal(lat, ref_lat[::-1])
        lon_matches_original = np.array_equal(lon, ref_lon)
        lat_order = orientation(lat)
        lon_order = orientation(lon)
        lat_max_diff = float(np.max(np.abs(lat - ref_lat)))
        lon_max_diff = float(np.max(np.abs(lon - ref_lon)))

        p_flat = precipitation.reshape(-1)
        sentinel_mask = p_flat == SENTINEL
        nan_mask = np.isnan(p_flat)
        inf_mask = np.isinf(p_flat)
        missing_mask = sentinel_mask | nan_mask | inf_mask
        valid_mask = ~missing_mask
        valid_values = p_flat[valid_mask]
        all_valid_values.append(valid_values.copy())

        year_missing = int(missing_mask.sum())
        year_sentinel = int(sentinel_mask.sum())
        year_nan = int(nan_mask.sum())
        year_inf = int(inf_mask.sum())
        year_valid = int(valid_mask.sum())
        year_negative = int(np.count_nonzero(valid_values < 0))
        year_zero_count = int(np.count_nonzero(valid_values == 0))
        year_min = float(valid_values.min()) if valid_values.size else None
        year_max = float(valid_values.max()) if valid_values.size else None
        year_sum = float(valid_values.astype(np.float64).sum()) if valid_values.size else 0.0
        year_sumsq = float(np.square(valid_values.astype(np.float64)).sum()) if valid_values.size else 0.0
        year_median = float(np.median(valid_values)) if valid_values.size else None

        counts = precipitation_cnt.astype(np.int64)
        count_values, count_freqs = np.unique(counts, return_counts=True)
        year_count_hist = {int(v): int(f) for v, f in zip(count_values, count_freqs)}
        for value, freq in year_count_hist.items():
            global_count_hist[value] += freq
        year_count_total = int(counts.size)
        year_count_sum = int(counts.sum(dtype=np.int64))
        year_count_sumsq = int(np.square(counts).sum(dtype=np.int64))
        year_count_zero = int(year_count_hist.get(0, 0))
        year_count_non48 = int(year_count_total - year_count_hist.get(48, 0))
        year_count_out = int(sum(f for v, f in year_count_hist.items() if v < 0 or v > 48))
        year_count_min = int(counts.min())
        year_count_max = int(counts.max())
        year_count_median = median_from_hist(year_count_hist)

        missing_by_date = missing_mask.reshape(precipitation.shape)
        cell_missing += missing_by_date.sum(axis=0)

        global_sum += year_sum
        global_sumsq += year_sumsq
        global_count += year_valid
        global_selected_min = year_min
        global_selected_max = year_max
        if global_selected_min is not None:
            global_min = global_selected_min if global_min is None else min(global_min, global_selected_min)
        if global_selected_max is not None:
            global_max = global_selected_max if global_max is None else max(global_max, global_selected_max)
        global_zero += year_zero_count
        global_negative += year_negative
        global_sentinel += year_sentinel
        global_nan += year_nan
        global_inf += year_inf
        global_missing += year_missing

        per_year[year] = {
            "days": len(dates),
            "expected_days": len(expected_dates),
            "shape": list(precipitation.shape),
            "dtype_precipitation": str(precipitation.dtype),
            "dtype_count": str(precipitation_cnt.dtype),
            "keys": sorted(keys),
            "shape_ok": bool(shape_ok),
            "dtype_ok": bool(dtype_ok),
            "dates_ok": bool(dates_ok),
            "date_start": str(dates[0]),
            "date_end": str(dates[-1]),
            "lat_order": lat_order,
            "lon_order": lon_order,
            "lat_matches_original": bool(lat_matches_original),
            "lat_matches_reversed": bool(lat_matches_reversed),
            "lon_matches_original": bool(lon_matches_original),
            "lat_max_abs_diff": lat_max_diff,
            "lon_max_abs_diff": lon_max_diff,
            "valid_cells": year_valid,
            "missing_cells": year_missing,
            "sentinel_cells": year_sentinel,
            "nan_cells": year_nan,
            "inf_cells": year_inf,
            "negative_valid_cells": year_negative,
            "zero_precipitation_cells": year_zero_count,
            "precipitation_min": year_min,
            "precipitation_max": year_max,
            "precipitation_mean": (year_sum / year_valid) if year_valid else None,
            "precipitation_median": year_median,
            "precipitation_sum": year_sum,
            "count_min": year_count_min,
            "count_max": year_count_max,
            "count_mean": (year_count_sum / year_count_total) if year_count_total else None,
            "count_median": year_count_median,
            "count_zero_cells": year_count_zero,
            "count_non48_cells": year_count_non48,
            "count_out_of_range_cells": year_count_out,
            "count_histogram": {str(k): v for k, v in sorted(year_count_hist.items())},
            "npz_sha256": original_npz_hashes[rel(npz_path)],
            "npz_bytes": npz_path.stat().st_size,
        }
        print(f"year {year}: days={len(dates)} valid={year_valid} missing={year_missing} lat={lat_order} lon={lon_order}")

        example_dates = {expected_dates[0], expected_dates[-1]}
        if dates.size > 1:
            example_dates.add(expected_dates[len(expected_dates) // 2])

        for i, ds in enumerate(dates):
            direct_dates += 1
            coord_path = ACQ / "coordinates" / f"{ds}.dap.nc4"
            data_path = ACQ / "responses" / f"{ds}.dap.nc4"
            state_path = ACQ / "state" / f"{ds}.json"
            if not coord_path.exists() or not data_path.exists() or not state_path.exists():
                data_mismatch_dates.append({"date": ds, "problem": "missing local artifact"})
                continue

            with netCDF4.Dataset(coord_path) as cds:
                c_lat = np.asarray(cds.variables["lat"][:], dtype=np.float64)
                c_lon = np.asarray(cds.variables["lon"][:], dtype=np.float64)
            coord_dates_checked += 1
            coord_ok = np.array_equal(c_lat, ref_lat) and np.array_equal(c_lon, ref_lon)
            if not coord_ok:
                coord_mismatch_dates.append(
                    {
                        "date": ds,
                        "lat_equal": bool(np.array_equal(c_lat, ref_lat)),
                        "lon_equal": bool(np.array_equal(c_lon, ref_lon)),
                        "lat_max_abs_diff": float(np.max(np.abs(c_lat - ref_lat))),
                        "lon_max_abs_diff": float(np.max(np.abs(c_lon - ref_lon))),
                    }
                )

            with netCDF4.Dataset(data_path) as dds:
                pv = dds.variables["precipitation"]
                cv = dds.variables["precipitation_cnt"]
                p_raw = pv[:]
                c_raw = cv[:]
                fill = np.float32(getattr(pv, "_FillValue", FILL))
                p_masked = int(np.ma.getmaskarray(p_raw).sum())
                c_masked = int(np.ma.getmaskarray(c_raw).sum())
                p_filled = np.ma.filled(p_raw, fill)
                c_data = np.ma.getdata(c_raw)
                orig_matrix = p_filled[0].T[::-1, :]
                alt_matrix = p_filled[0].T
                count_matrix = c_data[0].T[::-1, :]

            data_dates_checked += 1
            p_npz = precipitation[i]
            c_npz = precipitation_cnt[i]
            precip_ok = np.array_equal(p_npz, orig_matrix)
            count_ok = np.array_equal(c_npz, count_matrix)
            alt_ok = np.array_equal(p_npz, alt_matrix)
            if not precip_ok:
                data_mismatch_dates.append({"date": ds, "problem": "precipitation_mismatch", "mismatch_cells": int(np.count_nonzero(p_npz != orig_matrix))})
            if not count_ok:
                count_mismatch_dates.append({"date": ds, "problem": "count_mismatch", "mismatch_cells": int(np.count_nonzero(c_npz != count_matrix))})
            if alt_ok and not precip_ok:
                alt_match_dates.append(ds)

            orig_sentinel = int(np.count_nonzero(p_filled == fill))
            orig_masked_here = p_masked
            orig_nan = int(np.count_nonzero(np.isnan(p_filled)))
            orig_inf = int(np.count_nonzero(np.isinf(p_filled)))
            orig_missing_mask = (p_filled == fill) | np.isnan(p_filled) | np.isinf(p_filled)
            orig_valid = p_filled[~orig_missing_mask]
            orig_negative = int(np.count_nonzero(orig_valid < 0))
            global_original_masked += orig_masked_here
            global_original_sentinel += orig_sentinel
            global_original_nan += orig_nan
            global_original_inf += orig_inf
            global_original_negative += orig_negative
            global_original_count_masked += c_masked

            with open(state_path, "r", encoding="utf-8") as f:
                st = json.load(f)
            states_checked += 1
            checks = st.get("validation", {}).get("checks", {})
            stats = st.get("validation", {}).get("stats", {})
            row = manifest_by_date.get(ds)
            issues = []
            if st.get("status") != "validated":
                issues.append("state_status")
            if not checks.get("all_required", False):
                issues.append("state_checks")
            if row is None:
                issues.append("manifest_missing")
            else:
                if st.get("granule_id") != row.get("granule_id"):
                    issues.append("granule_id")
                if st.get("granule_ur") != row.get("granule_ur"):
                    issues.append("granule_ur")
            if st.get("coordinate_path") != rel(coord_path):
                issues.append("coordinate_path")
            if st.get("data_path") != rel(data_path):
                issues.append("data_path")
            if st.get("coordinate_sha256") != checksum_map.get(rel(coord_path)):
                issues.append("coordinate_sha256")
            if st.get("data_sha256") != checksum_map.get(rel(data_path)):
                issues.append("data_sha256")
            if stats.get("precipitation_valid_count") != 609:
                issues.append("state_valid_count")
            if stats.get("precipitation_missing_count") != 0:
                issues.append("state_missing_count")
            if stats.get("count_mask_count") != 0:
                issues.append("state_count_mask")
            if stats.get("count_min") != 48 or stats.get("count_max") != 48:
                issues.append("state_count_range")
            if stats.get("count_histogram") != {"48": 609}:
                issues.append("state_count_histogram")
            if issues:
                state_issues.append({"date": ds, "issues": issues})
            else:
                state_model_ok += 1

            if ds in example_dates:
                examples.append(
                    {
                        "date": ds,
                        "npz_index": i,
                        "lat_row0": float(lat[0]),
                        "lat_row28": float(lat[-1]),
                        "lon_col0": float(lon[0]),
                        "lon_col20": float(lon[-1]),
                        "cells": {
                            "row0_col0": [float(lat[0]), float(lon[0]), float(p_npz[0, 0])],
                            "row0_col20": [float(lat[0]), float(lon[-1]), float(p_npz[0, -1])],
                            "row28_col0": [float(lat[-1]), float(lon[0]), float(p_npz[-1, 0])],
                            "row28_col20": [float(lat[-1]), float(lon[-1]), float(p_npz[-1, -1])],
                            "center": [float(lat[14]), float(lon[10]), float(p_npz[14, 10])],
                        },
                        "original_cells": {
                            "row0_col0": float(orig_matrix[0, 0]),
                            "row0_col20": float(orig_matrix[0, -1]),
                            "row28_col0": float(orig_matrix[-1, 0]),
                            "row28_col20": float(orig_matrix[-1, -1]),
                            "center": float(orig_matrix[14, 10]),
                        },
                        "precipitation_exact": bool(precip_ok),
                        "count_exact": bool(count_ok),
                    }
                )

    global_valid = int(global_count)
    global_mean = (global_sum / global_valid) if global_valid else None
    global_variance = max(0.0, (global_sumsq / global_valid) - (global_mean * global_mean)) if global_valid else None
    global_std = math.sqrt(global_variance) if global_variance is not None else None
    global_median = float(np.median(np.concatenate(all_valid_values))) if all_valid_values else None

    count_total = int(sum(global_count_hist.values()))
    count_sum = int(sum(v * f for v, f in global_count_hist.items()))
    count_sumsq = int(sum((v * v) * f for v, f in global_count_hist.items()))
    count_mean = (count_sum / count_total) if count_total else None
    count_variance = max(0.0, (count_sumsq / count_total) - (count_mean * count_mean)) if count_total else None
    count_std = math.sqrt(count_variance) if count_variance is not None else None
    count_median = median_from_hist(global_count_hist)
    count_zero = int(global_count_hist.get(0, 0))
    count_non48 = int(count_total - global_count_hist.get(48, 0))
    count_out = int(sum(f for v, f in global_count_hist.items() if v < 0 or v > 48))
    count_min = min(global_count_hist) if global_count_hist else None
    count_max = max(global_count_hist) if global_count_hist else None
    count_freq_0_48 = {str(v): int(global_count_hist.get(v, 0)) for v in range(49)}
    count_freq_other = {str(v): int(f) for v, f in sorted(global_count_hist.items()) if v < 0 or v > 48}

    result = {
        "generated_utc": utcnow(),
        "inventory": {
            "original_npz_files": len(orig_npz),
            "years": YEARS,
            "manifest_rows": len(manifest_rows),
            "checksum_entries": len(checksum_lines),
            "states_checked": states_checked,
            "coordinate_responses_checked": coord_dates_checked,
            "data_responses_checked": data_dates_checked,
            "task04_reference": rel(REF_COORDS),
            "task08b_checksums": rel(CHECKSUMS),
            "task08b_report": rel(T08B_REPORT),
            "task08b_sidecar": rel(T08B_SIDECAR),
        },
        "hashes": {
            "manifest": extra_hashes[rel(MANIFEST)],
            "checksums": extra_hashes[rel(CHECKSUMS)],
            "task08b_report": extra_hashes[rel(T08B_REPORT)],
            "task08b_sidecar": extra_hashes[rel(T08B_SIDECAR)],
            "task04_coordinates": extra_hashes[rel(REF_COORDS)],
            "original_npz": original_npz_hashes,
        },
        "checksum_verification": {
            "entries": len(checksum_lines),
            "matched": len(checksum_lines) - len(checksum_bad),
            "mismatches": checksum_bad,
            "sidecar_ok": bool(sidecar_ok),
            "sidecar_hash": sidecar_hash,
        },
        "reference_coordinates": {
            "lat_shape": list(ref_lat.shape),
            "lon_shape": list(ref_lon.shape),
            "time_shape": list(ref_time.shape),
            "lat_order": orientation(ref_lat),
            "lon_order": orientation(ref_lon),
            "lat_first": float(ref_lat[0]),
            "lat_last": float(ref_lat[-1]),
            "lon_first": float(ref_lon[0]),
            "lon_last": float(ref_lon[-1]),
        },
        "years": {str(year): per_year[year] for year in YEARS},
        "global": {
            "days": direct_dates,
            "valid_cells": global_valid,
            "missing_cells": int(global_missing),
            "sentinel_cells": int(global_sentinel),
            "nan_cells": int(global_nan),
            "inf_cells": int(global_inf),
            "negative_valid_cells": int(global_negative),
            "zero_precipitation_cells": int(global_zero),
            "precipitation_min": global_min,
            "precipitation_max": global_max,
            "precipitation_mean": global_mean,
            "precipitation_median": global_median,
            "precipitation_std": global_std,
            "precipitation_sum": global_sum,
            "count_total": count_total,
            "count_min": count_min,
            "count_max": count_max,
            "count_mean": count_mean,
            "count_median": count_median,
            "count_std": count_std,
            "count_zero_cells": count_zero,
            "count_non48_cells": count_non48,
            "count_out_of_range_cells": count_out,
            "count_frequency_0_48": count_freq_0_48,
            "count_frequency_other": count_freq_other,
            "original_masked_cells": int(global_original_masked),
            "original_sentinel_cells": int(global_original_sentinel),
            "original_nan_cells": int(global_original_nan),
            "original_inf_cells": int(global_original_inf),
            "original_negative_valid_cells": int(global_original_negative),
            "original_count_masked_cells": int(global_original_count_masked),
            "missing_by_cell_max": int(cell_missing.max()),
            "missing_by_cell_nonzero": int(np.count_nonzero(cell_missing)),
            "valid_fraction": (global_valid / (direct_dates * 29 * 21)) if direct_dates else None,
        },
        "date_comparisons": {
            "dates_compared_directly": direct_dates,
            "coordinate_dates_checked": coord_dates_checked,
            "data_dates_checked": data_dates_checked,
            "data_mismatch_dates": data_mismatch_dates,
            "count_mismatch_dates": count_mismatch_dates,
            "coordinate_mismatch_dates": coord_mismatch_dates,
            "dates_matching_unflipped_original": alt_match_dates,
        },
        "state_audit": {
            "checked": states_checked,
            "passed": state_model_ok,
            "issues": state_issues,
        },
        "alignment_examples": examples,
    }

    (AUDIT / "audit_results.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    (AUDIT / "alignment_examples.json").write_text(json.dumps(examples, indent=2, ensure_ascii=False), encoding="utf-8")

    with (AUDIT / "input_hashes.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["path", "sha256", "source", "verified"])
        writer.writeheader()
        for entry in checksum_entries:
            writer.writerow({"path": entry["path"], "sha256": entry["actual"] or "", "source": "task08b_checksums", "verified": entry["ok"]})
        for relp, digest in sorted(extra_hashes.items()):
            writer.writerow({"path": relp, "sha256": digest, "source": "computed", "verified": True})

    with (AUDIT / "per_year_stats.csv").open("w", encoding="utf-8", newline="") as f:
        fields = [
            "year",
            "days",
            "valid_cells",
            "missing_cells",
            "precipitation_min",
            "precipitation_max",
            "precipitation_mean",
            "precipitation_median",
            "zero_precipitation_cells",
            "count_min",
            "count_max",
            "count_mean",
            "count_median",
            "count_non48_cells",
            "count_out_of_range_cells",
            "lat_order",
            "lon_order",
            "npz_sha256",
        ]
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for year in YEARS:
            y = per_year[year]
            writer.writerow(
                {
                    "year": year,
                    "days": y["days"],
                    "valid_cells": y["valid_cells"],
                    "missing_cells": y["missing_cells"],
                    "precipitation_min": y["precipitation_min"],
                    "precipitation_max": y["precipitation_max"],
                    "precipitation_mean": y["precipitation_mean"],
                    "precipitation_median": y["precipitation_median"],
                    "zero_precipitation_cells": y["zero_precipitation_cells"],
                    "count_min": y["count_min"],
                    "count_max": y["count_max"],
                    "count_mean": y["count_mean"],
                    "count_median": y["count_median"],
                    "count_non48_cells": y["count_non48_cells"],
                    "count_out_of_range_cells": y["count_out_of_range_cells"],
                    "lat_order": y["lat_order"],
                    "lon_order": y["lon_order"],
                    "npz_sha256": y["npz_sha256"],
                }
            )

    with (AUDIT / "count_histogram.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["value", "cells"])
        for value in range(49):
            writer.writerow([value, global_count_hist.get(value, 0)])
        for value, freq in sorted(global_count_hist.items()):
            if value < 0 or value > 48:
                writer.writerow([value, freq])

    with (AUDIT / "missing_by_cell.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["storage_latitude", "longitude", "missing_cells"])
        for r in range(29):
            for c in range(21):
                writer.writerow([float(ref_lat[::-1][r]), float(ref_lon[c]), int(cell_missing[r, c])])

    print(json.dumps({
        "checksum_entries": len(checksum_lines),
        "checksum_mismatches": len(checksum_bad),
        "dates_compared": direct_dates,
        "data_mismatches": len(data_mismatch_dates),
        "count_mismatches": len(count_mismatch_dates),
        "coordinate_mismatches": len(coord_mismatch_dates),
        "alt_match_dates": len(alt_match_dates),
        "state_issues": len(state_issues),
        "global_missing": int(global_missing),
        "count_non48": count_non48,
    }, indent=2))
    return 0 if not checksum_bad and not data_mismatch_dates and not count_mismatch_dates and not coord_mismatch_dates and not state_issues else 1


if __name__ == "__main__":
    raise SystemExit(main())
