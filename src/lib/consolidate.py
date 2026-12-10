from __future__ import annotations

import calendar
import csv
import hashlib
import json
import os
from collections import Counter
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import numpy as np

from src.lib.settings import COORDINATES_PATH, DATA_ROOT, PROCESSED_DIR, REPO_ROOT

ROOT = REPO_ROOT
SRC = PROCESSED_DIR / "task_08b1_corrected"
OUT_NPZ = PROCESSED_DIR / "imerg_v07_manabi_timeseries.npz"
OUT_META = PROCESSED_DIR / "imerg_v07_manabi_timeseries_metadata.json"
OUT_SHA = PROCESSED_DIR / "imerg_v07_manabi_timeseries.sha256"
EVIDENCE = DATA_ROOT / "task_09_timeseries_consolidation"
RESULTS = EVIDENCE / "results"
REFERENCE = COORDINATES_PATH
MANIFEST = SRC / "manifest.csv"
CHECKSUMS = SRC / "checksums.sha256"
CORRECTION_SUMMARY = SRC / "correction_summary.json"

EXPECTED_YEARS = list(range(1998, 2026))
EXPECTED_DAYS = 10135
EXPECTED_CELLS = 6172215
EXPECTED_LAT_COUNT = 29
EXPECTED_LON_COUNT = 21
EXPECTED_CHECKSUMS_SHA256 = "c4f0917e15df1cd21273e80ac30254a0e955354e78d3e44a773de93a8e97e648"
EXPECTED_MANIFEST_SHA256 = "703190858252c027728b69b89a25a89da1cfc1d0739dd1099234a86096ea293f"
EXPECTED_CORRECTION_SUMMARY_SHA256 = "bd63e171081700f3bdec17ded0fc118e457b656afe4ad2ed9d57d62d247d158e"
FILL_VALUE = np.float32(-9999.9)
FILL_VALUE_TEXT = -9999.900390625

TEMP_NPZ = OUT_NPZ.with_name(OUT_NPZ.stem + ".tmp.npz")
TEMP_META = OUT_META.with_name(OUT_META.name + ".tmp")
TEMP_SHA = OUT_SHA.with_name(OUT_SHA.name + ".tmp")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def rel(path: Path) -> str:
    return path.resolve().relative_to(ROOT).as_posix()


def write_json(path: Path, obj: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(obj, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )


def write_csv(path: Path, fields: list[str], rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def parse_checksums(path: Path) -> dict[str, str]:
    result = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        digest, relpath = line.split("  ", 1)
        result[relpath] = digest
    return result


def expected_calendar() -> list[str]:
    result = []
    for year in range(1998, 2025):
        start = date(year, 1, 1)
        for offset in range(366 if calendar.isleap(year) else 365):
            result.append((start + timedelta(days=offset)).isoformat())
    start = date(2025, 1, 1)
    for offset in range(273):
        result.append((start + timedelta(days=offset)).isoformat())
    return result


def assert_no_output_conflicts() -> None:
    paths = [
        OUT_NPZ,
        OUT_META,
        OUT_SHA,
        TEMP_NPZ,
        TEMP_META,
        TEMP_SHA,
        RESULTS / "consolidation_results.json",
        RESULTS / "input_hashes.csv",
        RESULTS / "missing_by_year.csv",
        RESULTS / "missing_by_cell.csv",
        RESULTS / "spatial_samples.json",
    ]
    conflicts = [str(path) for path in paths if path.exists()]
    if conflicts:
        raise RuntimeError("output conflict; refusing to overwrite: " + ", ".join(conflicts))


def load_coordinate_reference() -> tuple[np.ndarray, np.ndarray]:
    with np.load(REFERENCE, allow_pickle=False) as ref:
        lat_ascending = ref["lat"].copy()
        lon = ref["lon"].astype(np.float64).copy()
    return lat_ascending[::-1].copy(), lon


def main() -> int:
    generated = datetime.now(timezone.utc).isoformat()
    assert_no_output_conflicts()

    if not SRC.is_dir():
        raise RuntimeError(f"missing source directory: {SRC}")

    npz_paths = sorted(SRC.glob("*.npz"))
    if len(npz_paths) != 28:
        raise RuntimeError(f"expected 28 corrected NPZ files, found {len(npz_paths)}")
    years = [int(path.stem) for path in npz_paths]
    if years != EXPECTED_YEARS:
        raise RuntimeError(f"unexpected corrected NPZ years: {years}")

    checksums_hash = sha256(CHECKSUMS)
    manifest_hash = sha256(MANIFEST)
    correction_summary_hash = sha256(CORRECTION_SUMMARY)
    if checksums_hash != EXPECTED_CHECKSUMS_SHA256:
        raise RuntimeError(f"Task 08B.1 checksums changed: {checksums_hash}")
    if manifest_hash != EXPECTED_MANIFEST_SHA256:
        raise RuntimeError(f"Task 08B.1 manifest changed: {manifest_hash}")
    if correction_summary_hash != EXPECTED_CORRECTION_SUMMARY_SHA256:
        raise RuntimeError(f"Task 08B.1 correction summary changed: {correction_summary_hash}")

    checksums = parse_checksums(CHECKSUMS)
    with MANIFEST.open("r", encoding="utf-8", newline="") as handle:
        manifest_rows = list(csv.DictReader(handle))
    if len(manifest_rows) != 28:
        raise RuntimeError(f"expected 28 manifest rows, found {len(manifest_rows)}")
    manifest_by_year = {int(row["year"]): row for row in manifest_rows}
    if sorted(manifest_by_year) != EXPECTED_YEARS:
        raise RuntimeError("manifest years do not match 1998-2025")

    manifest_days = sum(int(row["days"]) for row in manifest_rows)
    manifest_cells = sum(int(row["cells"]) for row in manifest_rows)
    if manifest_days != EXPECTED_DAYS or manifest_cells != EXPECTED_CELLS:
        raise RuntimeError(
            f"manifest totals mismatch: days={manifest_days}, cells={manifest_cells}"
        )

    expected_lat, expected_lon = load_coordinate_reference()
    if expected_lat.shape != (EXPECTED_LAT_COUNT,) or expected_lon.shape != (EXPECTED_LON_COUNT,):
        raise RuntimeError("invalid coordinate reference shape")
    if not np.all(np.diff(expected_lat) < 0):
        raise RuntimeError("reference latitude is not strictly descending after orientation")
    if not np.all(np.diff(expected_lon) > 0):
        raise RuntimeError("reference longitude is not strictly ascending")
    if not np.isclose(expected_lat[0], 0.65, atol=1e-12) or not np.isclose(expected_lat[-1], -2.15, atol=1e-12):
        raise RuntimeError("unexpected latitude endpoints")
    if not np.isclose(expected_lon[0], -81.15, atol=1e-5) or not np.isclose(expected_lon[-1], -79.15, atol=1e-5):
        raise RuntimeError("unexpected longitude endpoints")

    precipitation = np.empty((EXPECTED_DAYS, EXPECTED_LAT_COUNT, EXPECTED_LON_COUNT), dtype=np.float32)
    precipitation_cnt = np.empty((EXPECTED_DAYS, EXPECTED_LAT_COUNT, EXPECTED_LON_COUNT), dtype=np.int8)
    dates = np.empty((EXPECTED_DAYS,), dtype="U10")

    input_rows = []
    position = 0
    checksums_by_name = {Path(key).name: value for key, value in checksums.items()}
    for path in npz_paths:
        year = int(path.stem)
        file_hash = sha256(path)
        manifest_row = manifest_by_year[year]
        checksum_entry = checksums.get(rel(path)) or checksums_by_name.get(path.name)
        if file_hash != manifest_row["corrected_sha256"]:
            raise RuntimeError(f"manifest hash mismatch for {path}: {file_hash}")
        if checksum_entry != file_hash:
            raise RuntimeError(f"checksums.sha256 mismatch for {path}: {file_hash}")

        with np.load(path, allow_pickle=False) as z:
            if set(z.files) != {"precipitation", "precipitation_cnt", "dates", "lat", "lon"}:
                raise RuntimeError(f"unexpected keys in {path}: {z.files}")
            precip = z["precipitation"].copy()
            count = z["precipitation_cnt"].copy()
            file_dates = z["dates"].copy()
            lat = z["lat"].copy()
            lon = z["lon"].copy()

        expected_days = 366 if calendar.isleap(year) else 365
        if year == 2025:
            expected_days = 273
        if precip.dtype != np.float32 or precip.shape != (expected_days, EXPECTED_LAT_COUNT, EXPECTED_LON_COUNT):
            raise RuntimeError(f"invalid precipitation dtype/shape in {path}: {precip.dtype} {precip.shape}")
        if count.dtype != np.int8 or count.shape != (expected_days, EXPECTED_LAT_COUNT, EXPECTED_LON_COUNT):
            raise RuntimeError(f"invalid precipitation_cnt dtype/shape in {path}: {count.dtype} {count.shape}")
        if file_dates.dtype != np.dtype("<U10") or file_dates.shape != (expected_days,):
            raise RuntimeError(f"invalid dates dtype/shape in {path}: {file_dates.dtype} {file_dates.shape}")
        if lat.dtype != np.float64 or lat.shape != (EXPECTED_LAT_COUNT,):
            raise RuntimeError(f"invalid lat dtype/shape in {path}: {lat.dtype} {lat.shape}")
        if lon.dtype != np.float64 or lon.shape != (EXPECTED_LON_COUNT,):
            raise RuntimeError(f"invalid lon dtype/shape in {path}: {lon.dtype} {lon.shape}")
        if not np.array_equal(lat, expected_lat):
            raise RuntimeError(f"lat mismatch in {path}")
        if not np.array_equal(lon, expected_lon):
            raise RuntimeError(f"lon mismatch in {path}")

        expected_year_dates = expected_calendar()[position : position + expected_days]
        if not np.array_equal(file_dates, np.array(expected_year_dates, dtype="U10")):
            raise RuntimeError(f"calendar mismatch in {path}")

        if not np.isfinite(precip).all():
            raise RuntimeError(f"non-finite precipitation in {path}; fill must be preserved, not NaN/inf")
        if int(((count < 0) | (count > 48)).sum()) != 0:
            raise RuntimeError(f"precipitation_cnt out of range in {path}")

        precipitation[position : position + expected_days] = precip
        precipitation_cnt[position : position + expected_days] = count
        dates[position : position + expected_days] = file_dates
        position += expected_days

        input_rows.append(
            {
                "year": year,
                "days": expected_days,
                "cells": int(precip.size),
                "path": rel(path),
                "bytes": path.stat().st_size,
                "sha256": file_hash,
                "manifest_sha256": manifest_row["corrected_sha256"],
                "checksum_match": checksum_entry == file_hash,
                "lat_order": "descending",
                "lon_order": "ascending",
            }
        )

    if position != EXPECTED_DAYS:
        raise RuntimeError(f"assembled {position} days, expected {EXPECTED_DAYS}")

    expected_dates = expected_calendar()
    if len(expected_dates) != EXPECTED_DAYS:
        raise RuntimeError("internal expected calendar length mismatch")
    expected_dates_array = np.array(expected_dates, dtype="U10")
    if not np.array_equal(dates, expected_dates_array):
        raise RuntimeError("consolidated dates do not match expected calendar")
    if len(set(dates.tolist())) != EXPECTED_DAYS:
        raise RuntimeError("duplicate dates in consolidated series")
    if dates[0] != "1998-01-01" or dates[-1] != "2025-09-30":
        raise RuntimeError("unexpected first/last date")
    date_values = [date.fromisoformat(item) for item in dates.tolist()]
    if any((date_values[i] - date_values[i - 1]).days != 1 for i in range(1, len(date_values))):
        raise RuntimeError("dates are not strictly consecutive")

    days_by_year = Counter(item[:4] for item in dates.tolist())
    expected_days_by_year = {}
    for year in EXPECTED_YEARS:
        if year == 2025:
            expected_days_by_year[str(year)] = 273
        else:
            expected_days_by_year[str(year)] = 366 if calendar.isleap(year) else 365
    if dict(days_by_year) != expected_days_by_year:
        raise RuntimeError(f"days by year mismatch: {dict(days_by_year)}")

    filled = precipitation == FILL_VALUE
    finite = np.isfinite(precipitation)
    missing = filled | ~finite
    valid = ~missing
    zero = valid & (precipitation == 0)
    positive = valid & (precipitation > 0)
    negative = valid & (precipitation < 0)
    valid_values = precipitation[valid]
    if valid_values.size == 0:
        raise RuntimeError("no valid precipitation values")
    fill_count = int(filled.sum())
    nan_count = int(np.isnan(precipitation).sum())
    inf_count = int(np.isinf(precipitation).sum())
    missing_count = int(missing.sum())
    zero_count = int(zero.sum())
    positive_count = int(positive.sum())
    negative_count = int(negative.sum())
    if nan_count or inf_count:
        raise RuntimeError(f"NaN/inf precipitation present: NaN={nan_count}, inf={inf_count}")
    if missing_count != fill_count:
        raise RuntimeError("missing precipitation includes unexpected non-finite values")

    precipitation_min = float(valid_values.min())
    precipitation_max = float(valid_values.max())
    precipitation_mean = float(valid_values.mean(dtype=np.float64))
    precipitation_median = float(np.median(valid_values))

    missing_by_year = {}
    for year in EXPECTED_YEARS:
        indices = np.flatnonzero(np.char.startswith(dates.astype(str), str(year)))
        missing_by_year[str(year)] = int(missing[indices].sum())

    missing_by_cell = missing.sum(axis=0).astype(np.int64)
    missing_by_cell_total = int(missing_by_cell.sum())
    if missing_by_cell_total != missing_count:
        raise RuntimeError("missing_by_cell total mismatch")

    count_unique, count_counts = np.unique(precipitation_cnt, return_counts=True)
    count_histogram = {str(int(value)): int(n) for value, n in zip(count_unique.tolist(), count_counts.tolist())}
    count_masked = int(np.ma.isMaskedArray(precipitation_cnt))
    count_out_of_range = int(((precipitation_cnt < 0) | (precipitation_cnt > 48)).sum())

    expected_for_concatenation = all(row["checksum_match"] for row in input_rows)
    if not expected_for_concatenation:
        raise RuntimeError("input checksum mismatch")

    temp_npz = TEMP_NPZ
    np.savez_compressed(
        temp_npz,
        precipitation=precipitation,
        precipitation_cnt=precipitation_cnt,
        dates=dates,
        lat=expected_lat,
        lon=expected_lon,
    )
    temp_hash = sha256(temp_npz)

    with np.load(temp_npz, allow_pickle=False) as z:
        if set(z.files) != {"precipitation", "precipitation_cnt", "dates", "lat", "lon"}:
            raise RuntimeError("temporary NPZ keys are invalid")
        if z["precipitation"].dtype != np.float32 or z["precipitation"].shape != precipitation.shape:
            raise RuntimeError("temporary precipitation dtype/shape invalid")
        if z["precipitation_cnt"].dtype != np.int8 or z["precipitation_cnt"].shape != precipitation_cnt.shape:
            raise RuntimeError("temporary precipitation_cnt dtype/shape invalid")
        if z["dates"].dtype != np.dtype("<U10") or z["dates"].shape != dates.shape:
            raise RuntimeError("temporary dates dtype/shape invalid")
        if z["lat"].dtype != np.float64 or z["lat"].shape != expected_lat.shape:
            raise RuntimeError("temporary lat dtype/shape invalid")
        if z["lon"].dtype != np.float64 or z["lon"].shape != expected_lon.shape:
            raise RuntimeError("temporary lon dtype/shape invalid")
        if not np.array_equal(z["precipitation"], precipitation):
            raise RuntimeError("temporary precipitation differs from assembled array")
        if not np.array_equal(z["precipitation_cnt"], precipitation_cnt):
            raise RuntimeError("temporary precipitation_cnt differs from assembled array")
        if not np.array_equal(z["dates"], dates):
            raise RuntimeError("temporary dates differ from assembled array")
        if not np.array_equal(z["lat"], expected_lat) or not np.array_equal(z["lon"], expected_lon):
            raise RuntimeError("temporary coordinates differ from expected coordinates")

    position = 0
    for path in npz_paths:
        year = int(path.stem)
        expected_days = 366 if calendar.isleap(year) else 365
        if year == 2025:
            expected_days = 273
        with np.load(path, allow_pickle=False) as z:
            if not np.array_equal(z["precipitation"], precipitation[position : position + expected_days]):
                raise RuntimeError(f"consolidated precipitation mismatch for {year}")
            if not np.array_equal(z["precipitation_cnt"], precipitation_cnt[position : position + expected_days]):
                raise RuntimeError(f"consolidated precipitation_cnt mismatch for {year}")
            if not np.array_equal(z["dates"], dates[position : position + expected_days]):
                raise RuntimeError(f"consolidated dates mismatch for {year}")
            if not np.array_equal(z["lat"], expected_lat) or not np.array_equal(z["lon"], expected_lon):
                raise RuntimeError(f"consolidated coordinates mismatch for {year}")
        position += expected_days

    sample_dates = ["1998-01-01", "2000-02-29", "2010-06-15", "2025-09-30"]
    spatial_samples = []
    for sample_date in sample_dates:
        index = int(np.flatnonzero(dates == sample_date)[0])
        cells = [
            ("northwest", 0, 0),
            ("northeast", 0, EXPECTED_LON_COUNT - 1),
            ("southwest", EXPECTED_LAT_COUNT - 1, 0),
            ("southeast", EXPECTED_LAT_COUNT - 1, EXPECTED_LON_COUNT - 1),
            ("center", EXPECTED_LAT_COUNT // 2, EXPECTED_LON_COUNT // 2),
        ]
        for label, row, col in cells:
            spatial_samples.append(
                {
                    "date": sample_date,
                    "position": label,
                    "row": row,
                    "col": col,
                    "lat": float(expected_lat[row]),
                    "lon": float(expected_lon[col]),
                    "precipitation": float(precipitation[index, row, col]),
                    "precipitation_cnt": int(precipitation_cnt[index, row, col]),
                }
            )

    if OUT_NPZ.exists() or OUT_META.exists() or OUT_SHA.exists():
        raise RuntimeError("final output appeared before rename; refusing to overwrite")
    os.replace(temp_npz, OUT_NPZ)
    final_hash = sha256(OUT_NPZ)
    if final_hash != temp_hash:
        raise RuntimeError("final NPZ hash differs from validated temporary NPZ")

    statistics = {
        "precipitation": {
            "dtype": str(precipitation.dtype),
            "shape": list(precipitation.shape),
            "units": "mm/day",
            "fill_value": FILL_VALUE_TEXT,
            "fill_count": fill_count,
            "nan_count": nan_count,
            "inf_count": inf_count,
            "missing_count": missing_count,
            "valid_count": int(valid_values.size),
            "min": precipitation_min,
            "max": precipitation_max,
            "mean": precipitation_mean,
            "median": precipitation_median,
            "zero_count": zero_count,
            "positive_count": positive_count,
            "negative_valid_count": negative_count,
        },
        "precipitation_cnt": {
            "dtype": str(precipitation_cnt.dtype),
            "shape": list(precipitation_cnt.shape),
            "units": "count",
            "unique_values": [int(value) for value in count_unique.tolist()],
            "histogram": count_histogram,
            "min": int(precipitation_cnt.min()),
            "max": int(precipitation_cnt.max()),
            "masked_count": count_masked,
            "out_of_range_count": count_out_of_range,
        },
    }
    validations = {
        "inputs_present": True,
        "input_hashes_match_manifest": True,
        "input_hashes_match_checksums": True,
        "input_artifact_hashes_match_task_08b1": True,
        "required_variables_present": True,
        "dtypes_and_shapes_valid": True,
        "coordinates_identical_across_years": True,
        "latitude_strictly_descending": True,
        "longitude_strictly_ascending": True,
        "dates_match_expected_calendar": True,
        "dates_consecutive": True,
        "no_duplicate_dates": True,
        "no_missing_dates": True,
        "no_dates_outside_period": True,
        "temporary_npz_reopened": True,
        "temporary_npz_arrays_valid": True,
        "all_years_match_annual_npz": True,
        "no_information_lost": True,
        "no_fill_replaced_with_zero": True,
        "spatial_orientation_preserved": True,
    }
    metadata = {
        "product": {
            "name": "GPM IMERG Final Precipitation L3 1 day 0.1 degree x 0.1 degree",
            "short_name": "GPM_3IMERGDF",
            "version": "V07B",
            "doi": "10.5067/GPM/IMERGDF/DAY/07",
            "precipitation_units": "mm/day",
        },
        "temporal": {
            "start": dates[0],
            "end": dates[-1],
            "days": int(dates.size),
            "expected_start": "1998-01-01",
            "expected_end": "2025-09-30",
            "expected_days": EXPECTED_DAYS,
            "calendar": "daily, strictly consecutive",
            "days_by_year": dict(days_by_year),
        },
        "dimensions": {
            "precipitation": list(precipitation.shape),
            "precipitation_cnt": list(precipitation_cnt.shape),
            "dates": list(dates.shape),
            "lat": list(expected_lat.shape),
            "lon": list(expected_lon.shape),
        },
        "data_types": {
            "precipitation": str(precipitation.dtype),
            "precipitation_cnt": str(precipitation_cnt.dtype),
            "dates": str(dates.dtype),
            "lat": str(expected_lat.dtype),
            "lon": str(expected_lon.dtype),
        },
        "coordinates": {
            "lat": [float(value) for value in expected_lat],
            "lon": [float(value) for value in expected_lon],
            "lat_count": EXPECTED_LAT_COUNT,
            "lon_count": EXPECTED_LON_COUNT,
        },
        "spatial_orientation": {
            "latitude": "strictly descending, approximately 0.65 to -2.15",
            "longitude": "strictly ascending, approximately -81.15 to -79.15",
            "transform_reapplied": False,
        },
        "fill_value": {
            "value": FILL_VALUE_TEXT,
            "count": fill_count,
            "replaced_with_zero": False,
        },
        "provenance": {
            "source_directory": rel(SRC),
            "source_files": input_rows,
            "input_artifacts": {
                "checksums": {"path": rel(CHECKSUMS), "sha256": checksums_hash},
                "manifest": {"path": rel(MANIFEST), "sha256": manifest_hash},
                "correction_summary": {
                    "path": rel(CORRECTION_SUMMARY),
                    "sha256": correction_summary_hash,
                },
                "coordinate_reference": {"path": rel(REFERENCE), "sha256": sha256(REFERENCE)},
            },
        },
        "output": {
            "path": rel(OUT_NPZ),
            "bytes": OUT_NPZ.stat().st_size,
            "sha256": final_hash,
        },
        "statistics": statistics,
        "validations": validations,
        "verdict": "PASS — CONSOLIDATED TIME SERIES VALIDATED",
        "generated_utc": generated,
    }
    evidence = {
        "generated_utc": generated,
        "verdict": metadata["verdict"],
        "inputs": {
            "files": input_rows,
            "artifact_hashes": metadata["provenance"]["input_artifacts"],
        },
        "temporal": metadata["temporal"],
        "coordinates": {
            "lat": [float(value) for value in expected_lat],
            "lon": [float(value) for value in expected_lon],
        },
        "statistics": statistics,
        "missing_by_year": missing_by_year,
        "missing_by_cell_total": missing_by_cell_total,
        "spatial_samples": spatial_samples,
        "validations": validations,
        "output": metadata["output"],
    }

    RESULTS.mkdir(parents=True, exist_ok=True)
    write_csv(
        RESULTS / "input_hashes.csv",
        ["year", "days", "cells", "path", "bytes", "sha256", "manifest_sha256", "checksum_match", "lat_order", "lon_order"],
        input_rows,
    )
    write_csv(
        RESULTS / "missing_by_year.csv",
        ["year", "days", "missing_cells"],
        [
            {"year": year, "days": int(days_by_year[str(year)]), "missing_cells": missing_by_year[str(year)]}
            for year in EXPECTED_YEARS
        ],
    )
    write_csv(
        RESULTS / "missing_by_cell.csv",
        ["row", "col", "lat", "lon", "missing_days"],
        [
            {
                "row": row,
                "col": col,
                "lat": float(expected_lat[row]),
                "lon": float(expected_lon[col]),
                "missing_days": int(missing_by_cell[row, col]),
            }
            for row in range(EXPECTED_LAT_COUNT)
            for col in range(EXPECTED_LON_COUNT)
        ],
    )
    write_json(RESULTS / "spatial_samples.json", {"samples": spatial_samples})
    write_json(RESULTS / "consolidation_results.json", evidence)

    write_json(TEMP_META, metadata)
    TEMP_META.replace(OUT_META)
    TEMP_SHA.write_text(f"{final_hash}  {rel(OUT_NPZ)}\n", encoding="utf-8", newline="\n")
    TEMP_SHA.replace(OUT_SHA)

    print(
        json.dumps(
            {
                "verdict": metadata["verdict"],
                "output": metadata["output"],
                "days": int(dates.size),
                "shape": list(precipitation.shape),
                "precipitation": statistics["precipitation"],
                "precipitation_cnt": statistics["precipitation_cnt"],
                "missing_by_year": missing_by_year,
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
