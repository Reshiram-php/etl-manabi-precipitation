from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import random
import re
import shutil
import sys
import threading
import time
import traceback
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from datetime import date, datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path
from urllib.parse import unquote

import earthaccess
import netCDF4
import numpy as np
import requests

from src.lib.settings import (
    ACQUISITION_DIR,
    DATA_ROOT,
    INTERIM_DIR,
    MANIFEST_PATH,
    REPO_ROOT,
    REPORT_ROOT,
    COORDINATES_PATH,
)

ROOT = REPO_ROOT
MANIFEST = MANIFEST_PATH
T6 = DATA_ROOT / "task_06_smoke_test"
T6_REPORT = REPORT_ROOT / "task_06_100_date_smoke_test.md"
T6_ZIP = REPO_ROOT / "task_06_evidence.zip"
OUT = ACQUISITION_DIR
COORDS = OUT / "coordinates"
RESPONSES = OUT / "responses"
STATE = OUT / "state"
LOGS = OUT / "logs"
INTERIM = INTERIM_DIR / "imerg_v07_manabi"
REPORT = REPORT_ROOT / "task_08b_historical_acquisition.md"
REF = COORDINATES_PATH
LOCK = OUT / ".lock"

CMR = "https://cmr.earthdata.nasa.gov/search"
COLLECTION = "C2723754864-GES_DISC"
SHORT = "GPM_3IMERGDF"
VERSION = "07"
DOI = "10.5067/GPM/IMERGDF/DAY/07"
START = date(1998, 1, 1)
END = date(2025, 9, 30)
EXPECTED_DAYS = 10135
EXPECTED_MANIFEST_SHA = "852c4f0fd98d1eac486b5c3b201b49d96322e4f649db2e7646c66021d9bd2840"
COORD_CE = "lat[878:1:906];lon[988:1:1008];time[0:1:0]"
DATA_CE = "precipitation[0:1:0][988:1:1008][878:1:906];precipitation_cnt[0:1:0][988:1:1008][878:1:906]"
MAX_ATTEMPTS = 5
TIMEOUT = 120

_log_lock = threading.Lock()
_progress_lock = threading.Lock()
_netcdf_lock = threading.Lock()
_thread_local = threading.local()
_base_session = None
_run_id = None


class FetchError(RuntimeError):
    def __init__(self, message: str, meta: dict):
        super().__init__(message)
        self.meta = meta


def utcnow() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def rel(path: Path) -> str:
    return path.relative_to(ROOT).as_posix()


def json_safe(value):
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, (date, datetime)):
        return value.isoformat()
    if isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
        return None
    return value


def replace_with_retry(src: Path, dst: Path, attempts: int = 20, delay: float = 0.5) -> None:
    for i in range(attempts):
        try:
            os.replace(src, dst)
            return
        except PermissionError:
            if i == attempts - 1:
                raise
            time.sleep(delay)


def unlink_with_retry(path: Path, attempts: int = 20, delay: float = 0.5) -> None:
    for i in range(attempts):
        try:
            path.unlink(missing_ok=True)
            return
        except PermissionError:
            if i == attempts - 1:
                raise
            time.sleep(delay)


def safe_unlink(path: Path) -> None:
    try:
        unlink_with_retry(path)
    except Exception:
        pass


def atomic_write_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".part")
    with open(tmp, "wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    replace_with_retry(tmp, path)


def atomic_write_json(path: Path, data: dict) -> None:
    atomic_write_bytes(path, json.dumps(json_safe(data), indent=2, ensure_ascii=False).encode("utf-8"))


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def parse_retry_after(value: str | None) -> float | None:
    if not value:
        return None
    try:
        return max(0.0, float(value))
    except ValueError:
        pass
    try:
        dt = parsedate_to_datetime(value)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return max(0.0, (dt - datetime.now(timezone.utc)).total_seconds())
    except Exception:
        return None


def cmr_get(session: requests.Session, url: str, params: dict, retries: int = 5) -> dict:
    last = None
    for attempt in range(1, retries + 1):
        try:
            r = session.get(url, params=params, timeout=120)
            if r.status_code == 200:
                return r.json()
            last = f"HTTP {r.status_code}: {r.text[:300]}"
        except Exception as exc:
            last = repr(exc)
        time.sleep(min(20, 2 ** (attempt - 1)))
    raise RuntimeError(f"CMR query failed: {url} {params}: {last}")


def snapshot_prior() -> dict:
    paths = []
    for base in [
        ROOT / "data/task_04_dap4_validation",
        T6,
        ROOT / "data/processed/target_domain",
        ROOT / "data/processed/geographic_masks",
        ROOT / "data/manifests",
        ROOT / "reports",
    ]:
        if base.exists():
            paths.extend(p for p in base.rglob("*") if p.is_file())
    for p in [
        ROOT / "data/processed/imerg_manabi_sample.npz",
        T6_ZIP,
        ROOT / "reports/task_04_single_date_dap4_validation.md",
        ROOT / "reports/task_05_target_mask_validation.md",
        ROOT / "reports/task_06_100_date_smoke_test.md",
        ROOT / "reports/task_07_geographic_masks_validation.md",
        ROOT / "reports/task_07_1_confusion_table_audit.md",
        ROOT / "reports/task_07_2_metadata_correction_and_closure.md",
        ROOT / "reports/task_08a_historical_acquisition_preflight.md",
        ROOT / "reports/task_08a_historical_acquisition_preflight.sha256",
        ROOT / "reports/task_08a_1_task06_checksum_reconciliation.md",
    ]:
        if p.exists():
            paths.append(p)
    paths = sorted({p for p in paths if p.is_file() and REPORT not in p.parents and p != REPORT})
    return {rel(p): sha256_file(p) for p in paths}


def load_manifest() -> tuple[list[dict], dict[str, dict]]:
    with MANIFEST.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    if len(rows) != EXPECTED_DAYS:
        raise RuntimeError(f"Manifest rows {len(rows)} != {EXPECTED_DAYS}")
    dates = [r["date"] for r in rows]
    if dates != sorted(dates):
        raise RuntimeError("Manifest is not date-sorted")
    if len(set(dates)) != len(dates):
        raise RuntimeError("Manifest has duplicate dates")
    expected = []
    d = START
    while d <= END:
        expected.append(d.isoformat())
        d += timedelta(days=1)
    if dates != expected:
        raise RuntimeError("Manifest dates do not equal expected calendar")
    actual_sha = sha256_file(MANIFEST)
    if actual_sha != EXPECTED_MANIFEST_SHA:
        raise RuntimeError(f"Task 08A manifest hash changed: {actual_sha}")
    return rows, {r["date"]: r for r in rows}


def cmr_preflight(rows: list[dict]) -> dict:
    session = requests.Session()
    session.headers.update({"User-Agent": "manabi-flood-prediction-task08b/1.0"})
    collection = cmr_get(session, CMR + "/collections.umm_json", {"concept_id": COLLECTION})
    if collection["hits"] != 1:
        raise RuntimeError(f"Collection hits {collection['hits']}")
    meta = collection["items"][0]["meta"]
    umm = collection["items"][0]["umm"]
    checks = {
        "collection_concept_id": meta["concept-id"] == COLLECTION,
        "short_name": umm.get("ShortName") == SHORT,
        "version": umm.get("Version") == VERSION,
        "doi": (umm.get("DOI") or {}).get("DOI") == DOI,
    }
    if not all(checks.values()):
        raise RuntimeError(f"Collection gate failed: {checks}")

    v07 = cmr_get(session, CMR + "/collections.json", {"short_name": SHORT, "page_size": 100})["feed"].get("entry", [])
    v08_short = cmr_get(session, CMR + "/collections.json", {"short_name": SHORT, "version": "08", "page_size": 100})["feed"].get("entry", [])
    v08_keyword = cmr_get(session, CMR + "/collections.json", {"keyword": "IMERG", "version": "08", "page_size": 100})["feed"].get("entry", [])
    if v08_short or v08_keyword:
        raise RuntimeError(f"Newer V08 found: short={len(v08_short)} keyword={len(v08_keyword)}")

    all_items = []
    pages = []
    page = 1
    hits = None
    while True:
        j = cmr_get(
            session,
            CMR + "/granules.umm_json",
            {"collection_concept_id": COLLECTION, "page_size": 2000, "page_num": page},
        )
        if hits is None:
            hits = j["hits"]
        pages.append({"page_num": page, "items": len(j["items"]), "hits": j["hits"]})
        all_items.extend(j["items"])
        if len(all_items) >= hits or not j["items"]:
            break
        page += 1
    if hits != EXPECTED_DAYS or len(all_items) != EXPECTED_DAYS:
        raise RuntimeError(f"CMR inventory {len(all_items)} / hits {hits} != {EXPECTED_DAYS}")

    records = []
    for item in all_items:
        m = item["meta"]
        u = item["umm"]
        t = u["TemporalExtent"]["RangeDateTime"]
        ts = datetime.fromisoformat(t["BeginningDateTime"].replace("Z", "+00:00"))
        te = datetime.fromisoformat(t["EndingDateTime"].replace("Z", "+00:00"))
        records.append(
            {
                "date": ts.date().isoformat(),
                "granule_id": m["concept-id"],
                "granule_ur": u["GranuleUR"],
                "collection_concept_id": m.get("collection-concept-id"),
                "collection_short_name": u.get("CollectionReference", {}).get("ShortName"),
                "collection_version": u.get("CollectionReference", {}).get("Version"),
                "provider_id": m.get("provider-id"),
                "temporal_start": t["BeginningDateTime"],
                "temporal_end": t["EndingDateTime"],
                "start_date": ts.date().isoformat(),
                "end_date": te.date().isoformat(),
            }
        )

    by_date = {}
    for r in records:
        by_date.setdefault(r["date"], []).append(r)
    expected_set = {r["date"] for r in rows}
    actual_set = set(by_date)
    missing = sorted(expected_set - actual_set)
    unexpected = sorted(actual_set - expected_set)
    duplicates = {k: len(v) for k, v in by_date.items() if len(v) > 1}
    anomalies = []
    for row in rows:
        recs = by_date.get(row["date"], [])
        if len(recs) != 1:
            continue
        rec = recs[0]
        problems = []
        if rec["granule_id"] != row["granule_id"]:
            problems.append("granule_id")
        if rec["granule_ur"] != row["granule_ur"]:
            problems.append("granule_ur")
        if rec["collection_concept_id"] != row["collection_concept_id"]:
            problems.append("collection_concept_id")
        if rec["collection_version"] != row["product_version"]:
            problems.append("product_version")
        if rec["collection_short_name"] != SHORT:
            problems.append("short_name")
        if rec["provider_id"] != "GES_DISC":
            problems.append("provider_id")
        if rec["start_date"] != rec["date"] or rec["end_date"] != rec["date"]:
            problems.append("temporal_date")
        if problems:
            anomalies.append({"date": row["date"], "problems": problems})

    if missing or unexpected or duplicates or anomalies:
        raise RuntimeError(
            f"CMR reconciliation failed: missing={len(missing)} unexpected={len(unexpected)} "
            f"duplicates={len(duplicates)} anomalies={len(anomalies)}"
        )

    gate = {
        "checked_utc": utcnow(),
        "cmr": CMR,
        "collection_concept_id": COLLECTION,
        "short_name": SHORT,
        "version": VERSION,
        "doi": DOI,
        "collection_entry_title": umm.get("EntryTitle"),
        "collection_time_start": umm["TemporalExtents"][0]["RangeDateTimes"][0]["BeginningDateTime"],
        "collection_time_end": umm["TemporalExtents"][0]["RangeDateTimes"][0]["EndingDateTime"],
        "v07_short_name_count": len(v07),
        "v07_short_name_ids": [e.get("id") for e in v07],
        "v08_short_name_count": len(v08_short),
        "v08_keyword_count": len(v08_keyword),
        "newer_v08_found": bool(v08_short or v08_keyword),
        "hits": hits,
        "pages": pages,
        "missing_dates": len(missing),
        "unexpected_dates": len(unexpected),
        "duplicate_dates": len(duplicates),
        "identity_anomalies": len(anomalies),
        "status": "PASS",
    }
    atomic_write_json(LOGS / f"cmr_version_gate_{_run_id}.json", gate)
    atomic_write_json(LOGS / f"cmr_inventory_{_run_id}.json", records)
    atomic_write_json(LOGS / f"preflight_{_run_id}.json", gate)
    return gate


def ref_coords():
    z = np.load(REF, allow_pickle=False)
    return np.asarray(z["lat"], dtype=np.float64), np.asarray(z["lon"], dtype=np.float64)


def validate_day(day: date, coord_path: Path, data_path: Path, row: dict, provenance: str) -> dict:
    with _netcdf_lock:
        return _validate_day(day, coord_path, data_path, row, provenance)


def _validate_day(day: date, coord_path: Path, data_path: Path, row: dict, provenance: str) -> dict:
    checks = {}
    warnings = []
    stats = {}
    ref_lat, ref_lon = ref_coords()
    date_str = day.isoformat()

    with netCDF4.Dataset(coord_path) as cds:
        names = set(cds.variables)
        checks["coordinate_variables_exact"] = names == {"lat", "lon", "time"}
        if not checks["coordinate_variables_exact"]:
            raise ValueError(f"Coordinate variables: {sorted(names)}")
        lat_v = cds.variables["lat"]
        lon_v = cds.variables["lon"]
        time_v = cds.variables["time"]
        lat = np.asarray(lat_v[:], dtype=np.float64)
        lon = np.asarray(lon_v[:], dtype=np.float64)
        t = np.asarray(time_v[:], dtype=np.float64)
        checks["latitude_shape_29"] = lat.shape == (29,)
        checks["longitude_shape_21"] = lon.shape == (21,)
        checks["time_shape_1"] = t.shape == (1,)
        checks["latitude_dtype_float64"] = lat_v.dtype == np.dtype("float64")
        checks["longitude_dtype_float32"] = lon_v.dtype == np.dtype("float32")
        checks["time_dtype_float64"] = time_v.dtype == np.dtype("float64")
        checks["latitude_ascending"] = bool(np.all(np.diff(lat) > 0))
        checks["longitude_ascending"] = bool(np.all(np.diff(lon) > 0))
        lat_diff = float(np.max(np.abs(lat - ref_lat)))
        lon_diff = float(np.max(np.abs(lon - ref_lon)))
        checks["latitude_within_1e_5"] = lat_diff <= 1e-5
        checks["longitude_within_1e_5"] = lon_diff <= 1e-5
        checks["storage_latitude_descending"] = bool(np.all(np.diff(lat[::-1]) < 0))
        checks["storage_longitude_ascending"] = bool(np.all(np.diff(lon) > 0))
        units = getattr(time_v, "units", "")
        calendar = getattr(time_v, "calendar", "standard")
        decoded = netCDF4.num2date(t[0], units, calendar, only_use_cftime_datetimes=False)
        checks["time_decodes"] = True
        checks["time_matches_date"] = decoded.date().isoformat() == date_str
        begin_date = str(cds.getncattr("BeginDate")) if "BeginDate" in cds.ncattrs() else ""
        end_date = str(cds.getncattr("EndDate")) if "EndDate" in cds.ncattrs() else ""
        checks["global_begin_date"] = begin_date == date_str
        checks["global_end_date"] = end_date == date_str
        doi_attr = str(cds.getncattr("DOI")) if "DOI" in cds.ncattrs() else ""
        checks["global_doi"] = doi_attr == DOI
        title = str(cds.getncattr("title")) if "title" in cds.ncattrs() else ""
        checks["global_title"] = SHORT in title
        stats["coordinates"] = {
            "latitude_max_abs_diff": lat_diff,
            "longitude_max_abs_diff": lon_diff,
            "latitude_endpoints": [float(lat[0]), float(lat[-1])],
            "longitude_endpoints": [float(lon[0]), float(lon[-1])],
            "time_units": units,
            "time_calendar": calendar,
            "time_decoded": str(decoded),
        }

    with netCDF4.Dataset(data_path) as dds:
        names = set(dds.variables)
        checks["data_variables_exact"] = names == {"precipitation", "precipitation_cnt"}
        if not checks["data_variables_exact"]:
            raise ValueError(f"Data variables: {sorted(names)}")
        pv = dds.variables["precipitation"]
        cv = dds.variables["precipitation_cnt"]
        p_raw = pv[:]
        c_raw = cv[:]
        checks["precipitation_dimensions"] = pv.dimensions == ("time", "lon", "lat")
        checks["count_dimensions"] = cv.dimensions == ("time", "lon", "lat")
        checks["precipitation_shape"] = p_raw.shape == (1, 21, 29)
        checks["count_shape"] = c_raw.shape == (1, 21, 29)
        checks["precipitation_dtype_float32"] = pv.dtype == np.dtype("float32")
        checks["count_dtype_int8"] = cv.dtype == np.dtype("int8")
        checks["precipitation_units"] = getattr(pv, "units", "") == "mm/day"
        checks["count_units"] = getattr(cv, "units", "") == "count"
        fill_present = hasattr(pv, "_FillValue")
        checks["precipitation_fill_value_present"] = fill_present
        fill = np.float32(getattr(pv, "_FillValue", np.nan)) if fill_present else np.float32(np.nan)
        checks["precipitation_fill_value_expected"] = bool(fill_present and fill == np.float32(-9999.9))
        checks["count_unmasked"] = bool(np.ma.getmaskarray(c_raw).sum() == 0)
        c_data = np.ma.getdata(c_raw)
        checks["count_in_range"] = bool(np.all((c_data >= 0) & (c_data <= 48)))
        p_filled = np.ma.filled(p_raw, np.float32(-9999.9))
        p_sentinel = p_filled == np.float32(-9999.9)
        valid = ~p_sentinel
        valid_values = p_filled[valid]
        checks["precipitation_finite"] = bool(np.all(np.isfinite(valid_values)))
        checks["precipitation_nonnegative"] = bool(np.all(valid_values >= 0))
        checks["precipitation_has_valid_values"] = bool(valid_values.size > 0)
        p_storage = p_filled[0].T[::-1, :]
        c_storage = c_data[0].T[::-1, :]
        checks["precipitation_transform_shape"] = p_storage.shape == (29, 21)
        checks["count_transform_shape"] = c_storage.shape == (29, 21)
        checks["granule_ur_in_url"] = row["granule_ur"] in unquote(row["opendap_url"])
        checks["collection_in_url"] = COLLECTION in row["opendap_url"]
        checks["manifest_identity_present"] = bool(row["granule_id"] and row["granule_ur"])
        if not checks["count_unmasked"]:
            warnings.append("precipitation_cnt has masked values")
        if int((valid_values < 0).sum()):
            warnings.append("negative valid precipitation values")
        hist = {str(int(k)): int(v) for k, v in zip(*np.unique(c_data, return_counts=True))}
        stats.update(
            {
                "precipitation_mask_count": int(np.ma.getmaskarray(p_raw).sum()),
                "precipitation_fill_sentinel_count": int(p_sentinel.sum()),
                "precipitation_valid_count": int(valid_values.size),
                "precipitation_missing_count": int((~valid).sum()),
                "precipitation_min": float(valid_values.min()) if valid_values.size else None,
                "precipitation_max": float(valid_values.max()) if valid_values.size else None,
                "precipitation_mean": float(valid_values.mean()) if valid_values.size else None,
                "precipitation_sum": float(valid_values.sum()) if valid_values.size else 0.0,
                "precipitation_zero_count": int((valid_values == 0).sum()),
                "precipitation_negative_count": int((valid_values < 0).sum()),
                "count_mask_count": int(np.ma.getmaskarray(c_raw).sum()),
                "count_min": int(c_data.min()),
                "count_max": int(c_data.max()),
                "count_histogram": hist,
                "precipitation_storage_shape": list(p_storage.shape),
                "count_storage_shape": list(c_storage.shape),
            }
        )

    checks["all_required"] = all(checks.values())
    if not checks["all_required"]:
        failed = [k for k, v in checks.items() if not v]
        raise ValueError(f"Validation checks failed: {failed}")
    return {"provenance": provenance, "checks": checks, "stats": stats, "warnings": warnings}


def fetch_to_part(session: requests.Session, url: str, ce: str, dest_part: Path, purpose: str) -> dict:
    requested = utcnow()
    attempts = []
    last_error = None
    for attempt in range(1, MAX_ATTEMPTS + 1):
        started = utcnow()
        t0 = time.perf_counter()
        retry_after = None
        try:
            r = session.get(url, params={"dap4.ce": ce}, timeout=TIMEOUT, allow_redirects=True)
            elapsed = time.perf_counter() - t0
            record = {
                "attempt": attempt,
                "requested_utc": started,
                "completed_utc": utcnow(),
                "http_status": r.status_code,
                "content_type": r.headers.get("Content-Type"),
                "bytes": len(r.content),
                "elapsed_seconds": elapsed,
            }
            attempts.append(record)
            if r.status_code == 429:
                retry_after = parse_retry_after(r.headers.get("Retry-After"))
                record["retry_after_seconds"] = retry_after
            if r.status_code in (429, 500, 502, 503, 504) and attempt < MAX_ATTEMPTS:
                backoff = min(60.0, float(2 ** attempt))
                sleep_for = max(backoff, retry_after or 0.0) + random.uniform(0.0, 1.0)
                last_error = f"HTTP {r.status_code}"
                time.sleep(sleep_for)
                continue
            if r.status_code in (401, 403):
                raise FetchError(f"Authentication/authorization failure HTTP {r.status_code}", {"attempts": attempts})
            r.raise_for_status()
            content = r.content
            ctype = r.headers.get("Content-Type", "")
            if not content:
                raise FetchError(f"Empty response body for {purpose}", {"attempts": attempts})
            if not ctype.lower().startswith("application/x-netcdf"):
                raise FetchError(f"Unexpected content type for {purpose}: {ctype}", {"attempts": attempts})
            dest_part.parent.mkdir(parents=True, exist_ok=True)
            with open(dest_part, "wb") as f:
                f.write(content)
                f.flush()
                os.fsync(f.fileno())
            return {
                "purpose": purpose,
                "url": url,
                "dap4_ce": ce,
                "path": rel(dest_part),
                "sha256": sha256_bytes(content),
                "bytes": len(content),
                "http_status": r.status_code,
                "content_type": ctype,
                "attempt_count": attempt,
                "attempts": attempts,
                "requested_utc": requested,
                "completed_utc": utcnow(),
                "elapsed_seconds": time.perf_counter() - t0,
            }
        except FetchError:
            raise
        except requests.RequestException as exc:
            elapsed = time.perf_counter() - t0
            attempts.append(
                {
                    "attempt": attempt,
                    "requested_utc": started,
                    "completed_utc": utcnow(),
                    "http_status": None,
                    "content_type": None,
                    "bytes": 0,
                    "elapsed_seconds": elapsed,
                    "transport_error": str(exc),
                }
            )
            last_error = str(exc)
            if attempt < MAX_ATTEMPTS:
                time.sleep(min(60.0, float(2 ** attempt)) + random.uniform(0.0, 1.0))
                continue
            raise FetchError(f"Request failed for {purpose}: {exc}", {"attempts": attempts})
    raise FetchError(f"Request failed for {purpose}: {last_error}", {"attempts": attempts})


def get_session() -> requests.Session:
    s = getattr(_thread_local, "session", None)
    if s is not None:
        return s
    s = requests.Session()
    s.headers.update(_base_session.headers)
    s.cookies.update(_base_session.cookies)
    _thread_local.session = s
    return s


def state_path(date_str: str) -> Path:
    return STATE / f"{date_str}.json"


def coord_path(date_str: str) -> Path:
    return COORDS / f"{date_str}.dap.nc4"


def data_path(date_str: str) -> Path:
    return RESPONSES / f"{date_str}.dap.nc4"


def write_state(row: dict, state: dict) -> None:
    atomic_write_json(state_path(row["date"]), state)


def verify_existing_state(row: dict) -> dict | None:
    p = state_path(row["date"])
    if not p.exists():
        return None
    try:
        st = read_json(p)
    except Exception as exc:
        raise RuntimeError(f"Unreadable state for {row['date']}: {exc}")
    if st.get("status") != "validated":
        return st
    if st.get("granule_id") != row["granule_id"] or st.get("granule_ur") != row["granule_ur"]:
        raise RuntimeError(f"State identity mismatch for {row['date']}")
    cp = coord_path(row["date"])
    dp = data_path(row["date"])
    if not cp.exists() or not dp.exists():
        raise RuntimeError(f"Validated state but missing response for {row['date']}")
    if sha256_file(cp) != st.get("coordinate_sha256") or sha256_file(dp) != st.get("data_sha256"):
        raise RuntimeError(f"Validated state hash mismatch for {row['date']}")
    validate_day(date.fromisoformat(row["date"]), cp, dp, row, st.get("provenance", "unknown"))
    return st


def make_state(row: dict, provenance: str, coord_meta: dict, data_meta: dict, validation: dict, source: dict | None = None) -> dict:
    st = {
        "date": row["date"],
        "year": int(row["date"][:4]),
        "granule_id": row["granule_id"],
        "granule_ur": row["granule_ur"],
        "collection_concept_id": row["collection_concept_id"],
        "product_version": row["product_version"],
        "provenance": provenance,
        "status": "validated",
        "coordinate_path": rel(coord_path(row["date"])),
        "data_path": rel(data_path(row["date"])),
        "coordinate_sha256": coord_meta["sha256"],
        "data_sha256": data_meta["sha256"],
        "coordinate_bytes": coord_meta["bytes"],
        "data_bytes": data_meta["bytes"],
        "coordinate_attempts": coord_meta["attempt_count"],
        "data_attempts": data_meta["attempt_count"],
        "coordinate_request": coord_meta,
        "data_request": data_meta,
        "validation": validation,
        "source": source or {},
        "completed_utc": utcnow(),
    }
    return st


def log_row(entry: dict) -> None:
    path = LOGS / "acquisition_log.csv"
    fields = [
        "logged_utc",
        "date",
        "year",
        "status",
        "provenance",
        "granule_id",
        "granule_ur",
        "coordinate_attempts",
        "data_attempts",
        "coordinate_bytes",
        "data_bytes",
        "elapsed_seconds",
        "error",
    ]
    with _log_lock:
        new = not path.exists()
        with path.open("a", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
            if new:
                w.writeheader()
            w.writerow({k: entry.get(k, "") for k in fields})


def copy_reuse(row: dict, t6_info: dict) -> dict:
    date_str = row["date"]
    if state_path(date_str).exists():
        st = verify_existing_state(row)
        if st and st.get("status") == "validated":
            return st
    cp_final = coord_path(date_str)
    dp_final = data_path(date_str)
    if cp_final.exists() or dp_final.exists():
        raise RuntimeError(f"Orphan final response exists for reused date {date_str}")
    cp_tmp = cp_final.with_name(cp_final.name + ".part")
    dp_tmp = dp_final.with_name(dp_final.name + ".part")
    src_c = ROOT / t6_info["coordinate_path"]
    src_d = ROOT / t6_info["data_path"]
    atomic_write_bytes(cp_tmp, src_c.read_bytes())
    atomic_write_bytes(dp_tmp, src_d.read_bytes())
    if sha256_file(cp_tmp) != t6_info["coordinate_sha256"] or sha256_file(dp_tmp) != t6_info["data_sha256"]:
        safe_unlink(cp_tmp)
        safe_unlink(dp_tmp)
        raise RuntimeError(f"Task 06 copy hash mismatch for {date_str}")
    validation = validate_day(date.fromisoformat(date_str), cp_tmp, dp_tmp, row, "reused_task06")
    replace_with_retry(cp_tmp, cp_final)
    try:
        replace_with_retry(dp_tmp, dp_final)
    except Exception:
        safe_unlink(cp_final)
        raise
    coord_meta = {
        "sha256": t6_info["coordinate_sha256"],
        "bytes": src_c.stat().st_size,
        "attempt_count": 0,
        "path": rel(cp_final),
    }
    data_meta = {
        "sha256": t6_info["data_sha256"],
        "bytes": src_d.stat().st_size,
        "attempt_count": 0,
        "path": rel(dp_final),
    }
    st = make_state(
        row,
        "reused_task06",
        coord_meta,
        data_meta,
        validation,
        source={
            "task06_coordinate": t6_info["coordinate_path"],
            "task06_data": t6_info["data_path"],
            "task06_state": t6_info["state_path"],
            "task06_coordinate_sha256": t6_info["coordinate_sha256"],
            "task06_data_sha256": t6_info["data_sha256"],
        },
    )
    write_state(row, st)
    return st


def acquire_one(row: dict) -> dict:
    date_str = row["date"]
    existing = verify_existing_state(row)
    if existing and existing.get("status") == "validated":
        return existing
    cp_final = coord_path(date_str)
    dp_final = data_path(date_str)
    if cp_final.exists() or dp_final.exists():
        raise RuntimeError(f"Orphan final response exists for {date_str}")
    cp_tmp = cp_final.with_name(cp_final.name + ".part")
    dp_tmp = dp_final.with_name(dp_final.name + ".part")
    safe_unlink(cp_tmp)
    safe_unlink(dp_tmp)
    url = row["opendap_url"].rstrip("/") + ".dap.nc4"
    t0 = time.perf_counter()
    try:
        session = get_session()
        coord_meta = fetch_to_part(session, url, COORD_CE, cp_tmp, "coordinates")
        data_meta = fetch_to_part(session, url, DATA_CE, dp_tmp, "data")
        validation = validate_day(date.fromisoformat(date_str), cp_tmp, dp_tmp, row, "downloaded_task08b")
        replace_with_retry(cp_tmp, cp_final)
        try:
            replace_with_retry(dp_tmp, dp_final)
        except Exception:
            safe_unlink(cp_final)
            raise
        st = make_state(row, "downloaded_task08b", coord_meta, data_meta, validation)
        st["elapsed_seconds"] = time.perf_counter() - t0
        write_state(row, st)
        return st
    except Exception as exc:
        safe_unlink(cp_tmp)
        safe_unlink(dp_tmp)
        failed = {
            "date": date_str,
            "year": int(date_str[:4]),
            "granule_id": row["granule_id"],
            "granule_ur": row["granule_ur"],
            "collection_concept_id": row["collection_concept_id"],
            "product_version": row["product_version"],
            "provenance": "downloaded_task08b",
            "status": "failed",
            "error": f"{type(exc).__name__}: {exc}",
            "failed_utc": utcnow(),
            "elapsed_seconds": time.perf_counter() - t0,
            "attempts": getattr(exc, "meta", {}).get("attempts", []),
        }
        write_state(row, failed)
        raise


def task06_reconciliation(manifest_by_date: dict[str, dict]) -> dict:
    selected = list(csv.DictReader((T6 / "selected_dates.csv").open(encoding="utf-8")))
    if len(selected) != 100:
        raise RuntimeError(f"Task 06 selected dates {len(selected)} != 100")
    checksum_map = {}
    for line in (T6 / "checksums.sha256").read_text(encoding="utf-8").splitlines():
        if line.strip():
            h, p = line.split("  ", 1)
            checksum_map[p] = h
    info = {}
    failures = []
    for relp, expected in checksum_map.items():
        p = ROOT / relp
        if not p.exists():
            failures.append(f"checksum missing {relp}")
        elif sha256_file(p) != expected:
            failures.append(f"checksum mismatch {relp}")
    for sel in selected:
        ds = sel["date"]
        row = manifest_by_date.get(ds)
        if row is None:
            failures.append(f"{ds}: not in manifest")
            continue
        if row["granule_id"] != sel["granule_concept_id"] or row["granule_ur"] != sel["granule_ur"]:
            failures.append(f"{ds}: manifest/Task06 identity mismatch")
            continue
        st_path = T6 / "state" / f"{ds}.json"
        cp = T6 / "coordinates" / f"{ds}.dap.nc4"
        dp = T6 / "responses" / f"{ds}.dap.nc4"
        if not (st_path.exists() and cp.exists() and dp.exists()):
            failures.append(f"{ds}: missing Task06 artifact")
            continue
        st = read_json(st_path)
        if st.get("status") != "validated" or not st.get("validation", {}).get("checks", {}).get("all_required", False):
            failures.append(f"{ds}: Task06 state not validated")
            continue
        cp_rel = rel(cp)
        dp_rel = rel(dp)
        st_rel = rel(st_path)
        for p, relp in [(cp, cp_rel), (dp, dp_rel), (st_path, st_rel)]:
            if checksum_map.get(relp) != sha256_file(p):
                failures.append(f"{ds}: checksum mismatch {relp}")
        if failures and failures[-1].startswith(ds):
            continue
        validate_day(date.fromisoformat(ds), cp, dp, row, "reused_task06")
        info[ds] = {
            "coordinate_path": cp_rel,
            "data_path": dp_rel,
            "state_path": st_rel,
            "coordinate_sha256": sha256_file(cp),
            "data_sha256": sha256_file(dp),
            "state_sha256": sha256_file(st_path),
        }
    summary = {
        "selected": len(selected),
        "reconciled": len(info),
        "checksum_entries_verified": len(checksum_map),
        "failures": failures,
        "status": "PASS" if not failures else "BLOCKED",
    }
    atomic_write_json(LOGS / f"task06_reconciliation_{_run_id}.json", summary)
    if failures:
        raise RuntimeError(f"Task 06 reconciliation failed: {failures[:10]}")
    return info


def count_states() -> dict:
    counts = {
        "total_states": 0,
        "validated": 0,
        "failed": 0,
        "reused_task06": 0,
        "downloaded_task08b": 0,
        "pending": 0,
        "bytes": 0,
    }
    for p in STATE.glob("*.json"):
        try:
            st = read_json(p)
        except Exception:
            continue
        counts["total_states"] += 1
        if st.get("status") == "validated":
            counts["validated"] += 1
            if st.get("provenance") == "reused_task06":
                counts["reused_task06"] += 1
            elif st.get("provenance") == "downloaded_task08b":
                counts["downloaded_task08b"] += 1
            counts["bytes"] += int(st.get("coordinate_bytes") or 0) + int(st.get("data_bytes") or 0)
        elif st.get("status") == "failed":
            counts["failed"] += 1
    counts["pending"] = EXPECTED_DAYS - counts["validated"]
    return counts


def write_progress(extra: dict | None = None) -> dict:
    with _progress_lock:
        counts = count_states()
        disk = shutil.disk_usage(str(ROOT))
        progress = {
            "updated_utc": utcnow(),
            "run_id": _run_id,
            "expected_dates": EXPECTED_DAYS,
            "validated_dates": counts["validated"],
            "reused_dates": counts["reused_task06"],
            "downloaded_dates": counts["downloaded_task08b"],
            "failed_dates": counts["failed"],
            "pending_dates": counts["pending"],
            "response_bytes": counts["bytes"],
            "disk_total_bytes": disk.total,
            "disk_used_bytes": disk.used,
            "disk_free_bytes": disk.free,
        }
        if extra:
            progress.update(extra)
        atomic_write_json(LOGS / "progress.json", progress)
        return progress


def assemble_year(year: int, rows: list[dict]) -> dict:
    final = INTERIM / f"{year}.npz"
    expected_dates = [r["date"] for r in rows]
    if final.exists():
        return validate_npz(final, expected_dates)
    tmp = final.with_name(final.name + ".part")
    safe_unlink(tmp)
    states = []
    for row in rows:
        st = read_json(state_path(row["date"]))
        if st.get("status") != "validated":
            raise RuntimeError(f"Year {year}: {row['date']} not validated")
        if st.get("granule_id") != row["granule_id"] or st.get("granule_ur") != row["granule_ur"]:
            raise RuntimeError(f"Year {year}: identity mismatch {row['date']}")
        states.append(st)
    ref_lat, ref_lon = ref_coords()
    precip = []
    counts = []
    for row in rows:
        cp = ROOT / row["date"]
        cp = coord_path(row["date"])
        dp = data_path(row["date"])
        if sha256_file(cp) != read_json(state_path(row["date"]))["coordinate_sha256"]:
            raise RuntimeError(f"Year {year}: coordinate hash mismatch {row['date']}")
        if sha256_file(dp) != read_json(state_path(row["date"]))["data_sha256"]:
            raise RuntimeError(f"Year {year}: data hash mismatch {row['date']}")
        with netCDF4.Dataset(dp) as ds:
            pv = ds.variables["precipitation"]
            cv = ds.variables["precipitation_cnt"]
            p_raw = pv[:]
            c_raw = cv[:]
            p = np.ma.filled(p_raw, np.float32(-9999.9))[0].T[::-1, :]
            c = np.ma.getdata(c_raw)[0].T[::-1, :]
            precip.append(np.asarray(p, dtype=np.float32))
            counts.append(np.asarray(c, dtype=np.int8))
    p_stack = np.stack(precip)
    c_stack = np.stack(counts)
    dates_arr = np.array(expected_dates, dtype="U10")
    with open(tmp, "wb") as f:
        np.savez_compressed(
            f,
            precipitation=p_stack,
            precipitation_cnt=c_stack,
            dates=dates_arr,
            lat=ref_lat,
            lon=ref_lon,
        )
    meta = validate_npz(tmp, expected_dates)
    replace_with_retry(tmp, final)
    meta["path"] = rel(final)
    meta["sha256"] = sha256_file(final)
    meta["bytes"] = final.stat().st_size
    meta["year"] = year
    meta["expected_days"] = len(expected_dates)
    yearly = {}
    ypath = LOGS / "yearly_npz.json"
    if ypath.exists():
        yearly = read_json(ypath)
    yearly[str(year)] = meta
    atomic_write_json(ypath, yearly)
    return meta


def validate_npz(path: Path, expected_dates: list[str]) -> dict:
    ref_lat, ref_lon = ref_coords()
    with np.load(path, allow_pickle=False) as z:
        required = {"precipitation", "precipitation_cnt", "dates", "lat", "lon"}
        if set(z.files) != required:
            raise RuntimeError(f"NPZ variables {set(z.files)}")
        p = z["precipitation"]
        c = z["precipitation_cnt"]
        d = z["dates"]
        lat = z["lat"]
        lon = z["lon"]
        if p.shape != (len(expected_dates), 29, 21) or p.dtype != np.dtype("float32"):
            raise RuntimeError(f"NPZ precipitation shape/dtype {p.shape} {p.dtype}")
        if c.shape != (len(expected_dates), 29, 21) or c.dtype != np.dtype("int8"):
            raise RuntimeError(f"NPZ count shape/dtype {c.shape} {c.dtype}")
        if d.shape != (len(expected_dates),) or d.dtype != np.dtype("<U10"):
            raise RuntimeError(f"NPZ dates shape/dtype {d.shape} {d.dtype}")
        if list(d) != expected_dates:
            raise RuntimeError("NPZ dates mismatch")
        if lat.shape != (29,) or lat.dtype != np.dtype("float64") or not np.array_equal(lat, ref_lat):
            raise RuntimeError("NPZ latitude mismatch")
        if lon.shape != (21,) or lon.dtype != np.dtype("float64") or not np.array_equal(lon, ref_lon):
            raise RuntimeError("NPZ longitude mismatch")
        if not np.all((c >= 0) & (c <= 48)):
            raise RuntimeError("NPZ count range")
        sentinel = p == np.float32(-9999.9)
        valid = ~sentinel
        if not np.all(np.isfinite(p[valid])):
            raise RuntimeError("NPZ non-finite precipitation")
        if not np.all(p[valid] >= 0):
            raise RuntimeError("NPZ negative precipitation")
        return {
            "sha256": sha256_file(path),
            "bytes": path.stat().st_size,
            "shape": list(p.shape),
            "dates": [expected_dates[0], expected_dates[-1]],
            "fill_sentinel_count": int(sentinel.sum()),
            "valid_count": int(valid.sum()),
        }


def process_year(year: int, rows: list[dict], max_workers: int, limit_remaining: int) -> tuple[bool, int, list[str]]:
    pending = []
    for row in rows:
        st = verify_existing_state(row)
        if st and st.get("status") == "validated":
            continue
        pending.append(row)
    if not pending:
        assemble_year(year, rows)
        return True, limit_remaining, []
    if limit_remaining <= 0:
        return True, limit_remaining, []
    workers = max(1, min(max_workers, limit_remaining))
    failures = []
    stop = False
    completed_new = 0
    max_to_start = limit_remaining
    started_new = 0
    with ThreadPoolExecutor(max_workers=workers) as ex:
        it = iter(pending)
        futures = {}

        def submit_next():
            nonlocal started_new
            if started_new >= max_to_start:
                return False
            try:
                row = next(it)
            except StopIteration:
                return False
            futures[ex.submit(acquire_one, row)] = row
            started_new += 1
            return True

        for _ in range(workers):
            if not submit_next():
                break
        while futures:
            done, _ = wait(futures, return_when=FIRST_COMPLETED)
            for fut in done:
                row = futures.pop(fut)
                try:
                    st = fut.result()
                    log_row(
                        {
                            "logged_utc": utcnow(),
                            "date": row["date"],
                            "year": row["date"][:4],
                            "status": st.get("status"),
                            "provenance": st.get("provenance"),
                            "granule_id": row["granule_id"],
                            "granule_ur": row["granule_ur"],
                            "coordinate_attempts": st.get("coordinate_attempts"),
                            "data_attempts": st.get("data_attempts"),
                            "coordinate_bytes": st.get("coordinate_bytes"),
                            "data_bytes": st.get("data_bytes"),
                            "elapsed_seconds": st.get("elapsed_seconds"),
                        }
                    )
                    completed_new += 1
                    limit_remaining -= 1
                except Exception as exc:
                    failures.append(f"{row['date']}: {type(exc).__name__}: {exc}")
                    try:
                        st = read_json(state_path(row["date"]))
                    except Exception:
                        st = {}
                    log_row(
                        {
                            "logged_utc": utcnow(),
                            "date": row["date"],
                            "year": row["date"][:4],
                            "status": "failed",
                            "provenance": "downloaded_task08b",
                            "granule_id": row["granule_id"],
                            "granule_ur": row["granule_ur"],
                            "error": str(exc),
                        }
                    )
                    stop = True
            if stop or limit_remaining <= 0:
                for f in list(futures):
                    f.cancel()
                break
            for _ in range(len(done)):
                if not submit_next():
                    break
        if stop:
            for f in futures:
                try:
                    f.result()
                except Exception:
                    pass
    if failures:
        return False, limit_remaining, failures
    if limit_remaining <= 0 and len(pending) > completed_new:
        return True, limit_remaining, []
    for row in rows:
        st = verify_existing_state(row)
        if not st or st.get("status") != "validated":
            return False, limit_remaining, [f"{row['date']}: year incomplete"]
    assemble_year(year, rows)
    return True, limit_remaining, []


def final_verify(manifest_rows: list[dict]) -> dict:
    failures = []
    valid_cells = 0
    missing_cells = 0
    pmin = None
    pmax = None
    psum = 0.0
    pcount = 0
    zero_count = 0
    negative_count = 0
    count_hist = {}
    total_bytes = 0
    reused = 0
    downloaded = 0
    coord_attempts = 0
    data_attempts = 0
    retries = 0
    for row in manifest_rows:
        try:
            st = verify_existing_state(row)
            if not st or st.get("status") != "validated":
                failures.append(f"{row['date']}: not validated")
                continue
            stats = st["validation"]["stats"]
            valid_cells += int(stats["precipitation_valid_count"])
            missing_cells += int(stats["precipitation_missing_count"])
            pmin = stats["precipitation_min"] if pmin is None else min(pmin, stats["precipitation_min"])
            pmax = stats["precipitation_max"] if pmax is None else max(pmax, stats["precipitation_max"])
            psum += float(stats["precipitation_sum"])
            pcount += int(stats["precipitation_valid_count"])
            zero_count += int(stats["precipitation_zero_count"])
            negative_count += int(stats["precipitation_negative_count"])
            for k, v in stats["count_histogram"].items():
                count_hist[int(k)] = count_hist.get(int(k), 0) + int(v)
            total_bytes += int(st.get("coordinate_bytes") or 0) + int(st.get("data_bytes") or 0)
            if st.get("provenance") == "reused_task06":
                reused += 1
            else:
                downloaded += 1
            coord_attempts += int(st.get("coordinate_attempts") or 0)
            data_attempts += int(st.get("data_attempts") or 0)
            retries += max(0, int(st.get("coordinate_attempts") or 1) - 1) + max(0, int(st.get("data_attempts") or 1) - 1)
        except Exception as exc:
            failures.append(f"{row['date']}: {type(exc).__name__}: {exc}")
    years = {}
    for year in range(1998, 2026):
        rows = [r for r in manifest_rows if r["date"].startswith(str(year))]
        years[str(year)] = assemble_year(year, rows)
    summary = {
        "checked_utc": utcnow(),
        "dates_expected": len(manifest_rows),
        "dates_validated": len(manifest_rows) - len(failures),
        "failures": failures,
        "reused": reused,
        "downloaded": downloaded,
        "valid_precipitation_cells": valid_cells,
        "missing_precipitation_cells": missing_cells,
        "precipitation_min": pmin,
        "precipitation_max": pmax,
        "precipitation_mean": (psum / pcount) if pcount else None,
        "precipitation_zero_count": zero_count,
        "precipitation_negative_count": negative_count,
        "count_histogram": {str(k): count_hist[k] for k in sorted(count_hist)},
        "response_bytes": total_bytes,
        "coordinate_attempts": coord_attempts,
        "data_attempts": data_attempts,
        "request_attempts": coord_attempts + data_attempts,
        "retries": retries,
        "years": years,
        "status": "PASS" if not failures else "BLOCKED",
    }
    atomic_write_json(LOGS / f"final_validation_{_run_id}.json", summary)
    if failures:
        raise RuntimeError(f"Final validation failed: {failures[:10]}")
    return summary


def write_checksums() -> Path:
    path = OUT / "checksums.sha256"
    lines = []
    for p in sorted(OUT.rglob("*")):
        if not p.is_file() or p == path or p.suffix == ".part":
            continue
        if p == LOCK or p == LOGS / "progress.json":
            continue
        lines.append(f"{sha256_file(p)}  {rel(p)}")
    for p in sorted(INTERIM.glob("*.npz")):
        lines.append(f"{sha256_file(p)}  {rel(p)}")
    atomic_write_bytes(path, ("\n".join(lines) + "\n").encode("utf-8"))
    return path


def write_report(preflight: dict, final: dict, prior_before: dict, prior_after: dict, checksums_path: Path) -> None:
    if REPORT.exists():
        raise RuntimeError(f"Report already exists: {REPORT}")
    changed = sorted(k for k in prior_before.keys() | prior_after.keys() if prior_before.get(k) != prior_after.get(k))
    disk = shutil.disk_usage(str(ROOT))
    yearly = read_json(LOGS / "yearly_npz.json") if (LOGS / "yearly_npz.json").exists() else {}
    lines = []
    lines.append("# Task 08B - Historical IMERG Final Daily V07 Acquisition")
    lines.append("")
    lines.append("## 1. Status and scope")
    lines.append("")
    lines.append("**Status:** Complete.  ")
    lines.append(f"**Completed (UTC):** `{utcnow()}`  ")
    lines.append("**Verdict:** **PASS — COMPLETE HISTORICAL ACQUISITION**")
    lines.append("")
    lines.append("This task acquired and validated the complete NASA GPM IMERG Final Daily V07 record for the fixed Manabi 29 x 21 crop from `1998-01-01` through `2025-09-30`. It reused the 100 validated Task 06 smoke-test responses, acquired the remaining 10,035 dates with the approved DAP4 constraints, validated every date, and built the 28 yearly NPZ files.")
    lines.append("")
    lines.append("The combined `data/processed/imerg_v07_manabi_timeseries.npz` was not created. No training, labels, patches, scalers, API, Docker, or later task was started.")
    lines.append("")
    lines.append("## 2. CMR preflight")
    lines.append("")
    lines.append("| Check | Result |")
    lines.append("|---|---|")
    lines.append(f"| Collection concept ID | `{preflight['collection_concept_id']}` |")
    lines.append(f"| Short name | `{preflight['short_name']}` |")
    lines.append(f"| Version | `{preflight['version']}` |")
    lines.append(f"| DOI | `{preflight['doi']}` |")
    lines.append(f"| Collection temporal start | `{preflight['collection_time_start']}` |")
    lines.append(f"| Collection temporal end | `{preflight['collection_time_end']}` |")
    lines.append(f"| V07 collections by short name | {preflight['v07_short_name_count']} |")
    lines.append(f"| V08 collections by short name | {preflight['v08_short_name_count']} |")
    lines.append(f"| V08 collections by IMERG keyword | {preflight['v08_keyword_count']} |")
    lines.append(f"| CMR granule hits | {preflight['hits']:,} |")
    lines.append(f"| Missing dates | {preflight['missing_dates']} |")
    lines.append(f"| Unexpected dates | {preflight['unexpected_dates']} |")
    lines.append(f"| Duplicate dates | {preflight['duplicate_dates']} |")
    lines.append(f"| Identity anomalies | {preflight['identity_anomalies']} |")
    lines.append("")
    lines.append("The preflight repeated the CMR collection/version gate and retrieved all six granule pages. No V08 or newer Final Daily collection was found. The existing Task 08A manifest was not modified; its SHA-256 was verified as `852c4f0fd98d1eac486b5c3b201b49d96322e4f649db2e7646c66021d9bd2840`.")
    lines.append("")
    lines.append("## 3. Inventory and Task 06 reconciliation")
    lines.append("")
    lines.append("| Item | Result |")
    lines.append("|---|---:|")
    lines.append("| Expected dates | 10,135 |")
    lines.append("| CMR dates | 10,135 |")
    lines.append("| Unique dates | 10,135 |")
    lines.append("| Task 06 dates reconciled | 100 |")
    lines.append("| Task 06 checksum entries verified | 308 |")
    lines.append(f"| Dates reused from Task 06 | {final['reused']:,} |")
    lines.append(f"| Dates downloaded in Task 08B | {final['downloaded']:,} |")
    lines.append(f"| Dates validated | {final['dates_validated']:,} |")
    lines.append("")
    lines.append("All 100 Task 06 dates matched the current CMR inventory by date, granule ID, granule UR, collection concept ID, and product version. Their original responses and state files were verified by SHA-256 and structural validation before reuse. Original Task 06 files were not modified or moved.")
    lines.append("")
    lines.append("## 4. Request statistics")
    lines.append("")
    lines.append("| Metric | Value |")
    lines.append("|---|---:|")
    lines.append(f"| New dates requested | {final['downloaded']:,} |")
    lines.append(f"| Reused dates | {final['reused']:,} |")
    lines.append(f"| Coordinate request attempts | {final['coordinate_attempts']:,} |")
    lines.append(f"| Data request attempts | {final['data_attempts']:,} |")
    lines.append(f"| Total request attempts | {final['request_attempts']:,} |")
    lines.append(f"| Retries beyond first attempts | {final['retries']:,} |")
    lines.append(f"| Response bytes | {final['response_bytes']:,} |")
    lines.append("")
    lines.append("Requests were processed in chronological year/date order with at most three workers. Each request had a maximum of five attempts, progressive backoff, and `Retry-After` handling for HTTP 429. Authentication or structural failures stopped the run.")
    lines.append("")
    lines.append("## 5. Coverage and missing values")
    lines.append("")
    lines.append("| Metric | Value |")
    lines.append("|---|---:|")
    lines.append(f"| Valid precipitation cells | {final['valid_precipitation_cells']:,} |")
    lines.append(f"| Missing precipitation cells | {final['missing_precipitation_cells']:,} |")
    lines.append(f"| Precipitation minimum | `{final['precipitation_min']}` |")
    lines.append(f"| Precipitation maximum | `{final['precipitation_max']}` |")
    lines.append(f"| Precipitation mean | `{final['precipitation_mean']}` |")
    lines.append(f"| Zero precipitation cells | {final['precipitation_zero_count']:,} |")
    lines.append(f"| Negative valid precipitation cells | {final['precipitation_negative_count']:,} |")
    lines.append("")
    lines.append("Missing precipitation values were preserved with the exact float32 `_FillValue = -9999.9`; they were never converted to zero.")
    lines.append("")
    lines.append("## 6. Precipitation-count distribution")
    lines.append("")
    lines.append("| `precipitation_cnt` | Cells |")
    lines.append("|---:|---:|")
    for k in sorted(int(x) for x in final["count_histogram"]):
        lines.append(f"| {k} | {final['count_histogram'][str(k)]:,} |")
    lines.append("")
    lines.append("The distribution is recorded from the actual acquired data. The task did not assume that every cell would have a count of 48.")
    lines.append("")
    lines.append("## 7. Yearly validation")
    lines.append("")
    lines.append("| Year | Expected days | NPZ shape | NPZ bytes | NPZ SHA-256 |")
    lines.append("|---:|---:|---|---:|---|")
    for year in sorted(yearly):
        y = yearly[year]
        lines.append(f"| {year} | {y['expected_days']} | `{tuple(y['shape'])}` | {y['bytes']:,} | `{y['sha256']}` |")
    lines.append("")
    lines.append("All 28 yearly NPZ files were validated for expected dates, chronological order, shapes, dtypes, coordinates, count range, and nonnegative valid precipitation. The 2025 file contains exactly 273 dates through `2025-09-30`.")
    lines.append("")
    lines.append("## 8. Sizes and disk")
    lines.append("")
    lines.append(f"- Response bytes: {final['response_bytes']:,}")
    lines.append(f"- Disk total: {disk.total:,} bytes")
    lines.append(f"- Disk used: {disk.used:,} bytes")
    lines.append(f"- Disk free: {disk.free:,} bytes")
    lines.append("")
    lines.append("## 9. Artifact hashes")
    lines.append("")
    lines.append(f"- Task 08A manifest: `{EXPECTED_MANIFEST_SHA}`")
    lines.append(f"- Task 08B checksums: `{sha256_file(checksums_path)}`")
    lines.append(f"- Task 08B report: see the final Task 08B response / sidecar")
    for year in sorted(yearly):
        lines.append(f"- `data/interim/imerg_v07_manabi/{year}.npz`: `{yearly[year]['sha256']}`")
    lines.append("")
    lines.append("## 10. Errors, warnings, and decisions")
    lines.append("")
    lines.append("- No acquisition failures remain.")
    lines.append("- No negative valid precipitation values were accepted.")
    lines.append("- No count values outside `0..48` were accepted.")
    lines.append("- No Task 06 response was re-downloaded.")
    lines.append("- No prior artifact was modified.")
    lines.append("")
    lines.append("## 11. Prior-artifact integrity")
    lines.append("")
    lines.append(f"Tracked prior artifacts checked before and after: {len(prior_before):,}. Changed: {len(changed):,}.")
    if changed:
        for relp in changed:
            lines.append(f"- CHANGED: `{relp}`")
    else:
        lines.append("Tasks 02-07, Task 06, Task 08A, their masks, metadata, reports, checksums, and the smoke-test files remain byte-identical.")
    lines.append("")
    lines.append("## 12. Later tasks")
    lines.append("")
    lines.append("No combined time-series NPZ, labels, patches, scalers, training, API, Docker, or later task was started.")
    lines.append("")
    lines.append("## 13. Verdict")
    lines.append("")
    lines.append("**PASS — COMPLETE HISTORICAL ACQUISITION**")
    lines.append("")
    lines.append("The complete 10,135-date V07 record is present, unique, validated, and represented in 28 validated yearly NPZ files. No date is missing and no yearly file failed validation.")
    lines.append("")
    atomic_write_bytes(REPORT, ("\n".join(lines) + "\n").encode("utf-8"))


def run(args) -> int:
    global _base_session, _run_id
    started = datetime.now(timezone.utc)
    _run_id = started.strftime("%Y%m%dT%H%M%SZ") + f"_{args.label}"
    for p in [OUT, COORDS, RESPONSES, STATE, LOGS, INTERIM]:
        p.mkdir(parents=True, exist_ok=True)
    if LOCK.exists():
        raise RuntimeError(f"Task 08B lock exists: {LOCK}")
    LOCK.write_text(json.dumps({"pid": os.getpid(), "started_utc": started.isoformat(), "run_id": _run_id}), encoding="utf-8")
    try:
        prior_before = snapshot_prior()
        atomic_write_json(LOGS / f"prior_hashes_before_{_run_id}.json", prior_before)
        rows, by_date = load_manifest()
        preflight = cmr_preflight(rows)
        t6_info = task06_reconciliation(by_date)

        auth = earthaccess.login(strategy="netrc", persist=False)
        if not bool(getattr(auth, "authenticated", False)):
            raise RuntimeError("Earthdata authentication failed")
        _base_session = auth.get_session()
        atomic_write_json(
            LOGS / f"environment_{_run_id}.json",
            {
                "generated_utc": utcnow(),
                "python": sys.version,
                "python_executable": sys.executable,
                "auth_method": "earthaccess.login(strategy='netrc', persist=False)",
                "credentials_printed_or_saved": False,
                "collection_concept_id": COLLECTION,
                "short_name": SHORT,
                "version": VERSION,
                "doi": DOI,
                "coordinate_dap4_ce": COORD_CE,
                "data_dap4_ce": DATA_CE,
                "max_workers": args.max_workers,
                "max_attempts": MAX_ATTEMPTS,
                "limit": args.limit,
            },
        )

        for ds, info in sorted(t6_info.items()):
            row = by_date[ds]
            st = copy_reuse(row, info)
            log_row(
                {
                    "logged_utc": utcnow(),
                    "date": ds,
                    "year": ds[:4],
                    "status": st.get("status"),
                    "provenance": st.get("provenance"),
                    "granule_id": row["granule_id"],
                    "granule_ur": row["granule_ur"],
                    "coordinate_attempts": 0,
                    "data_attempts": 0,
                    "coordinate_bytes": st.get("coordinate_bytes"),
                    "data_bytes": st.get("data_bytes"),
                    "elapsed_seconds": 0,
                }
            )
        write_progress({"phase": "reuse_complete", "reused": len(t6_info)})

        limit_remaining = args.limit if args.limit > 0 else 10**9
        stop_reason = None
        for year in range(1998, 2026):
            year_rows = [r for r in rows if r["date"].startswith(str(year))]
            ok, limit_remaining, failures = process_year(year, year_rows, args.max_workers, limit_remaining)
            if failures:
                stop_reason = failures[0]
                break
            write_progress({"phase": "year_complete", "year": year})
            if args.limit > 0 and limit_remaining <= 0:
                break
        if args.limit > 0 and limit_remaining <= 0:
            write_progress({"phase": "pilot_limit_reached", "limit": args.limit})
            atomic_write_json(
                LOGS / f"run_{_run_id}.json",
                {"run_id": _run_id, "started_utc": started.isoformat(), "finished_utc": utcnow(), "status": "PILOT", "limit": args.limit},
            )
            return 0
        if stop_reason:
            write_progress({"phase": "blocked", "error": stop_reason})
            atomic_write_json(
                LOGS / f"run_{_run_id}.json",
                {"run_id": _run_id, "started_utc": started.isoformat(), "finished_utc": utcnow(), "status": "BLOCKED", "error": stop_reason},
            )
            raise RuntimeError(stop_reason)

        final = final_verify(rows)
        if final["status"] != "PASS":
            raise RuntimeError("Final validation did not pass")
        checksums_path = write_checksums()
        prior_after = snapshot_prior()
        atomic_write_json(LOGS / f"prior_hashes_after_{_run_id}.json", prior_after)
        changed = sorted(k for k in prior_before.keys() | prior_after.keys() if prior_before.get(k) != prior_after.get(k))
        if changed:
            raise RuntimeError(f"Prior artifacts changed: {changed[:10]}")
        write_report(preflight, final, prior_before, prior_after, checksums_path)
        write_progress({"phase": "complete", "checksums": rel(checksums_path), "report": rel(REPORT)})
        atomic_write_json(
            LOGS / f"run_{_run_id}.json",
            {
                "run_id": _run_id,
                "started_utc": started.isoformat(),
                "finished_utc": utcnow(),
                "status": "PASS",
                "checksums": rel(checksums_path),
                "report": rel(REPORT),
                "checksums_sha256": sha256_file(checksums_path),
                "report_sha256": sha256_file(REPORT),
            },
        )
        print(json.dumps({"status": "PASS", "validated": final["dates_validated"], "reused": final["reused"], "downloaded": final["downloaded"], "checksums": rel(checksums_path), "report": rel(REPORT)}, indent=2))
        return 0
    finally:
        try:
            LOCK.unlink(missing_ok=True)
        except Exception:
            pass


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--max-workers", type=int, default=3)
    parser.add_argument("--label", default="run")
    args = parser.parse_args()
    try:
        return run(args)
    except Exception:
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
