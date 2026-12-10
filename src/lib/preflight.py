import csv
import hashlib
import io
import json
import re
import shutil
import statistics
import time
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import netCDF4
import numpy as np
import requests

from src.lib.settings import (
    COORDINATES_PATH,
    DATA_ROOT,
    GEOGRAPHIC_MASKS_DIR,
    GEO_ROOT,
    MANIFEST_PATH,
    REPO_ROOT,
    REPORT_ROOT,
    TARGET_DOMAIN_DIR,
)

ROOT = REPO_ROOT
CMR = "https://cmr.earthdata.nasa.gov/search"
COLLECTION = "C2723754864-GES_DISC"
SHORT = "GPM_3IMERGDF"
VERSION = "07"
START = date(1998, 1, 1)
END = date(2025, 9, 30)
T6 = DATA_ROOT / "task_06_smoke_test"
MANIFEST = MANIFEST_PATH
TMP_INVENTORY = REPORT_ROOT / "task08a_inventory.json"
TMP_SUMMARY = REPORT_ROOT / "task08a_summary.json"

PRIOR = [
    COORDINATES_PATH,
    TARGET_DOMAIN_DIR / "polygon_target_mask.npz",
    TARGET_DOMAIN_DIR / "target_cell_inventory.csv",
    TARGET_DOMAIN_DIR / "target_mask_metadata.json",
    GEOGRAPHIC_MASKS_DIR / "land_mask.npz",
    GEOGRAPHIC_MASKS_DIR / "geographic_target_mask.npz",
    GEOGRAPHIC_MASKS_DIR / "land_mask_sensitivity.npz",
    GEOGRAPHIC_MASKS_DIR / "geographic_mask_metadata.json",
    GEOGRAPHIC_MASKS_DIR / "checksums.sha256",
    REPO_ROOT / "reports" / "task_07_geographic_masks_validation.md",
    REPO_ROOT / "reports" / "task_07_1_confusion_table_audit.md",
    REPO_ROOT / "reports" / "task_07_2_metadata_correction_and_closure.md",
    REPO_ROOT / "reports" / "task_06_100_date_smoke_test.md",
]


def snapshot_prior() -> dict[str, str]:
    return {str(path): sha(path) for path in PRIOR if path.exists()}


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def parse_dt(text):
    return datetime.fromisoformat(text.replace("Z", "+00:00"))


def get_json(session, url, params, retries=5):
    last = None
    for attempt in range(1, retries + 1):
        try:
            r = session.get(url, params=params, timeout=120)
            if r.status_code == 200:
                return r.json()
            last = f"HTTP {r.status_code}: {r.text[:300]}"
        except Exception as exc:
            last = repr(exc)
        time.sleep(min(2 ** (attempt - 1), 20))
    raise RuntimeError(f"CMR query failed: {url} {params}: {last}")


def check_coord(path, date_str, ref_lat, ref_lon):
    with netCDF4.Dataset(path) as ds:
        names = set(ds.variables)
        assert names == {"lat", "lon", "time"}, names
        lat = np.asarray(ds.variables["lat"][:], dtype=np.float64)
        lon = np.asarray(ds.variables["lon"][:], dtype=np.float64)
        time_var = ds.variables["time"]
        t = np.asarray(time_var[:], dtype=np.float64)
        assert lat.shape == (29,) and lon.shape == (21,) and t.shape == (1,)
        assert ds.variables["lat"].dtype == np.dtype("float64")
        assert ds.variables["lon"].dtype == np.dtype("float32")
        assert ds.variables["time"].dtype == np.dtype("float64")
        assert np.array_equal(lat, ref_lat)
        assert np.allclose(lon, ref_lon, rtol=0, atol=1e-12)
        assert np.all(np.diff(lat) > 0) and np.all(np.diff(lon) > 0)
        decoded = netCDF4.num2date(
            t[0],
            time_var.units,
            getattr(time_var, "calendar", "standard"),
            only_use_cftime_datetimes=False,
        )
        assert decoded.date().isoformat() == date_str, (decoded, date_str)


def check_data(path):
    with netCDF4.Dataset(path) as ds:
        names = set(ds.variables)
        assert names == {"precipitation", "precipitation_cnt"}, names
        pv = ds.variables["precipitation"]
        cv = ds.variables["precipitation_cnt"]
        p = pv[:]
        c = cv[:]
        assert p.shape == (1, 21, 29) and c.shape == (1, 21, 29)
        assert p.dtype == np.dtype("float32") and c.dtype == np.dtype("int8")
        fill = np.float32(pv._FillValue)
        assert fill == np.float32(-9999.9)
        assert not np.ma.is_masked(c)
        c = np.asarray(c)
        cmin = int(c.min())
        cmax = int(c.max())
        assert 0 <= cmin <= cmax <= 48, (cmin, cmax)
        p = np.ma.filled(p, fill) if np.ma.isMaskedArray(p) else np.asarray(p)
        valid = p != fill
        assert np.all(np.isfinite(p[valid]))
        assert np.all(p[valid] >= 0)
        p2 = np.asarray(p[0], dtype=np.float32).T[::-1]
        c2 = np.asarray(c[0], dtype=np.int8).T[::-1]
        assert p2.shape == (29, 21) and c2.shape == (29, 21)
        return {
            "precipitation_valid_count": int(valid.sum()),
            "precipitation_missing_count": int((~valid).sum()),
            "precipitation_min": float(p[valid].min()) if valid.any() else None,
            "precipitation_max": float(p[valid].max()) if valid.any() else None,
            "count_min": cmin,
            "count_max": cmax,
        }


def main():
    started = datetime.now(timezone.utc)
    prior_before = snapshot_prior()
    session = requests.Session()
    session.headers.update({"User-Agent": "manabi-flood-prediction-task08a-preflight/1.0"})

    collection_params = {"concept_id": COLLECTION}
    collection = get_json(session, CMR + "/collections.umm_json", collection_params)
    assert collection["hits"] == 1
    cmeta = collection["items"][0]["meta"]
    cumm = collection["items"][0]["umm"]
    assert cmeta["concept-id"] == COLLECTION
    assert cumm["ShortName"] == SHORT and cumm["Version"] == VERSION
    doi = (cumm.get("DOI") or {}).get("DOI")
    temporal = cumm["TemporalExtents"][0]["RangeDateTimes"][0]
    collection_time_start = temporal["BeginningDateTime"]
    collection_time_end = temporal["EndingDateTime"]

    v07_short = get_json(
        session,
        CMR + "/collections.json",
        {"short_name": SHORT, "page_size": 100},
    )["feed"].get("entry", [])
    v08_short = get_json(
        session,
        CMR + "/collections.json",
        {"short_name": SHORT, "version": "08", "page_size": 100},
    )["feed"].get("entry", [])
    v08_keyword = get_json(
        session,
        CMR + "/collections.json",
        {"keyword": "IMERG", "version": "08", "page_size": 100},
    )["feed"].get("entry", [])

    granule_params_base = {
        "collection_concept_id": COLLECTION,
        "page_size": 2000,
    }
    all_items = []
    pages = []
    page = 1
    hits = None
    while True:
        params = dict(granule_params_base, page_num=page)
        j = get_json(session, CMR + "/granules.umm_json", params)
        if hits is None:
            hits = j["hits"]
        pages.append({"page_num": page, "items": len(j["items"]), "hits": j["hits"]})
        all_items.extend(j["items"])
        if len(all_items) >= hits or not j["items"]:
            break
        page += 1
    assert hits == 10135, hits
    assert len(all_items) == hits, (len(all_items), hits)

    expected_dates = []
    d = START
    while d <= END:
        expected_dates.append(d.isoformat())
        d += timedelta(days=1)
    expected_set = set(expected_dates)
    assert len(expected_dates) == 10135

    records = []
    for item in all_items:
        meta = item["meta"]
        umm = item["umm"]
        ref = umm.get("CollectionReference", {})
        temp = umm["TemporalExtent"]["RangeDateTime"]
        ts = parse_dt(temp["BeginningDateTime"])
        te = parse_dt(temp["EndingDateTime"])
        urls = umm.get("RelatedUrls", [])
        opendap = next((u.get("URL") for u in urls if u.get("Subtype") == "OPENDAP DATA"), None)
        data_url = next(
            (u.get("URL") for u in urls if u.get("Type") == "GET DATA" and u.get("URL", "").startswith("https://data.gesdisc")),
            None,
        )
        s3_url = next((u.get("URL") for u in urls if u.get("Type") == "GET DATA VIA DIRECT ACCESS"), None)
        prod_id = None
        for ident in umm.get("DataGranule", {}).get("Identifiers", []):
            if ident.get("IdentifierType") == "ProducerGranuleId":
                prod_id = ident.get("Identifier")
                break
        size_mb = None
        adi = umm.get("DataGranule", {}).get("ArchiveAndDistributionInformation", [])
        if adi:
            size_mb = adi[0].get("Size")
        records.append(
            {
                "date": ts.date().isoformat(),
                "granule_concept_id": meta["concept-id"],
                "granule_ur": umm["GranuleUR"],
                "producer_granule_id": prod_id,
                "collection_concept_id": meta.get("collection-concept-id"),
                "collection_short_name": ref.get("ShortName"),
                "collection_version": ref.get("Version"),
                "temporal_start": temp["BeginningDateTime"],
                "temporal_end": temp["EndingDateTime"],
                "start_date": ts.date().isoformat(),
                "end_date": te.date().isoformat(),
                "opendap_url": opendap,
                "data_url": data_url,
                "s3_url": s3_url,
                "full_granule_size_mb": size_mb,
                "production_datetime": umm.get("DataGranule", {}).get("ProductionDateTime"),
                "provider_id": meta.get("provider-id"),
                "revision_date": meta.get("revision-date"),
                "cmr_page": None,
            }
        )

    # Assign page provenance without relying on CMR order.
    page = 1
    offset = 0
    for p in pages:
        for i in range(p["items"]):
            records[offset + i]["cmr_page"] = p["page_num"]
        offset += p["items"]

    by_date = {}
    for rec in records:
        by_date.setdefault(rec["date"], []).append(rec)
    actual_dates = set(by_date)
    missing_dates = sorted(expected_set - actual_dates)
    unexpected_dates = sorted(actual_dates - expected_set)
    duplicate_dates = {d: v for d, v in by_date.items() if len(v) > 1}
    unique_ids = len({r["granule_concept_id"] for r in records})
    unique_urs = len({r["granule_ur"] for r in records})
    assert unique_ids == len(records), unique_ids
    assert unique_urs == len(records), unique_urs

    version_anomalies = []
    ur_pattern = re.compile(r"^GPM_3IMERGDF\.07:3B-DAY\.MS\.MRG\.3IMERG\.(\d{8})-S000000-E235959\.V07B\.nc4$")
    for rec in records:
        problems = []
        if rec["collection_concept_id"] != COLLECTION:
            problems.append("collection_concept_id")
        if rec["collection_short_name"] != SHORT:
            problems.append("collection_short_name")
        if rec["collection_version"] != VERSION:
            problems.append("collection_version")
        if rec["provider_id"] != "GES_DISC":
            problems.append("provider_id")
        if rec["start_date"] != rec["end_date"]:
            problems.append("temporal_start_end_date")
        m = ur_pattern.match(rec["granule_ur"])
        if not m:
            problems.append("granule_ur_pattern")
        elif m.group(1) != rec["date"].replace("-", ""):
            problems.append("granule_ur_date")
        if problems:
            version_anomalies.append({"date": rec["date"], "granule_ur": rec["granule_ur"], "problems": problems})

    coverage_start = min(r["temporal_start"] for r in records)
    coverage_end = max(r["temporal_end"] for r in records)
    gap_dates = missing_dates

    # Task 06 reconciliation.
    selected_rows = list(csv.DictReader((T6 / "selected_dates.csv").open(encoding="utf-8")))
    download_rows = list(csv.DictReader((T6 / "download_log.csv").open(encoding="utf-8")))
    selected_by_date = {r["date"]: r for r in selected_rows}
    download_by_date = {r["date"]: r for r in download_rows}
    state_files = sorted((T6 / "state").glob("*.json"))
    states = {p.stem: json.loads(p.read_text(encoding="utf-8")) for p in state_files}
    assert len(selected_rows) == 100 and len(selected_by_date) == 100
    assert len(download_rows) == 100 and len(download_by_date) == 100
    assert len(states) == 100

    # Verify every Task 06 checksum entry.
    checksum_lines = (T6 / "checksums.sha256").read_text(encoding="utf-8").splitlines()
    checksum_entries = []
    for line in checksum_lines:
        if not line.strip():
            continue
        h, rel = line.split("  ", 1)
        actual = sha(ROOT / rel)
        assert actual == h, (rel, actual, h)
        checksum_entries.append(rel)

    ref_coords = np.load(COORDINATES_PATH, allow_pickle=False)
    ref_lat = np.asarray(ref_coords["lat"], dtype=np.float64)
    ref_lon = np.asarray(ref_coords["lon"], dtype=np.float64)

    t6_results = {}
    t6_failures = []
    t6_missing_files = []
    t6_valid_count = 0
    t6_valid_precip = 0
    t6_missing_precip = 0
    t6_precip_min = None
    t6_precip_max = None
    t6_count_min = None
    t6_count_max = None
    for date_str in sorted(selected_by_date):
        row = selected_by_date[date_str]
        failures = []
        if date_str not in expected_set:
            failures.append("date_not_in_calendar")
        inv = by_date.get(date_str, [])
        if len(inv) != 1:
            failures.append(f"inventory_count_{len(inv)}")
            inv_rec = inv[0] if inv else None
        else:
            inv_rec = inv[0]
        if inv_rec:
            if inv_rec["granule_concept_id"] != row["granule_concept_id"]:
                failures.append("granule_id_mismatch")
            if inv_rec["granule_ur"] != row["granule_ur"]:
                failures.append("granule_ur_mismatch")
            if inv_rec["collection_concept_id"] != row["collection_concept_id"]:
                failures.append("collection_id_mismatch")
            if inv_rec["collection_version"] != row["product_version"]:
                failures.append("product_version_mismatch")
        dl = download_by_date.get(date_str)
        st = states.get(date_str)
        if dl is None:
            failures.append("missing_download_log")
        else:
            if dl["status"] != "validated" or dl["all_required_checks"] != "True":
                failures.append("download_log_not_validated")
            if dl["granule_concept_id"] != row["granule_concept_id"] or dl["granule_ur"] != row["granule_ur"]:
                failures.append("download_log_id_mismatch")
            if dl["coordinate_http_status"] != "200" or dl["data_http_status"] != "200":
                failures.append("http_status")
        if st is None:
            failures.append("missing_state")
        else:
            if st.get("status") != "validated":
                failures.append("state_not_validated")
            if st.get("granule_concept_id") != row["granule_concept_id"] or st.get("granule_ur") != row["granule_ur"]:
                failures.append("state_id_mismatch")
            if not st.get("validation", {}).get("checks", {}).get("all_required", False):
                failures.append("state_checks_failed")
        coord_path = T6 / "coordinates" / f"{date_str}.dap.nc4"
        data_path = T6 / "responses" / f"{date_str}.dap.nc4"
        for p in [coord_path, data_path]:
            if not p.exists():
                t6_missing_files.append(str(p))
                failures.append("missing_response_file")
        if coord_path.exists() and data_path.exists():
            try:
                check_coord(coord_path, date_str, ref_lat, ref_lon)
                stats = check_data(data_path)
                t6_valid_count += 1
                t6_valid_precip += stats["precipitation_valid_count"]
                t6_missing_precip += stats["precipitation_missing_count"]
                t6_precip_min = stats["precipitation_min"] if t6_precip_min is None else min(t6_precip_min, stats["precipitation_min"])
                t6_precip_max = stats["precipitation_max"] if t6_precip_max is None else max(t6_precip_max, stats["precipitation_max"])
                t6_count_min = stats["count_min"] if t6_count_min is None else min(t6_count_min, stats["count_min"])
                t6_count_max = stats["count_max"] if t6_count_max is None else max(t6_count_max, stats["count_max"])
            except Exception as exc:
                failures.append(f"structural_invalid:{exc}")
        t6_results[date_str] = {
            "status": "validated_match" if not failures else "validated_mismatch",
            "failures": failures,
            "granule_concept_id": row["granule_concept_id"],
            "granule_ur": row["granule_ur"],
        }
        if failures:
            t6_failures.append({"date": date_str, "failures": failures})

    # Storage statistics from Task 06.
    coord_bytes = [int(r["coordinate_bytes"]) for r in download_rows]
    data_bytes = [int(r["data_bytes"]) for r in download_rows]
    total_bytes = [a + b for a, b in zip(coord_bytes, data_bytes)]
    mean_total = statistics.mean(total_bytes)
    median_total = statistics.median(total_bytes)
    raw_total_mean = mean_total * len(expected_dates)
    raw_total_median = median_total * len(expected_dates)
    raw_total_min = min(total_bytes) * len(expected_dates)
    raw_total_max = max(total_bytes) * len(expected_dates)

    # In-memory NPZ compression estimate from the 100 validated Task 06 dates.
    precip_stack = []
    count_stack = []
    for date_str in sorted(selected_by_date):
        data_path = T6 / "responses" / f"{date_str}.dap.nc4"
        with netCDF4.Dataset(data_path) as ds:
            pv = ds.variables["precipitation"]
            cv = ds.variables["precipitation_cnt"]
            p = pv[:]
            c = cv[:]
            fill = np.float32(pv._FillValue)
            p = np.ma.filled(p, fill) if np.ma.isMaskedArray(p) else np.asarray(p)
            precip_stack.append(np.asarray(p[0], dtype=np.float32).T[::-1])
            count_stack.append(np.asarray(c[0], dtype=np.int8).T[::-1])
    precip_stack = np.stack(precip_stack)
    count_stack = np.stack(count_stack)
    dates_arr = np.array(sorted(selected_by_date), dtype="U10")
    npz_compressed = io.BytesIO()
    np.savez_compressed(
        npz_compressed,
        precipitation=precip_stack,
        precipitation_cnt=count_stack,
        dates=dates_arr,
        lat=ref_lat,
        lon=ref_lon,
    )
    npz_plain = io.BytesIO()
    np.savez(
        npz_plain,
        precipitation=precip_stack,
        precipitation_cnt=count_stack,
        dates=dates_arr,
        lat=ref_lat,
        lon=ref_lon,
    )
    compressed_bytes = len(npz_compressed.getvalue())
    plain_bytes = len(npz_plain.getvalue())
    per_day_compressed = compressed_bytes / 100.0
    per_day_plain = plain_bytes / 100.0
    yearly_compressed_365 = per_day_compressed * 365
    yearly_plain_365 = per_day_plain * 365
    total_production_compressed = per_day_compressed * len(expected_dates)
    total_production_plain = per_day_plain * len(expected_dates)

    disk = shutil.disk_usage(str(ROOT))

    # Build the date-based planning manifest.
    manifest_rows = []
    for date_str in expected_dates:
        inv = by_date.get(date_str, [])
        if len(inv) == 1:
            rec = inv[0]
            inv_status = "present"
        elif len(inv) == 0:
            rec = None
            inv_status = "missing"
        else:
            rec = sorted(inv, key=lambda r: (r["granule_ur"], r["granule_concept_id"]))[0]
            inv_status = "duplicate"
        t6 = t6_results.get(date_str)
        if t6 is None:
            t6_status = "not_in_smoke_test"
            action = "acquire_dap4" if rec else "blocked_missing_granule"
        elif t6["status"] == "validated_match":
            t6_status = "validated_match"
            action = "reuse_validated_smoke_test_response"
        else:
            t6_status = t6["status"]
            action = "acquire_dap4" if rec else "blocked_missing_granule"
        manifest_rows.append(
            {
                "date": date_str,
                "granule_id": rec["granule_concept_id"] if rec else "",
                "granule_ur": rec["granule_ur"] if rec else "",
                "collection_concept_id": rec["collection_concept_id"] if rec else COLLECTION,
                "product_version": rec["collection_version"] if rec else VERSION,
                "cMR_inventory_status": inv_status,
                "task06_smoke_test_status": t6_status,
                "planned_production_action": action,
                "inventory_granule_count": len(inv),
                "cmr_temporal_start": rec["temporal_start"] if rec else "",
                "cmr_temporal_end": rec["temporal_end"] if rec else "",
                "opendap_url": rec["opendap_url"] if rec else "",
                "task06_granule_id": t6["granule_concept_id"] if t6 else "",
                "task06_granule_ur": t6["granule_ur"] if t6 else "",
                "notes": "",
            }
        )
    MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    with MANIFEST.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(manifest_rows[0].keys()), lineterminator="\n")
        writer.writeheader()
        writer.writerows(manifest_rows)

    prior_after = snapshot_prior()
    prior_unchanged = prior_before == prior_after

    summary = {
        "started_utc": started.isoformat(),
        "finished_utc": datetime.now(timezone.utc).isoformat(),
        "cmr": CMR,
        "collection_concept_id": COLLECTION,
        "collection_query_params": collection_params,
        "collection_short_name": cumm["ShortName"],
        "collection_version": cumm["Version"],
        "collection_entry_title": cumm["EntryTitle"],
        "collection_doi": doi,
        "collection_time_start": collection_time_start,
        "collection_time_end": collection_time_end,
        "version_gate": {
            "v07_short_name_count": len(v07_short),
            "v07_short_name_ids": [e.get("id") for e in v07_short],
            "v08_short_name_count": len(v08_short),
            "v08_short_name_ids": [e.get("id") for e in v08_short],
            "v08_keyword_count": len(v08_keyword),
            "v08_keyword_ids": [e.get("id") for e in v08_keyword],
            "newer_final_daily_found": bool(v08_short or v08_keyword),
        },
        "granule_query_params": granule_params_base,
        "pages": pages,
        "cmr_hits": hits,
        "inventory_records": len(records),
        "expected_calendar_days": len(expected_dates),
        "actual_granule_dates": len(actual_dates),
        "unique_granule_ids": unique_ids,
        "unique_granule_urs": unique_urs,
        "missing_date_count": len(missing_dates),
        "missing_dates": missing_dates,
        "unexpected_date_count": len(unexpected_dates),
        "unexpected_dates": unexpected_dates,
        "duplicate_date_count": len(duplicate_dates),
        "duplicate_dates": {k: len(v) for k, v in duplicate_dates.items()},
        "version_anomaly_count": len(version_anomalies),
        "version_anomalies": version_anomalies,
        "coverage_start": coverage_start,
        "coverage_end": coverage_end,
        "gap_date_count": len(gap_dates),
        "gap_dates": gap_dates,
        "task06": {
            "selected_dates": len(selected_rows),
            "download_log_rows": len(download_rows),
            "state_files": len(states),
            "checksum_entries_verified": len(checksum_entries),
            "structurally_valid_dates": t6_valid_count,
            "failures": t6_failures,
            "missing_files": t6_missing_files,
            "valid_precipitation_cells": t6_valid_precip,
            "missing_precipitation_cells": t6_missing_precip,
            "precipitation_min": t6_precip_min,
            "precipitation_max": t6_precip_max,
            "count_min": t6_count_min,
            "count_max": t6_count_max,
        },
        "storage": {
            "coordinate_bytes_total": sum(coord_bytes),
            "data_bytes_total": sum(data_bytes),
            "total_bytes_observed": sum(total_bytes),
            "coordinate_bytes_mean": statistics.mean(coord_bytes),
            "data_bytes_mean": statistics.mean(data_bytes),
            "total_bytes_mean": mean_total,
            "total_bytes_median": median_total,
            "total_bytes_min": min(total_bytes),
            "total_bytes_max": max(total_bytes),
            "raw_total_mean_bytes": raw_total_mean,
            "raw_total_median_bytes": raw_total_median,
            "raw_total_min_bytes": raw_total_min,
            "raw_total_max_bytes": raw_total_max,
            "npz_100d_compressed_bytes": compressed_bytes,
            "npz_100d_plain_bytes": plain_bytes,
            "per_day_compressed_bytes": per_day_compressed,
            "per_day_plain_bytes": per_day_plain,
            "yearly_compressed_365_bytes": yearly_compressed_365,
            "yearly_plain_365_bytes": yearly_plain_365,
            "total_production_compressed_bytes": total_production_compressed,
            "total_production_plain_bytes": total_production_plain,
            "disk_total_bytes": disk.total,
            "disk_used_bytes": disk.used,
            "disk_free_bytes": disk.free,
        },
        "manifest": {
            "path": str(MANIFEST.relative_to(ROOT)).replace("\\", "/"),
            "rows": len(manifest_rows),
            "sha256": sha(MANIFEST),
            "present_rows": sum(1 for r in manifest_rows if r["cMR_inventory_status"] == "present"),
            "missing_rows": sum(1 for r in manifest_rows if r["cMR_inventory_status"] == "missing"),
            "duplicate_rows": sum(1 for r in manifest_rows if r["cMR_inventory_status"] == "duplicate"),
            "reuse_rows": sum(1 for r in manifest_rows if r["planned_production_action"] == "reuse_validated_smoke_test_response"),
            "acquire_rows": sum(1 for r in manifest_rows if r["planned_production_action"] == "acquire_dap4"),
        },
        "prior_before": prior_before,
        "prior_after": prior_after,
        "prior_unchanged": prior_unchanged,
    }
    TMP_SUMMARY.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    TMP_INVENTORY.write_text(json.dumps(records, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
