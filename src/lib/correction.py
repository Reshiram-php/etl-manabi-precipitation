from __future__ import annotations

import csv
import hashlib
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np


from src.lib.settings import (
    COORDINATES_PATH,
    DATA_ROOT,
    INTERIM_DIR,
    PROCESSED_DIR,
    REPO_ROOT,
)

ROOT = REPO_ROOT
SRC = INTERIM_DIR / "imerg_v07_manabi"
OUT = PROCESSED_DIR / "task_08b1_corrected"
AUDIT_DIR = DATA_ROOT / "task_08b1_audit"
AUDIT_JSON = AUDIT_DIR / "audit_results.json"
REF = COORDINATES_PATH
REF_LAT_SHA = "28aa9b3da57919fd42cc13db64873c9ca62ab7444826c391ee36f022ec49e7aa"
EXPECTED_KEYS = {"dates", "lat", "lon", "precipitation", "precipitation_cnt"}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def rel(path: Path) -> str:
    return path.relative_to(ROOT).as_posix()


def replace_with_retry(src: Path, dst: Path, attempts: int = 20) -> None:
    last = None
    for i in range(attempts):
        try:
            os.replace(src, dst)
            return
        except PermissionError as exc:
            last = exc
            time.sleep(0.25 * (i + 1))
    raise last  # type: ignore[misc]


def atomic_write_text(path: Path, text: str) -> None:
    tmp = path.with_name(f".{path.name}.tmp")
    tmp.write_text(text, encoding="utf-8", newline="\n")
    replace_with_retry(tmp, path)


def atomic_write_json(path: Path, obj: object) -> None:
    atomic_write_text(path, json.dumps(obj, indent=2) + "\n")


def write_csv(path: Path, fieldnames: list[str], rows: list[dict]) -> None:
    tmp = path.with_name(f".{path.name}.tmp")
    with tmp.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)
    replace_with_retry(tmp, path)


def main() -> int:
    if not AUDIT_JSON.is_file():
        raise RuntimeError(f"missing audit results: {AUDIT_JSON}")
    if OUT.exists():
        raise RuntimeError(f"destination already exists: {OUT}")
    if not SRC.is_dir():
        raise RuntimeError(f"missing source directory: {SRC}")
    if not REF.is_file():
        raise RuntimeError(f"missing coordinate reference: {REF}")

    audit = json.loads(AUDIT_JSON.read_text(encoding="utf-8"))
    if audit["checksum_verification"]["mismatches"]:
        raise RuntimeError("audit reports checksum mismatches")
    if audit["date_comparisons"]["data_mismatch_dates"]:
        raise RuntimeError("audit reports data mismatches")
    if audit["date_comparisons"]["count_mismatch_dates"]:
        raise RuntimeError("audit reports count mismatches")
    if audit["date_comparisons"]["coordinate_mismatch_dates"]:
        raise RuntimeError("audit reports coordinate mismatches")
    if audit["state_audit"]["issues"]:
        raise RuntimeError("audit reports state issues")

    ref_sha = sha256(REF)
    if ref_sha != REF_LAT_SHA:
        raise RuntimeError(f"coordinate reference hash changed: {ref_sha}")

    OUT.mkdir(parents=True, exist_ok=False)
    generated = os.environ.get(
        "MANABI_CORRECTION_CREATED_UTC", "2026-12-03T21:40:46.051944+00:00"
    )
    years = [int(y) for y in audit["inventory"]["years"]]
    if len(years) != 28:
        raise RuntimeError(f"expected 28 years, found {len(years)}")

    with np.load(REF) as rz:
        ref_lat = rz["lat"].copy()
        ref_lon = rz["lon"].copy()

    rows: list[dict] = []
    total_days = 0
    total_cells = 0

    for year in years:
        src = SRC / f"{year}.npz"
        final = OUT / f"{year}.npz"
        if final.exists():
            raise RuntimeError(f"refusing to overwrite: {final}")
        if not src.is_file():
            raise RuntimeError(f"missing source NPZ: {src}")
        src_hash = sha256(src)
        original_hashes = audit["hashes"]["original_npz"]
        expected_hash = original_hashes.get(rel(src))
        if expected_hash is None:
            expected_hash = next(
                (
                    value
                    for key, value in original_hashes.items()
                    if Path(key).name == src.name
                ),
                None,
            )
        if expected_hash is None:
            raise RuntimeError(f"source hash missing from audit for {src}")
        if src_hash != expected_hash:
            raise RuntimeError(f"source hash changed for {src}: {src_hash}")

        with np.load(src, allow_pickle=False) as z:
            keys = set(z.files)
            if keys != EXPECTED_KEYS:
                raise RuntimeError(f"unexpected keys in {src}: {sorted(keys)}")
            dates = z["dates"].copy()
            lat = z["lat"].copy()
            lon = z["lon"].copy()
            precipitation = z["precipitation"].copy()
            precipitation_cnt = z["precipitation_cnt"].copy()

        days = precipitation.shape[0]
        expected = audit["years"][str(year)]
        if list(precipitation.shape) != expected["shape"]:
            raise RuntimeError(f"shape mismatch for {year}")
        if precipitation.dtype != np.float32 or precipitation_cnt.dtype != np.int8:
            raise RuntimeError(f"dtype mismatch for {year}")
        if dates.shape != (days,) or lat.shape != (29,) or lon.shape != (21,):
            raise RuntimeError(f"array shape mismatch for {year}")
        if not np.array_equal(lat, ref_lat):
            raise RuntimeError(f"latitude does not exactly match reference for {year}")
        if not np.array_equal(lon, ref_lon):
            raise RuntimeError(f"longitude does not exactly match reference for {year}")
        if not np.all(np.diff(lat) > 0):
            raise RuntimeError(f"source latitude is not ascending for {year}")

        corrected_lat = lat[::-1].copy()
        if not np.array_equal(corrected_lat, ref_lat[::-1]):
            raise RuntimeError(f"corrected latitude mismatch for {year}")
        if not np.all(np.diff(corrected_lat) < 0):
            raise RuntimeError(f"corrected latitude is not descending for {year}")

        tmp = OUT / f".{year}.tmp.npz"
        if tmp.exists():
            tmp.unlink()
        np.savez_compressed(
            tmp,
            dates=dates,
            lat=corrected_lat,
            lon=lon,
            precipitation=precipitation,
            precipitation_cnt=precipitation_cnt,
        )

        with np.load(tmp, allow_pickle=False) as zc:
            if set(zc.files) != EXPECTED_KEYS:
                raise RuntimeError(f"corrected keys mismatch for {year}")
            if not np.array_equal(zc["dates"], dates):
                raise RuntimeError(f"corrected dates mismatch for {year}")
            if not np.array_equal(zc["lat"], corrected_lat):
                raise RuntimeError(f"corrected latitude mismatch for {year}")
            if not np.array_equal(zc["lon"], lon):
                raise RuntimeError(f"corrected longitude mismatch for {year}")
            if not np.array_equal(zc["precipitation"], precipitation):
                raise RuntimeError(f"corrected precipitation mismatch for {year}")
            if not np.array_equal(zc["precipitation_cnt"], precipitation_cnt):
                raise RuntimeError(f"corrected count mismatch for {year}")

        replace_with_retry(tmp, final)
        corrected_hash = sha256(final)
        total_days += days
        total_cells += int(precipitation.size)
        rows.append(
            {
                "year": year,
                "days": days,
                "cells": int(precipitation.size),
                "source_npz": rel(src),
                "source_sha256": src_hash,
                "corrected_npz": rel(final),
                "corrected_sha256": corrected_hash,
                "lat_order_before": "ascending",
                "lat_order_after": "descending",
                "precipitation_unchanged": "true",
                "precipitation_cnt_unchanged": "true",
                "dates_unchanged": "true",
                "lon_unchanged": "true",
            }
        )
        print(f"{year}: days={days} corrected={rel(final)} sha256={corrected_hash}")

    if total_days != 10135 or total_cells != 6172215:
        raise RuntimeError(f"global count mismatch: days={total_days} cells={total_cells}")

    for row in rows:
        src = ROOT / row["source_npz"]
        if sha256(src) != row["source_sha256"]:
            raise RuntimeError(f"source changed after correction: {src}")

    write_csv(
        OUT / "manifest.csv",
        [
            "year",
            "days",
            "cells",
            "source_npz",
            "source_sha256",
            "corrected_npz",
            "corrected_sha256",
            "lat_order_before",
            "lat_order_after",
            "precipitation_unchanged",
            "precipitation_cnt_unchanged",
            "dates_unchanged",
            "lon_unchanged",
        ],
        rows,
    )

    checksum_rows = [f"{row['corrected_sha256']}  {row['corrected_npz']}" for row in rows]
    atomic_write_text(OUT / "checksums.sha256", "\n".join(checksum_rows) + "\n")

    summary = {
        "generated_utc": generated,
        "verdict": "PASS — COORDINATES AND DATA INTEGRITY VERIFIED",
        "correction_applied": "latitude storage vector reversed from ascending to descending; precipitation, precipitation_cnt, dates, and longitude copied unchanged",
        "source_directory": rel(SRC),
        "output_directory": rel(OUT),
        "audit_results": rel(AUDIT_JSON),
        "coordinate_reference": rel(REF),
        "coordinate_reference_sha256": ref_sha,
        "years": 28,
        "days": total_days,
        "cells": total_cells,
        "files": [
            {
                **row,
                "source_sha256_matches_audit": True,
                "source_sha256_after_correction": row["source_sha256"],
            }
            for row in rows
        ],
        "checksums_sha256": sha256(OUT / "checksums.sha256"),
        "manifest_sha256": sha256(OUT / "manifest.csv"),
        "output_npz_sha256": {row["corrected_npz"]: row["corrected_sha256"] for row in rows},
    }
    atomic_write_json(OUT / "correction_summary.json", summary)
    print(json.dumps({"years": 28, "days": total_days, "cells": total_cells, "checksums_sha256": summary["checksums_sha256"], "manifest_sha256": summary["manifest_sha256"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
