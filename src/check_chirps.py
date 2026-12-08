"""Small, reproducible CHIRPS v3 daily check for Manabi.

What it does
------------
1. Downloads 3 consecutive daily CHIRPS v3 final GeoTIFFs (global, 0.05 deg).
2. Opens them, reports dimensions / CRS / dtype / nodata / value statistics.
3. Crops to the official Manabi bounding box and masks with the official polygon.
4. Sums the 3 days into a 3-day accumulation and reports statistics.

It never downloads the full historical archive and treats the CHIRPS nodata
value as missing (never as zero).

Outputs
-------
data/raw/chirps_samples/*.tif
data/processed/chirps_manabi_sample.npz
reports/chirps_experiment.json

Run
---
    python src/check_chirps.py
    python src/check_chirps.py --dates 2024-02-20 2024-02-21 2024-02-22 --force
"""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import rasterio
import requests
from rasterio.features import rasterize
from rasterio.windows import from_bounds

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
REPORTS = ROOT / "reports"
SAMPLE_DIR = RAW / "chirps_samples"
BOUNDARY = RAW / "manabi_boundary.geojson"

BASE_URL = (
    "https://data.chc.ucsb.edu/products/CHIRPS/v3.0/daily/final/sat/"
    "{year}/chirps-v3.0.sat.{year}.{month}.{day}.tif"
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download(date: str, force: bool) -> tuple[Path, str]:
    year, month, day = date.split("-")
    url = BASE_URL.format(year=year, month=month, day=day)
    SAMPLE_DIR.mkdir(parents=True, exist_ok=True)
    target = SAMPLE_DIR / f"chirps-v3.0.sat.{year}.{month}.{day}.tif"

    if target.exists() and not force:
        return target, url

    with requests.get(url, stream=True, timeout=180) as response:
        if response.status_code != 200:
            raise RuntimeError(f"HTTP {response.status_code} for {url}")
        tmp = target.with_suffix(".part")
        with tmp.open("wb") as handle:
            for chunk in response.iter_content(chunk_size=1024 * 1024):
                handle.write(chunk)
        tmp.replace(target)
    return target, url


def load_manabi_geometry() -> dict:
    if not BOUNDARY.exists():
        raise FileNotFoundError(
            f"{BOUNDARY} not found; run src/fetch_manabi_boundary.py first"
        )
    payload = json.loads(BOUNDARY.read_text(encoding="utf-8"))
    return payload["features"][0]["geometry"]


def describe_array(array: np.ndarray, nodata) -> dict:
    valid = np.isfinite(array)
    if nodata is not None and not (isinstance(nodata, float) and np.isnan(nodata)):
        valid &= array != nodata
    values = array[valid]
    if values.size == 0:
        return {"valid_cells": 0}
    return {
        "valid_cells": int(values.size),
        "missing_cells": int(array.size - values.size),
        "min": float(values.min()),
        "max": float(values.max()),
        "mean": float(values.mean()),
        "median": float(np.median(values)),
        "zeros": int((values == 0).sum()),
        "positive": int((values > 0).sum()),
        "negative": int((values < 0).sum()),
        "p95": float(np.percentile(values, 95)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dates",
        nargs="+",
        default=["2024-02-20", "2024-02-21", "2024-02-22"],
        help="Consecutive YYYY-MM-DD dates (default: 2024-02-20..22)",
    )
    parser.add_argument("--force", action="store_true", help="Re-download files")
    args = parser.parse_args()

    PROCESSED.mkdir(parents=True, exist_ok=True)
    REPORTS.mkdir(parents=True, exist_ok=True)
    geometry = load_manabi_geometry()

    files = []
    arrays = []
    reference = None
    per_file = []

    for date in args.dates:
        path, url = download(date, args.force)
        files.append({"date": date, "url": url, "path": str(path.relative_to(ROOT)),
                      "bytes": path.stat().st_size, "sha256": sha256(path)})

        with rasterio.open(path) as ds:
            declared_nodata = ds.nodata
            # CHIRPS v3 GeoTIFFs do not declare nodata; -9999 is the fill value.
            fill = declared_nodata if declared_nodata is not None else -9999.0
            meta = {
                "date": date,
                "width": ds.width,
                "height": ds.height,
                "count": ds.count,
                "dtype": ds.dtypes[0],
                "crs": ds.crs.to_string() if ds.crs else None,
                "declared_nodata": declared_nodata,
                "effective_fill_value": fill,
                "transform": list(ds.transform)[:6],
                "bounds": list(ds.bounds),
                "tags": ds.tags(),
                "descriptions": list(ds.descriptions),
            }
            global_stats = describe_array(ds.read(1), fill)

            # Manabi bbox in WGS84, from the official boundary summary.
            with (REPORTS / "manabi_boundary_summary.json").open(encoding="utf-8") as fh:
                bbox = json.load(fh)["bbox_wgs84"]
            window = from_bounds(
                bbox["xmin"], bbox["ymin"], bbox["xmax"], bbox["ymax"], ds.transform
            )
            data = ds.read(1, window=window)
            win_transform = ds.window_transform(window)
            bbox_stats = describe_array(data, fill)

            mask = rasterize(
                [(geometry, 1)],
                out_shape=data.shape,
                transform=win_transform,
                fill=0,
                dtype="uint8",
                all_touched=False,
            ).astype(bool)
            masked = np.where(mask & (data != fill), data, fill)
            manabi_stats = describe_array(masked, fill)

            meta.update(
                {
                    "global_stats": global_stats,
                    "manabi_bbox_shape": list(data.shape),
                    "manabi_bbox_stats": bbox_stats,
                    "manabi_polygon_cells": int(mask.sum()),
                    "manabi_polygon_stats": manabi_stats,
                }
            )
            per_file.append(meta)

            if reference is None:
                reference = {
                    "shape": data.shape,
                    "transform": list(win_transform)[:6],
                    "crs": meta["crs"],
                    "fill": fill,
                    "mask": mask,
                }
            else:
                if data.shape != reference["shape"]:
                    raise RuntimeError("Sample dates do not share a grid window")
            arrays.append(data.astype("float64"))

    stack = np.stack(arrays, axis=0)
    fill = reference["fill"]
    valid_stack = stack != fill
    stack_nan = np.where(valid_stack, stack, np.nan)

    sum_valid = valid_stack.all(axis=0)
    total = np.where(sum_valid, stack.sum(axis=0), np.nan)

    masked_total = total.copy()
    masked_total[~reference["mask"]] = np.nan
    total_stats = describe_array(masked_total, None)

    np.savez_compressed(
        PROCESSED / "chirps_manabi_sample.npz",
        dates=np.array(args.dates),
        precipitation_mm_per_day=stack_nan.astype("float32"),
        total_mm=masked_total.astype("float32"),
        mask=reference["mask"].astype("uint8"),
        transform=np.array(reference["transform"], dtype="float64"),
    )

    result = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "source": "CHIRPS v3 daily final, satellite-disaggregated (sat)",
        "source_url": "https://data.chc.ucsb.edu/products/CHIRPS/v3.0/daily/final/sat/",
        "license": "Public domain / CC BY 4.0 (CHC)",
        "caveat": (
            "Daily CHIRPS is disaggregated from pentads using IMERG Late V07; "
            "daily timing and daily extremes are not independent station data."
        ),
        "fill_value_finding": (
            "CHIRPS v3 GeoTIFFs report nodata=null in metadata but use -9999 for "
            "ocean/non-land cells; -9999 is treated as missing, never as zero."
        ),
        "dates": args.dates,
        "files": files,
        "per_file": per_file,
        "three_day_total_manabi": {
            "valid_cells": total_stats.get("valid_cells"),
            "min": total_stats.get("min"),
            "max": total_stats.get("max"),
            "mean": total_stats.get("mean"),
            "median": total_stats.get("median"),
            "p95": total_stats.get("p95"),
        },
        "processed_output": str((PROCESSED / "chirps_manabi_sample.npz").relative_to(ROOT)),
    }
    (REPORTS / "chirps_experiment.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
