"""Small IMERG Final Run V07 feasibility experiment for Manabi.

Downloads only 3 daily global granules (~27 MB each), inspects the NetCDF
structure, crops to the official Manabi polygon and writes an evidence JSON.
No model training and no full-archive download.

Credentials are read from EARTHDATA_USERNAME/EARTHDATA_PASSWORD or ~/.netrc.
Never hardcode credentials here.
"""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import rasterio
from rasterio.features import rasterize

import earthaccess
import xarray as xr

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
REPORTS = ROOT / "reports"
BOUNDARY = RAW / "manabi_boundary.geojson"
DEST = RAW / "imerg_samples"

SHORT_NAME = "GPM_3IMERGDF"
VERSION = "07"
DATES = ("2024-02-20", "2024-02-21", "2024-02-22")


def load_geometry() -> dict:
    with BOUNDARY.open("r", encoding="utf-8") as fh:
        gj = json.load(fh)
    geom = gj["features"][0]["geometry"]
    return geom


def geometry_bbox(geom: dict) -> tuple[float, float, float, float]:
    xs: list[float] = []
    ys: list[float] = []
    for ring in geom["coordinates"]:
        for x, y in ring:
            xs.append(x)
            ys.append(y)
    return min(xs), min(ys), max(xs), max(ys)


def describe(arr: np.ndarray, fill: float | None) -> dict:
    valid = np.isfinite(arr)
    if fill is not None:
        valid &= arr != fill
    vals = arr[valid]
    if vals.size == 0:
        return {"valid_cells": 0, "missing_cells": int(arr.size)}
    return {
        "valid_cells": int(vals.size),
        "missing_cells": int(arr.size - vals.size),
        "min": float(np.min(vals)),
        "max": float(np.max(vals)),
        "mean": float(np.mean(vals)),
        "median": float(np.median(vals)),
        "p95": float(np.percentile(vals, 95)),
        "zeros": int(np.sum(vals == 0)),
        "positive": int(np.sum(vals > 0)),
        "negative": int(np.sum(vals < 0)),
    }


def normalize_grid(
    arr: np.ndarray, lon: np.ndarray, lat: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    lon = np.asarray(lon, dtype="float64")
    lat = np.asarray(lat, dtype="float64")
    if lon.max() > 180.0:
        lon = ((lon + 180.0) % 360.0) - 180.0
        order = np.argsort(lon)
        lon = lon[order]
        arr = arr[:, order]
    if lat[0] < lat[-1]:
        lat = lat[::-1]
        arr = arr[::-1, :]
    return arr, lon, lat


def crop_to_bbox(
    arr: np.ndarray, lon: np.ndarray, lat: np.ndarray, bbox: tuple[float, float, float, float]
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    dx = float(abs(lon[1] - lon[0]))
    dy = float(abs(lat[1] - lat[0]))
    x0, y0, x1, y1 = bbox
    xi = np.where((lon >= x0 - dx) & (lon <= x1 + dx))[0]
    yi = np.where((lat <= y1 + dy) & (lat >= y0 - dy))[0]
    if xi.size == 0 or yi.size == 0:
        raise ValueError("Bounding box does not intersect the IMERG grid")
    sub = arr[np.ix_(yi, xi)]
    return sub, lon[xi], lat[yi]


def mask_for_geometry(
    arr: np.ndarray, lon: np.ndarray, lat: np.ndarray, geom: dict
) -> np.ndarray:
    dx = float(abs(lon[1] - lon[0]))
    dy = float(abs(lat[1] - lat[0]))
    west = float(lon[0] - dx / 2.0)
    north = float(lat[0] + dy / 2.0)
    transform = rasterio.transform.from_origin(west, north, dx, dy)
    mask = rasterize(
        [(geom, 1)],
        out_shape=arr.shape,
        transform=transform,
        fill=0,
        dtype="uint8",
        all_touched=False,
    ).astype(bool)
    return mask


def login() -> tuple[str | None, list[str]]:
    errors: list[str] = []
    for strategy in ("environment", "netrc"):
        try:
            auth = earthaccess.login(strategy=strategy)
            if auth:
                return strategy, errors
        except Exception as exc:  # noqa: BLE001 - record and try next strategy
            errors.append(f"{strategy}: {type(exc).__name__}: {exc}")
    return None, errors


def main() -> int:
    DEST.mkdir(parents=True, exist_ok=True)
    PROCESSED.mkdir(parents=True, exist_ok=True)
    REPORTS.mkdir(parents=True, exist_ok=True)

    geom = load_geometry()
    bbox = geometry_bbox(geom)
    result: dict = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "source": "NASA GPM IMERG Final Run Daily V07",
        "short_name": SHORT_NAME,
        "version": VERSION,
        "dates": list(DATES),
        "manabi_bbox": list(bbox),
        "status": "unknown",
        "caveats": [
            "IMERG Final is a research product with latency of months, not a real-time forecast.",
            "IMERG estimates precipitation from satellite microwave/infrared; it is not a gauge measurement.",
            "Global daily granule is ~27 MB; only 3 granules are downloaded for this audit.",
        ],
    }

    granules = earthaccess.search_data(
        short_name=SHORT_NAME,
        version=VERSION,
        temporal=(DATES[0], DATES[-1]),
        bounding_box=(bbox[0], bbox[1], bbox[2], bbox[3]),
    )
    result["cmr_search"] = {
        "granules": len(granules),
        "granule_ur": [g["umm"].get("GranuleUR") for g in granules],
        "size_mb_each": [
            g["umm"].get("DataGranule", {})
            .get("ArchiveAndDistributionInformation", [{}])[0]
            .get("Size")
            for g in granules
        ],
    }

    strategy, login_errors = login()
    result["auth"] = {"strategy": strategy, "errors": login_errors}
    if strategy is None:
        result["status"] = "blocked_auth"
        result["message"] = (
            "CMR search works without credentials, but downloading protected GES DISC "
            "granules needs a NASA Earthdata login. Set EARTHDATA_USERNAME and "
            "EARTHDATA_PASSWORD, or create %USERPROFILE%\\_netrc, then rerun."
        )
        out = REPORTS / "imerg_experiment.json"
        out.write_text(json.dumps(result, indent=2), encoding="utf-8")
        print(json.dumps(result, indent=2))
        return 0

    paths = earthaccess.download(granules, str(DEST), force=False)
    result["files"] = []
    per_file: list[dict] = []
    arrays: list[np.ndarray] = []
    reference: dict | None = None

    for path in paths:
        path = Path(path)
        result["files"].append(
            {"path": str(path.relative_to(ROOT)), "bytes": path.stat().st_size}
        )
        with xr.open_dataset(path, engine="netcdf4") as ds:
            var = ds["precipitation"]
            attrs = dict(var.attrs)
            fill = attrs.get("_FillValue", attrs.get("missing_value"))
            if fill is None:
                fill = -9999.9
            arr = var.squeeze(drop=True).transpose("lat", "lon").values.astype("float64")
            lon = ds["lon"].values
            lat = ds["lat"].values
            arr, lon, lat = normalize_grid(arr, lon, lat)
            sub, sub_lon, sub_lat = crop_to_bbox(arr, lon, lat, bbox)
            mask = mask_for_geometry(sub, sub_lon, sub_lat, geom)
            masked = np.where(mask & (sub != fill) & np.isfinite(sub), sub, np.nan)
            entry = {
                "path": str(path.relative_to(ROOT)),
                "dataset_attrs": {k: str(v) for k, v in ds.attrs.items()},
                "dims": dict(var.sizes),
                "variable_attrs": {k: str(v) for k, v in attrs.items()},
                "time": [str(t) for t in np.atleast_1d(ds["time"].values)],
                "lon_range": [float(lon.min()), float(lon.max())],
                "lat_range": [float(lat.min()), float(lat.max())],
                "manabi_shape": list(sub.shape),
                "manabi_cells": int(mask.sum()),
                "manabi_stats": describe(masked, None),
            }
            per_file.append(entry)
            arrays.append(masked)
            if reference is None:
                reference = {
                    "shape": masked.shape,
                    "fill": fill,
                    "units": attrs.get("units"),
                }

    result["per_file"] = per_file
    result["reference"] = reference
    stack = np.stack(arrays, axis=0)
    valid = np.isfinite(stack)
    total = np.where(valid.any(axis=0), np.nansum(stack, axis=0), np.nan)
    result["three_day_total_manabi"] = describe(total, None)
    result["status"] = "ok"

    np.savez_compressed(
        PROCESSED / "imerg_manabi_sample.npz",
        total=total,
        stack=stack,
        mask=mask,
        lon=sub_lon,
        lat=sub_lat,
        units=np.array(reference["units"] if reference else ""),
    )
    result["processed_output"] = str(
        (PROCESSED / "imerg_manabi_sample.npz").relative_to(ROOT)
    )

    out = REPORTS / "imerg_experiment.json"
    out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
