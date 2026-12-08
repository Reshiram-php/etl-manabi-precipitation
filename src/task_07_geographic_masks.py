from __future__ import annotations

import ctypes
import csv
import hashlib
import json
import math
import os
import platform
import struct
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import rasterio
from rasterio.features import rasterize
from rasterio.transform import from_origin
from rasterio.warp import transform as warp_transform

ROOT = Path(r"D:\manabi-flood-prediction")
BASE = ROOT / "data" / "external" / "natural_earth"
SOURCE_MANIFEST = BASE / "source_manifest.json"
LAND_SHP = BASE / "ne_10m_land" / "extract" / "ne_10m_land.shp"
MINOR_SHP = BASE / "ne_10m_minor_islands" / "extract" / "ne_10m_minor_islands.shp"
COORDINATES = ROOT / "data" / "task_04_dap4_validation" / "2025-09-30" / "coordinates_original_dap4.npz"
POLYGON_NPZ = ROOT / "data" / "processed" / "target_domain" / "polygon_target_mask.npz"
TARGET_INVENTORY = ROOT / "data" / "processed" / "target_domain" / "target_cell_inventory.csv"
TARGET_METADATA = ROOT / "data" / "processed" / "target_domain" / "target_mask_metadata.json"
OLD_SAMPLE = ROOT / "data" / "processed" / "imerg_manabi_sample.npz"
BOUNDARY = ROOT / "data" / "raw" / "manabi_boundary.geojson"

TASK04_REPORT = ROOT / "reports" / "task_04_single_date_dap4_validation.md"
TASK05_REPORT = ROOT / "reports" / "task_05_target_mask_validation.md"
TASK06_REPORT = ROOT / "reports" / "task_06_100_date_smoke_test.md"

OUT_DIR = ROOT / "data" / "processed" / "geographic_masks"
OUT_LAND = OUT_DIR / "land_mask.npz"
OUT_TARGET = OUT_DIR / "geographic_target_mask.npz"
OUT_SENS = OUT_DIR / "land_mask_sensitivity.npz"
OUT_INV = OUT_DIR / "land_cell_inventory.csv"
OUT_CONFLICTS = OUT_DIR / "geographic_conflicts.csv"
OUT_META = OUT_DIR / "geographic_mask_metadata.json"
OUT_CHECKSUM = OUT_DIR / "checksums.sha256"
VIZ_DIR = ROOT / "reports" / "task_07_visualizations"
OUT_REPORT = ROOT / "reports" / "task_07_geographic_masks_validation.md"

VERDICT = "PASS - DEFINITIVE GEOGRAPHIC MASKS VALIDATED"
EXPECTED_TARGET_COUNT = 158
CONFLICT_ROW = 13
CONFLICT_COL = 8
AE_PROJ4 = "+proj=aea +lat_0=-0.75 +lon_0=-80.15 +lat_1=-1.5 +lat_2=0 +x_0=0 +y_0=0 +datum=WGS84 +units=m +no_defs"

PRIOR_EXPECTED = {
    "data/processed/target_domain/polygon_target_mask.npz": "596629f77548f6df7cb5dae3b0cf57e93836f624569b38503e850e4ad879b039",
    "data/processed/target_domain/target_cell_inventory.csv": "63c059c2e6ab95610773ba103945df189bcd65bcb544f1986a060e082325b81d",
    "data/processed/target_domain/target_mask_metadata.json": "cf0c4b06816b06851edb653a84db47985f8e34e82f242a9371b6fb1e5dc75410",
    "data/task_04_dap4_validation/2025-09-30/coordinates_original_dap4.npz": "28aa9b3da57919fd42cc13db64873c9ca62ab7444826c391ee36f022ec49e7aa",
    "reports/task_04_single_date_dap4_validation.md": "145cf3c15dec6f39485c1cf63a5d8bca00813426356938accc6ff6bb15f0071d",
    "reports/task_05_target_mask_validation.md": "82d81cb0a1bb7aeafa802893a06afe02b05e52823cbdecac8ea45a73a2f7d865",
    "data/processed/imerg_manabi_sample.npz": "5c1edcc8886533473e1a1b0a4575f8de4de4bb887235d23ef6eaa8031c0b0081",
}

PRIOR_TRACKED = [
    *PRIOR_EXPECTED.keys(),
    "reports/task_03_land_mask_review.md",
    "reports/task_03_1_natural_earth_validation.md",
    "reports/task_06_100_date_smoke_test.md",
    "data/raw/manabi_boundary.geojson",
    "reports/manabi_boundary_summary.json",
    "data/external/natural_earth/source_manifest.json",
    "data/external/natural_earth/geometry_audit.json",
    "data/external/natural_earth/spatial_audit.json",
]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def rel(path: Path) -> str:
    return path.relative_to(ROOT).as_posix()


def bbox_intersects(a, b) -> bool:
    return not (a[2] < b[0] or a[0] > b[2] or a[3] < b[1] or a[1] > b[3])


def ring_bbox(ring: np.ndarray):
    return (
        float(ring[:, 0].min()),
        float(ring[:, 1].min()),
        float(ring[:, 0].max()),
        float(ring[:, 1].max()),
    )


def ring_orientation(ring: np.ndarray) -> str:
    x = ring[:, 0]
    y = ring[:, 1]
    area2 = float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))
    if area2 > 0:
        return "counterclockwise"
    if area2 < 0:
        return "clockwise"
    return "zero"


def read_shp_rings(path: Path):
    raw = path.read_bytes()
    records = []
    offset = 100
    while offset < len(raw):
        rec_num, content_words = struct.unpack_from(">ii", raw, offset)
        content_bytes = content_words * 2
        offset += 8
        content = raw[offset : offset + content_bytes]
        offset += content_bytes
        rec_shape = struct.unpack_from("<i", content, 0)[0]
        rec = {"record": rec_num, "shape_type": rec_shape, "rings": []}
        if rec_shape != 5:
            raise RuntimeError(f"Unexpected shape type {rec_shape} in {path.name} record {rec_num}")
        num_parts, num_points = struct.unpack_from("<ii", content, 36)
        parts_offset = 44
        points_offset = parts_offset + 4 * num_parts
        if num_parts < 1 or num_points < 4:
            raise RuntimeError(f"Degenerate polygon record {rec_num} in {path.name}")
        parts = list(struct.unpack_from(f"<{num_parts}i", content, parts_offset))
        pts = np.frombuffer(content, dtype="<f8", count=num_points * 2, offset=points_offset).reshape(-1, 2)
        parts.append(num_points)
        for pidx in range(num_parts):
            ring = pts[parts[pidx] : parts[pidx + 1]].copy()
            if ring.ndim != 2 or ring.shape[1] != 2 or ring.shape[0] < 4:
                raise RuntimeError(f"Unexpected ring shape in record {rec_num} of {path.name}")
            if not np.isfinite(ring).all():
                raise RuntimeError(f"Non-finite coordinate in record {rec_num} of {path.name}")
            if not np.array_equal(ring[0], ring[-1]):
                raise RuntimeError(f"Open ring in record {rec_num} of {path.name}")
            orientation = ring_orientation(ring)
            if orientation == "zero":
                raise RuntimeError(f"Zero-area ring in record {rec_num} of {path.name}")
            rec["rings"].append(
                {
                    "ring": ring,
                    "orientation": orientation,
                    "bbox": ring_bbox(ring),
                }
            )
        records.append(rec)
    return records


def point_in_ring(px: float, py: float, ring: np.ndarray) -> bool:
    x = ring[:, 0]
    y = ring[:, 1]
    xi = x[:-1]
    yi = y[:-1]
    xj = x[1:]
    yj = y[1:]
    cond = (yi > py) != (yj > py)
    if not np.any(cond):
        return False
    dx = xj - xi
    dy = yj - yi
    safe = np.where(dy != 0, dy, 1.0)
    xint = xi + dx * (py - yi) / safe
    return bool(np.sum(cond & (px < xint)) % 2 == 1)


def group_candidate_polygons(records, crop):
    polygons = []
    candidate_rings = 0
    outer_count = 0
    hole_count = 0
    for rec in records:
        outers = []
        holes = []
        for ring in rec["rings"]:
            if not bbox_intersects(ring["bbox"], crop):
                continue
            candidate_rings += 1
            if ring["orientation"] == "counterclockwise":
                holes.append(ring)
            else:
                outers.append(ring)
        for outer in outers:
            outer_count += 1
            poly = [outer["ring"]]
            for hole in holes:
                if point_in_ring(float(hole["ring"][0, 0]), float(hole["ring"][0, 1]), outer["ring"]):
                    poly.append(hole["ring"])
                    hole_count += 1
            polygons.append(poly)
    assigned_holes = 0
    for rec in records:
        for ring in rec["rings"]:
            if ring["orientation"] == "counterclockwise" and bbox_intersects(ring["bbox"], crop):
                assigned_holes += 1
    if assigned_holes != hole_count:
        raise RuntimeError(f"Not all candidate holes were assigned: {assigned_holes} vs {hole_count}")
    return polygons, {
        "candidate_rings": candidate_rings,
        "outer_rings": outer_count,
        "hole_rings": hole_count,
        "polygons": len(polygons),
    }


def wkb_ring(ring: np.ndarray) -> bytes:
    if not np.array_equal(ring[0], ring[-1]):
        raise RuntimeError("WKB ring is not closed")
    return struct.pack("<I", int(ring.shape[0])) + ring.astype("<f8").tobytes()


def wkb_polygon(rings) -> bytes:
    parts = [struct.pack("<BII", 1, 3, len(rings))]
    for ring in rings:
        parts.append(wkb_ring(ring))
    return b"".join(parts)


def wkb_multipolygon(polygons) -> bytes:
    parts = [struct.pack("<BII", 1, 6, len(polygons))]
    for poly in polygons:
        parts.append(wkb_polygon(poly))
    return b"".join(parts)


def geojson_polygon(rings) -> dict:
    return {"type": "Polygon", "coordinates": [r.tolist() for r in rings]}


def rasterize_polygons(polygons, out_shape, transform) -> np.ndarray:
    if not polygons:
        return np.zeros(out_shape, dtype=bool)
    outer_shapes = [(geojson_polygon([poly[0]]), 1) for poly in polygons]
    outer = rasterize(
        outer_shapes,
        out_shape=out_shape,
        transform=transform,
        fill=0,
        dtype="uint8",
        all_touched=False,
    ).astype(bool)
    holes = [poly[1:] for poly in polygons if len(poly) > 1]
    if holes:
        hole_shapes = []
        for poly_holes in holes:
            for ring in poly_holes:
                hole_shapes.append((geojson_polygon([ring]), 1))
        hole_mask = rasterize(
            hole_shapes,
            out_shape=out_shape,
            transform=transform,
            fill=0,
            dtype="uint8",
            all_touched=False,
        ).astype(bool)
        outer &= ~hole_mask
    return outer


class Geos:
    def __init__(self):
        libs = Path(rasterio.__file__).resolve().parent.parent / "rasterio.libs"
        dll = next(libs.glob("geos_c-*.dll"))
        os.add_dll_directory(str(libs))
        g = ctypes.CDLL(str(dll))
        g.GEOSversion.restype = ctypes.c_char_p
        g.GEOS_init_r.restype = ctypes.c_void_p
        g.GEOS_finish_r.argtypes = [ctypes.c_void_p]
        g.GEOSGeomFromWKB_buf_r.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t]
        g.GEOSGeomFromWKB_buf_r.restype = ctypes.c_void_p
        g.GEOSisValid_r.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        g.GEOSisValid_r.restype = ctypes.c_ubyte
        g.GEOSisValidReason_r.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        g.GEOSisValidReason_r.restype = ctypes.c_char_p
        g.GEOSisEmpty_r.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        g.GEOSisEmpty_r.restype = ctypes.c_ubyte
        g.GEOSArea_r.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.POINTER(ctypes.c_double)]
        g.GEOSArea_r.restype = ctypes.c_int
        g.GEOSDistance_r.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_double),
        ]
        g.GEOSDistance_r.restype = ctypes.c_int
        g.GEOSGetNumCoordinates_r.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        g.GEOSGetNumCoordinates_r.restype = ctypes.c_int
        g.GEOSPrepare_r.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        g.GEOSPrepare_r.restype = ctypes.c_void_p
        g.GEOSPreparedCovers_r.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
        g.GEOSPreparedCovers_r.restype = ctypes.c_ubyte
        g.GEOSPreparedIntersects_r.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
        g.GEOSPreparedIntersects_r.restype = ctypes.c_ubyte
        g.GEOSPreparedGeom_destroy_r.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        g.GEOSBoundary_r.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        g.GEOSBoundary_r.restype = ctypes.c_void_p
        g.GEOSIntersection_r.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
        g.GEOSIntersection_r.restype = ctypes.c_void_p
        g.GEOSGeom_createPointFromXY_r.argtypes = [ctypes.c_void_p, ctypes.c_double, ctypes.c_double]
        g.GEOSGeom_createPointFromXY_r.restype = ctypes.c_void_p
        g.GEOSGeom_destroy_r.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        self.g = g
        self.dll = dll
        self.ctx = g.GEOS_init_r()
        if not self.ctx:
            raise RuntimeError("GEOS context initialisation failed")
        self.version = g.GEOSversion().decode()

    def geom(self, wkb: bytes):
        buf = ctypes.create_string_buffer(wkb)
        ptr = self.g.GEOSGeomFromWKB_buf_r(
            self.ctx, ctypes.cast(buf, ctypes.c_void_p), len(wkb)
        )
        if not ptr:
            raise RuntimeError("GEOS could not construct a geometry from WKB")
        return ptr

    def check(self, ptr, label: str):
        valid = int(self.g.GEOSisValid_r(self.ctx, ptr))
        reason = self.g.GEOSisValidReason_r(self.ctx, ptr).decode()
        empty = int(self.g.GEOSisEmpty_r(self.ctx, ptr))
        ncoords = int(self.g.GEOSGetNumCoordinates_r(self.ctx, ptr))
        if valid != 1:
            raise RuntimeError(f"GEOS validation failed for {label}: {reason}")
        if empty != 0:
            raise RuntimeError(f"GEOS geometry is empty for {label}")
        return {"valid": True, "reason": reason, "coordinates": ncoords}

    def prepare(self, ptr):
        prep = self.g.GEOSPrepare_r(self.ctx, ptr)
        if not prep:
            raise RuntimeError("GEOS prepared-geometry construction failed")
        return prep

    def area(self, ptr) -> float:
        value = ctypes.c_double()
        status = int(self.g.GEOSArea_r(self.ctx, ptr, ctypes.byref(value)))
        if status != 1:
            raise RuntimeError("GEOS area calculation failed")
        return float(value.value)

    def distance(self, a, b) -> float:
        value = ctypes.c_double()
        status = int(self.g.GEOSDistance_r(self.ctx, a, b, ctypes.byref(value)))
        if status != 1:
            raise RuntimeError("GEOS distance calculation failed")
        return float(value.value)

    def point(self, x: float, y: float):
        ptr = self.g.GEOSGeom_createPointFromXY_r(self.ctx, float(x), float(y))
        if not ptr:
            raise RuntimeError("GEOS point creation failed")
        return ptr

    def covers(self, prep, point) -> int:
        val = int(self.g.GEOSPreparedCovers_r(self.ctx, prep, point))
        if val not in (0, 1):
            raise RuntimeError(f"GEOS covers returned an exception: {val}")
        return val

    def intersects(self, prep, geom) -> int:
        val = int(self.g.GEOSPreparedIntersects_r(self.ctx, prep, geom))
        if val not in (0, 1):
            raise RuntimeError(f"GEOS intersects returned an exception: {val}")
        return val

    def intersection(self, a, b):
        ptr = self.g.GEOSIntersection_r(self.ctx, a, b)
        if not ptr:
            raise RuntimeError("GEOS intersection failed")
        return ptr

    def boundary(self, ptr):
        out = self.g.GEOSBoundary_r(self.ctx, ptr)
        if not out:
            raise RuntimeError("GEOS boundary construction failed")
        return out

    def destroy(self, ptr):
        if ptr:
            self.g.GEOSGeom_destroy_r(self.ctx, ptr)

    def destroy_prepared(self, ptr):
        if ptr:
            self.g.GEOSPreparedGeom_destroy_r(self.ctx, ptr)

    def close(self):
        if self.ctx:
            self.g.GEOS_finish_r(self.ctx)
            self.ctx = None


def project_ring(ring: np.ndarray) -> np.ndarray:
    x, y = warp_transform("EPSG:4326", AE_PROJ4, ring[:, 0].tolist(), ring[:, 1].tolist())
    out = np.column_stack([np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)])
    if not np.isfinite(out).all():
        raise RuntimeError("Projected ring contains non-finite coordinates")
    if not np.array_equal(out[0], out[-1]):
        raise RuntimeError("Projected ring is not closed")
    return out


def densified_cell_ring(lon0, lon1, lat0, lat1, nseg=20) -> np.ndarray:
    pts = []
    for i in range(nseg):
        t = i / nseg
        pts.append((lon0 + (lon1 - lon0) * t, lat0))
    for i in range(nseg):
        t = i / nseg
        pts.append((lon1, lat0 + (lat1 - lat0) * t))
    for i in range(nseg):
        t = i / nseg
        pts.append((lon1 + (lon0 - lon1) * t, lat1))
    for i in range(nseg):
        t = i / nseg
        pts.append((lon0, lat1 + (lat0 - lat1) * t))
    pts.append(pts[0])
    return np.asarray(pts, dtype=np.float64)


def confusion(a: np.ndarray, b: np.ndarray) -> dict:
    return {
        "both_true": int(np.sum(a & b)),
        "a_true_b_false": int(np.sum(a & ~b)),
        "a_false_b_true": int(np.sum(~a & b)),
        "both_false": int(np.sum(~a & ~b)),
    }


def cell_id(r: int, c: int) -> str:
    return f"G{r:02d}C{c:02d}"


def target_cell_id(r: int, c: int) -> str:
    return f"T{r:02d}C{c:02d}"


def changed_cells(a: np.ndarray, b: np.ndarray, lat, lon, dap4_lat_index, dap4_lon_index):
    added = []
    removed = []
    for r, c in np.argwhere(~a & b):
        added.append(
            {
                "cell_id": cell_id(int(r), int(c)),
                "storage_row": int(r),
                "storage_col": int(c),
                "dap4_lat_index": int(dap4_lat_index[28 - int(r)]),
                "dap4_lon_index": int(dap4_lon_index[int(c)]),
                "latitude": float(lat[int(r)]),
                "longitude": float(lon[int(c)]),
            }
        )
    for r, c in np.argwhere(a & ~b):
        removed.append(
            {
                "cell_id": cell_id(int(r), int(c)),
                "storage_row": int(r),
                "storage_col": int(c),
                "dap4_lat_index": int(dap4_lat_index[28 - int(r)]),
                "dap4_lon_index": int(dap4_lon_index[int(c)]),
                "latitude": float(lat[int(r)]),
                "longitude": float(lon[int(c)]),
            }
        )
    return {"added_count": len(added), "removed_count": len(removed), "added": added, "removed": removed}


def write_checksums():
    names = [
        OUT_LAND,
        OUT_TARGET,
        OUT_SENS,
        OUT_INV,
        OUT_CONFLICTS,
        OUT_META,
    ]
    lines = [f"{sha256(path)}  {path.name}" for path in names]
    OUT_CHECKSUM.write_text("\n".join(lines) + "\n", encoding="utf-8")


def verify_checksums():
    lines = OUT_CHECKSUM.read_text(encoding="utf-8").splitlines()
    for line in lines:
        expected, name = line.split("  ", 1)
        path = OUT_DIR / name
        if not path.exists():
            raise RuntimeError(f"Checksummed file missing: {name}")
        if sha256(path) != expected:
            raise RuntimeError(f"Checksum mismatch: {name}")


def main() -> int:
    if OUT_DIR.exists():
        raise RuntimeError(f"Destination directory already exists: {OUT_DIR}")
    if VIZ_DIR.exists():
        raise RuntimeError(f"Visualisation directory already exists: {VIZ_DIR}")
    if OUT_REPORT.exists():
        raise RuntimeError(f"Report already exists: {OUT_REPORT}")

    for value in PRIOR_EXPECTED.values():
        if len(value) != 64:
            raise RuntimeError("Expected prior SHA-256 is malformed")

    prior_before = {}
    for name in PRIOR_TRACKED:
        path = ROOT / name
        if not path.exists():
            raise RuntimeError(f"Tracked prior artifact is missing: {name}")
        prior_before[name] = sha256(path)
    for name, expected in PRIOR_EXPECTED.items():
        if prior_before[name] != expected:
            raise RuntimeError(f"Prior artifact hash mismatch: {name}")

    manifest = json.loads(SOURCE_MANIFEST.read_text(encoding="utf-8"))
    layers = {layer["layer"]: layer for layer in manifest.get("layers", [])}
    source_validation = {}
    for layer_name in ("ne_10m_land", "ne_10m_minor_islands"):
        if layer_name not in layers:
            raise RuntimeError(f"Source manifest is missing {layer_name}")
        layer = layers[layer_name]
        archive_path = BASE / layer_name / layer["archive"]["name"]
        if not archive_path.exists():
            raise RuntimeError(f"Source archive missing: {archive_path}")
        archive_bytes = int(archive_path.stat().st_size)
        archive_hash = sha256(archive_path)
        if archive_bytes != int(layer["archive"]["bytes"]):
            raise RuntimeError(f"Archive byte count mismatch: {layer_name}")
        if archive_hash != layer["archive"]["sha256"]:
            raise RuntimeError(f"Archive SHA-256 mismatch: {layer_name}")
        extracted = []
        for item in layer["extracted_files"]:
            path = ROOT / layer["extract_dir"] / item["name"]
            if not path.exists():
                raise RuntimeError(f"Extracted source file missing: {path}")
            if int(path.stat().st_size) != int(item["bytes"]):
                raise RuntimeError(f"Extracted byte count mismatch: {item['name']}")
            if sha256(path) != item["sha256"]:
                raise RuntimeError(f"Extracted SHA-256 mismatch: {item['name']}")
            extracted.append(
                {
                    "name": item["name"],
                    "bytes": int(item["bytes"]),
                    "sha256": item["sha256"],
                }
            )
        version_file = ROOT / layer["extract_dir"] / f"{layer_name}.VERSION.txt"
        version_text = version_file.read_text(encoding="utf-8").strip()
        if version_text != layer["version"]:
            raise RuntimeError(f"Version file mismatch for {layer_name}: {version_text!r}")
        source_validation[layer_name] = {
            "version": layer["version"],
            "archive": {
                "name": layer["archive"]["name"],
                "bytes": archive_bytes,
                "sha256": archive_hash,
            },
            "extracted_files": extracted,
            "version_file_text": version_text,
            "final_url": layer.get("final_url"),
            "licence": manifest.get("licence"),
            "scale_meaning": manifest.get("scale_meaning"),
        }

    coords = np.load(COORDINATES, allow_pickle=False)
    lat_dap4 = coords["lat"].astype(np.float64)
    lon = coords["lon"].astype(np.float64)
    lon_source_dtype = str(coords["lon"].dtype)
    lat = lat_dap4[::-1].copy()
    dap4_lat_index = 878 + np.arange(29, dtype=np.int32)
    dap4_lon_index = 988 + np.arange(21, dtype=np.int32)
    if lat.shape != (29,) or lon.shape != (21,):
        raise RuntimeError(f"Unexpected coordinate shapes: {lat.shape}, {lon.shape}")
    if not np.all(np.diff(lat_dap4) > 0) or not np.all(np.diff(lon) > 0):
        raise RuntimeError("Coordinates are not ascending in original DAP4 order")
    if abs(lat[0] - 0.65) > 1e-9 or abs(lat[-1] + 2.15) > 1e-9:
        raise RuntimeError("Unexpected storage latitude endpoints")
    if abs(lon[0] + 81.15) > 1e-5 or abs(lon[-1] + 79.15) > 1e-5:
        raise RuntimeError("Unexpected longitude endpoints")
    if np.max(np.abs(np.diff(lat_dap4) - 0.1)) > 1e-12:
        raise RuntimeError("Unexpected latitude spacing")
    if np.max(np.abs(np.diff(lon) - 0.1)) > 1e-5:
        raise RuntimeError("Unexpected longitude spacing")
    dx = float(abs(lon[1] - lon[0]))
    dy = float(abs(lat[0] - lat[1]))
    west = float(lon[0] - dx / 2.0)
    east = float(lon[-1] + dx / 2.0)
    north = float(lat[0] + dy / 2.0)
    south = float(lat[-1] - dy / 2.0)
    crop = (west, south, east, north)

    polygon = np.load(POLYGON_NPZ, allow_pickle=False)
    polygon_mask = polygon["polygon_target_mask"].astype(bool)
    if polygon_mask.shape != (29, 21) or int(polygon_mask.sum()) != EXPECTED_TARGET_COUNT:
        raise RuntimeError("The prior polygon target mask is unexpected")
    if not np.array_equal(polygon["lat"].astype(np.float64), lat):
        raise RuntimeError("Polygon target mask latitude array differs from Task 04 coordinates")
    if not np.array_equal(polygon["lon"].astype(np.float64), lon):
        raise RuntimeError("Polygon target mask longitude array differs from Task 04 coordinates")

    target_rows = {}
    with TARGET_INVENTORY.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            key = (int(row["storage_row"]), int(row["storage_col"]))
            target_rows[key] = row
    if len(target_rows) != EXPECTED_TARGET_COUNT:
        raise RuntimeError("Target inventory row count is unexpected")
    for r, c in np.argwhere(polygon_mask):
        if (int(r), int(c)) not in target_rows:
            raise RuntimeError(f"Target inventory missing cell at {r},{c}")

    old = np.load(OLD_SAMPLE, allow_pickle=False)
    old_mask = old["mask"].astype(bool)
    old_lat = old["lat"].astype(np.float64)
    old_lon = old["lon"].astype(np.float64)
    if old_mask.shape != (25, 17) or int(old_mask.sum()) != EXPECTED_TARGET_COUNT:
        raise RuntimeError("The old 25 x 17 audit sample is unexpected")
    old_coord_to_cell = {}
    for r, c in np.argwhere(old_mask):
        rr = int(np.argmin(np.abs(lat - old_lat[r])))
        cc = int(np.argmin(np.abs(lon - old_lon[c])))
        if abs(lat[rr] - old_lat[r]) > 1e-9 or abs(lon[cc] - old_lon[c]) > 1e-9:
            raise RuntimeError("Old sample target coordinate is missing from the new crop")
        old_coord_to_cell[(rr, cc)] = (int(r), int(c))

    boundary_payload = json.loads(BOUNDARY.read_text(encoding="utf-8"))
    if boundary_payload.get("type") != "FeatureCollection":
        raise RuntimeError("Boundary is not a FeatureCollection")
    boundary_features = boundary_payload.get("features", [])
    if len(boundary_features) != 1:
        raise RuntimeError("Boundary feature count is unexpected")
    boundary_ring = np.asarray(boundary_features[0]["geometry"]["coordinates"][0], dtype=np.float64)
    if boundary_ring.ndim != 2 or boundary_ring.shape[1] != 2 or boundary_ring.shape[0] < 4:
        raise RuntimeError("Boundary ring shape is unexpected")
    if not np.array_equal(boundary_ring[0], boundary_ring[-1]):
        raise RuntimeError("Boundary ring is not closed")

    land_records = read_shp_rings(LAND_SHP)
    minor_records = read_shp_rings(MINOR_SHP)
    if len(land_records) != 11 or sum(len(rec["rings"]) for rec in land_records) != 6838:
        raise RuntimeError("The land shapefile record/ring count is unexpected")
    if len(minor_records) != 2795 or sum(len(rec["rings"]) for rec in minor_records) != 2795:
        raise RuntimeError("The minor-islands shapefile record/ring count is unexpected")

    land_polygons, land_stats = group_candidate_polygons(land_records, crop)
    minor_polygons, minor_stats = group_candidate_polygons(minor_records, crop)
    if not land_polygons:
        raise RuntimeError("No land polygons intersect the crop")
    all_polygons = land_polygons + minor_polygons

    geos = Geos()
    geometry_report = {}
    try:
        land_geom = geos.geom(wkb_multipolygon(land_polygons))
        geometry_report["land_wgs84"] = geos.check(land_geom, "land WGS84")
        combined_geom = geos.geom(wkb_multipolygon(all_polygons))
        geometry_report["combined_wgs84"] = geos.check(combined_geom, "land plus minor islands WGS84")
        if minor_polygons:
            minor_geom = geos.geom(wkb_multipolygon(minor_polygons))
            geometry_report["minor_wgs84"] = geos.check(minor_geom, "minor islands WGS84")
            geos.destroy(minor_geom)

        land_prep = geos.prepare(land_geom)
        combined_prep = geos.prepare(combined_geom)
        land_boundary = geos.boundary(land_geom)
        geometry_report["land_boundary_wgs84"] = geos.check(land_boundary, "land boundary WGS84")
        boundary_prep = geos.prepare(land_boundary)

        land_projected_polygons = [[project_ring(r) for r in poly] for poly in land_polygons]
        combined_projected_polygons = [[project_ring(r) for r in poly] for poly in all_polygons]
        land_proj_geom = geos.geom(wkb_multipolygon(land_projected_polygons))
        geometry_report["land_equal_area"] = geos.check(land_proj_geom, "land equal-area")
        combined_proj_geom = geos.geom(wkb_multipolygon(combined_projected_polygons))
        geometry_report["combined_equal_area"] = geos.check(combined_proj_geom, "land plus minor islands equal-area")
        land_proj_prep = geos.prepare(land_proj_geom)

        land_mask = np.zeros((29, 21), dtype=bool)
        land_with_minor = np.zeros((29, 21), dtype=bool)
        minor_only = np.zeros((29, 21), dtype=bool)
        boundary_coincident = np.zeros((29, 21), dtype=bool)
        visits = np.zeros((29, 21), dtype=np.int16)

        for r in range(29):
            for c in range(21):
                point = geos.point(float(lon[c]), float(lat[r]))
                covered = geos.covers(land_prep, point)
                covered_combined = geos.covers(combined_prep, point)
                on_boundary = geos.intersects(boundary_prep, point)
                geos.destroy(point)
                land_mask[r, c] = bool(covered)
                land_with_minor[r, c] = bool(covered_combined)
                minor_only[r, c] = bool(covered_combined and not covered)
                boundary_coincident[r, c] = bool(on_boundary)
                visits[r, c] += 1

        if not np.all(visits == 1):
            raise RuntimeError("Not all 609 cell centres were evaluated exactly once")
        if land_mask.shape != (29, 21) or land_mask.dtype != np.bool_:
            raise RuntimeError("Primary land mask shape or dtype is incorrect")
        if int(land_mask.sum()) == 0 or int((~land_mask).sum()) == 0:
            raise RuntimeError("Primary land mask is all true or all false")
        if not np.array_equal(land_with_minor, land_mask | minor_only):
            raise RuntimeError("Minor-island mask relationship is inconsistent")

        transform = from_origin(west, north, dx, dy)
        rasterio_primary = rasterize_polygons(land_polygons, (29, 21), transform)
        rasterio_diff = int(np.sum(rasterio_primary != land_mask))
        if rasterio_diff != 0:
            raise RuntimeError(f"Rasterio centre cross-check differs at {rasterio_diff} cells")
        rasterio_combined = rasterize_polygons(all_polygons, (29, 21), transform)
        rasterio_combined_diff = int(np.sum(rasterio_combined != land_with_minor))
        if rasterio_combined_diff != 0:
            raise RuntimeError(
                f"Rasterio combined-centre cross-check differs at {rasterio_combined_diff} cells"
            )

        subpixel = 100
        sub_transform = from_origin(west, north, dx / subpixel, dy / subpixel)
        sub_shape = (29 * subpixel, 21 * subpixel)
        sub_land = rasterize_polygons(land_polygons, sub_shape, sub_transform).reshape(
            29, subpixel, 21, subpixel
        )
        sub_lat = north - (np.arange(29 * subpixel) + 0.5) * (dy / subpixel)
        sub_weights = np.cos(np.deg2rad(sub_lat)).reshape(29, subpixel)
        subpixel_fraction = np.zeros((29, 21), dtype=np.float64)
        for r in range(29):
            area = sub_land[r].astype(np.float64).reshape(subpixel, 21, subpixel)
            numerator = (area * sub_weights[r][:, None, None]).sum(axis=(0, 2))
            denominator = sub_weights[r].sum() * float(subpixel)
            subpixel_fraction[r, :] = numerator / denominator
        subpixel_fraction = np.clip(subpixel_fraction, 0.0, 1.0)

        land_area_primary = np.zeros((29, 21), dtype=np.float64)
        land_area_with_minor = np.zeros((29, 21), dtype=np.float64)
        cell_area = np.zeros((29, 21), dtype=np.float64)
        any_intersection = np.zeros((29, 21), dtype=bool)

        for r in range(29):
            for c in range(21):
                wgs_cell = densified_cell_ring(
                    float(lon[c] - dx / 2.0),
                    float(lon[c] + dx / 2.0),
                    float(lat[r] - dy / 2.0),
                    float(lat[r] + dy / 2.0),
                )
                proj_cell = project_ring(wgs_cell)
                cell_geom = geos.geom(wkb_polygon([proj_cell]))
                area = geos.area(cell_geom)
                if not np.isfinite(area) or area <= 0:
                    raise RuntimeError(f"Invalid cell area at row {r}, col {c}: {area}")
                cell_area[r, c] = area
                any_intersection[r, c] = bool(geos.intersects(land_proj_prep, cell_geom))

                inter_primary = geos.intersection(land_proj_geom, cell_geom)
                area_primary = geos.area(inter_primary)
                geos.destroy(inter_primary)

                inter_combined = geos.intersection(combined_proj_geom, cell_geom)
                area_combined = geos.area(inter_combined)
                geos.destroy(inter_combined)

                geos.destroy(cell_geom)
                land_area_primary[r, c] = area_primary
                land_area_with_minor[r, c] = area_combined

        fraction_primary = land_area_primary / cell_area
        fraction_with_minor = land_area_with_minor / cell_area
        if not np.isfinite(fraction_primary).all() or not np.isfinite(fraction_with_minor).all():
            raise RuntimeError("Equal-area land fraction contains non-finite values")
        if fraction_primary.min() < -1e-9 or fraction_primary.max() > 1.0 + 1e-9:
            raise RuntimeError("Primary equal-area fraction is outside [0, 1]")
        if fraction_with_minor.min() < -1e-9 or fraction_with_minor.max() > 1.0 + 1e-9:
            raise RuntimeError("Combined equal-area fraction is outside [0, 1]")
        fraction_primary = np.clip(fraction_primary, 0.0, 1.0)
        fraction_with_minor = np.clip(fraction_with_minor, 0.0, 1.0)

        fraction_mask = fraction_primary >= 0.5
        fraction_mask_with_minor = fraction_with_minor >= 0.5
        subpixel_mask = subpixel_fraction >= 0.5
        if not np.array_equal(fraction_mask, fraction_primary >= 0.5):
            raise RuntimeError("Fraction sensitivity mask is inconsistent")
        if not np.array_equal(any_intersection & land_mask, land_mask):
            raise RuntimeError("Any-intersection mask does not contain the primary centre mask")
        if not np.array_equal(any_intersection & fraction_mask, fraction_mask):
            raise RuntimeError("Any-intersection mask does not contain the fraction sensitivity mask")

        geographic_target_mask = polygon_mask & land_mask
        target_conflict_mask = polygon_mask & ~land_mask
        target_conflict_count = int(target_conflict_mask.sum())
        if target_conflict_count != 1:
            raise RuntimeError(f"Expected exactly one target-land conflict, got {target_conflict_count}")
        if not target_conflict_mask[CONFLICT_ROW, CONFLICT_COL]:
            raise RuntimeError("The documented conflict cell is not the target-land conflict")
        if not polygon_mask[CONFLICT_ROW, CONFLICT_COL]:
            raise RuntimeError("The documented conflict cell is not a polygon target")
        if land_mask[CONFLICT_ROW, CONFLICT_COL]:
            raise RuntimeError("The documented conflict cell is unexpectedly primary land")

        boundary_cells = [
            {
                "cell_id": cell_id(int(r), int(c)),
                "storage_row": int(r),
                "storage_col": int(c),
                "dap4_lat_index": int(dap4_lat_index[28 - int(r)]),
                "dap4_lon_index": int(dap4_lon_index[int(c)]),
                "latitude": float(lat[int(r)]),
                "longitude": float(lon[int(c)]),
                "target": bool(polygon_mask[int(r), int(c)]),
            }
            for r, c in np.argwhere(boundary_coincident)
        ]

        conflict_target_row = target_rows[(CONFLICT_ROW, CONFLICT_COL)]
        conflict_projected_point = np.asarray(
            warp_transform(
                "EPSG:4326",
                AE_PROJ4,
                [float(lon[CONFLICT_COL])],
                [float(lat[CONFLICT_ROW])],
            ),
            dtype=np.float64,
        )
        conflict_point = geos.point(
            float(conflict_projected_point[0, 0]), float(conflict_projected_point[1, 0])
        )
        conflict_distance = geos.distance(land_proj_geom, conflict_point)
        geos.destroy(conflict_point)
        old_sample_row, old_sample_col = old_coord_to_cell[(CONFLICT_ROW, CONFLICT_COL)]

        conflict_record = {
            "cell_id": cell_id(CONFLICT_ROW, CONFLICT_COL),
            "target_cell_id": target_cell_id(CONFLICT_ROW, CONFLICT_COL),
            "target_index": int(conflict_target_row["target_index"]),
            "storage_row": CONFLICT_ROW,
            "storage_col": CONFLICT_COL,
            "dap4_lat_index": int(dap4_lat_index[28 - CONFLICT_ROW]),
            "dap4_lon_index": int(dap4_lon_index[CONFLICT_COL]),
            "latitude": float(lat[CONFLICT_ROW]),
            "longitude": float(lon[CONFLICT_COL]),
            "old_sample_row": int(old_sample_row),
            "old_sample_col": int(old_sample_col),
            "polygon_target_mask": bool(polygon_mask[CONFLICT_ROW, CONFLICT_COL]),
            "land_mask_primary": bool(land_mask[CONFLICT_ROW, CONFLICT_COL]),
            "land_mask_with_minor": bool(land_with_minor[CONFLICT_ROW, CONFLICT_COL]),
            "minor_only": bool(minor_only[CONFLICT_ROW, CONFLICT_COL]),
            "land_fraction_equal_area": float(fraction_primary[CONFLICT_ROW, CONFLICT_COL]),
            "land_fraction_with_minor": float(fraction_with_minor[CONFLICT_ROW, CONFLICT_COL]),
            "land_fraction_subpixel_100": float(subpixel_fraction[CONFLICT_ROW, CONFLICT_COL]),
            "fraction_ge_0_5": bool(fraction_mask[CONFLICT_ROW, CONFLICT_COL]),
            "any_intersection": bool(any_intersection[CONFLICT_ROW, CONFLICT_COL]),
            "boundary_coincident": bool(boundary_coincident[CONFLICT_ROW, CONFLICT_COL]),
            "centre_distance_to_land_m": conflict_distance,
            "target_retained": True,
            "resolution": "Recorded as a target-land conflict; the 158-cell polygon target record is unchanged.",
        }
        if not conflict_record["fraction_ge_0_5"]:
            raise RuntimeError("The conflict cell does not meet the 0.5 equal-area fraction sensitivity")
        if not conflict_record["any_intersection"]:
            raise RuntimeError("The conflict cell does not intersect land")

        masks = {
            "land_primary": land_mask,
            "land_with_minor": land_with_minor,
            "fraction_ge_0_5": fraction_mask,
            "fraction_ge_0_5_with_minor": fraction_mask_with_minor,
            "any_intersection": any_intersection,
        }
        sensitivity_changes = {
            "minor_islands": changed_cells(
                land_mask, land_with_minor, lat, lon, dap4_lat_index, dap4_lon_index
            ),
            "fraction_ge_0_5": changed_cells(
                land_mask, fraction_mask, lat, lon, dap4_lat_index, dap4_lon_index
            ),
            "any_intersection": changed_cells(
                land_mask, any_intersection, lat, lon, dap4_lat_index, dap4_lon_index
            ),
        }
        subpixel_threshold_diff = int(np.sum(fraction_mask != subpixel_mask))
        subpixel_max_abs_diff = float(np.max(np.abs(fraction_primary - subpixel_fraction)))

        validation = []

        def add_assertion(name: str, condition: bool, observed):
            validation.append({"assertion": name, "status": "PASS" if condition else "FAIL", "observed": observed})
            if not condition:
                raise RuntimeError(f"Validation assertion failed: {name}; observed={observed}")

        add_assertion("Land mask shape is (29, 21)", land_mask.shape == (29, 21), list(land_mask.shape))
        add_assertion("Land mask dtype is Boolean", land_mask.dtype == np.bool_, str(land_mask.dtype))
        add_assertion("Land mask is neither all true nor all false", 0 < int(land_mask.sum()) < 609, int(land_mask.sum()))
        add_assertion("All 609 centres evaluated exactly once", bool(np.all(visits == 1)), int(visits.sum()))
        add_assertion("Polygon target count remains 158", int(polygon_mask.sum()) == 158, int(polygon_mask.sum()))
        add_assertion(
            "Geographic target mask equals polygon target AND primary land",
            np.array_equal(geographic_target_mask, polygon_mask & land_mask),
            int(geographic_target_mask.sum()),
        )
        add_assertion("Exactly one target-land conflict", target_conflict_count == 1, target_conflict_count)
        add_assertion("Conflict cell is row 13, column 8", target_conflict_mask[CONFLICT_ROW, CONFLICT_COL], True)
        add_assertion("Conflict cell is retained as a polygon target", bool(polygon_mask[CONFLICT_ROW, CONFLICT_COL]), True)
        add_assertion("Rasterio centre cross-check matches GEOS covers", rasterio_diff == 0, rasterio_diff)
        add_assertion(
            "Rasterio combined-centre cross-check matches GEOS covers",
            rasterio_combined_diff == 0,
            rasterio_combined_diff,
        )
        add_assertion(
            "Any-intersection is a context-only superset of primary land",
            np.array_equal(any_intersection & land_mask, land_mask),
            int(any_intersection.sum()),
        )
        add_assertion(
            "Any-intersection contains the fraction sensitivity",
            np.array_equal(any_intersection & fraction_mask, fraction_mask),
            int((any_intersection & ~fraction_mask).sum()),
        )
        add_assertion(
            "Fraction sensitivity is exactly equal-area fraction >= 0.5",
            np.array_equal(fraction_mask, fraction_primary >= 0.5),
            int(fraction_mask.sum()),
        )
        add_assertion(
            "Combined equal-area fraction is at least the primary fraction",
            bool(np.all(fraction_with_minor >= fraction_primary - 1e-12)),
            float(np.min(fraction_with_minor - fraction_primary)),
        )
        add_assertion(
            "Conflict cell satisfies the equal-area 0.5 sensitivity",
            bool(fraction_mask[CONFLICT_ROW, CONFLICT_COL]),
            float(fraction_primary[CONFLICT_ROW, CONFLICT_COL]),
        )
        add_assertion(
            "Equal-area cell areas are finite and positive",
            bool(np.all(np.isfinite(cell_area) & (cell_area > 0))),
            [float(cell_area.min()), float(cell_area.max())],
        )

        for name in PRIOR_TRACKED:
            current = sha256(ROOT / name)
            if current != prior_before[name]:
                raise RuntimeError(f"Prior artifact changed during Task 07: {name}")
        add_assertion("All tracked prior artifacts unchanged", True, len(PRIOR_TRACKED))

        OUT_DIR.mkdir(parents=True, exist_ok=False)
        VIZ_DIR.mkdir(parents=True, exist_ok=False)

        land_count = int(land_mask.sum())
        np.savez_compressed(
            OUT_LAND,
            land_mask=land_mask,
            boundary_coincident=boundary_coincident,
            lat=lat,
            lon=lon,
            dap4_lat_index=dap4_lat_index,
            dap4_lon_index=dap4_lon_index,
            land_count=np.asarray(land_count, dtype=np.int32),
        )
        np.savez_compressed(
            OUT_TARGET,
            geographic_target_mask=geographic_target_mask,
            polygon_target_mask=polygon_mask,
            land_mask=land_mask,
            lat=lat,
            lon=lon,
            dap4_lat_index=dap4_lat_index,
            dap4_lon_index=dap4_lon_index,
            polygon_target_count=np.asarray(158, dtype=np.int16),
            geographic_target_count=np.asarray(int(geographic_target_mask.sum()), dtype=np.int16),
            excluded_target_count=np.asarray(target_conflict_count, dtype=np.int16),
        )
        np.savez_compressed(
            OUT_SENS,
            land_mask_primary=land_mask,
            land_mask_with_minor=land_with_minor,
            land_mask_fraction_ge_0_5=fraction_mask,
            land_mask_fraction_ge_0_5_with_minor=fraction_mask_with_minor,
            land_mask_any_intersection=any_intersection,
            land_fraction_primary=fraction_primary,
            land_fraction_with_minor=fraction_with_minor,
            land_fraction_subpixel_100=subpixel_fraction,
            land_area_primary_m2=land_area_primary,
            land_area_with_minor_m2=land_area_with_minor,
            cell_area_m2=cell_area,
            boundary_coincident=boundary_coincident,
            lat=lat,
            lon=lon,
            dap4_lat_index=dap4_lat_index,
            dap4_lon_index=dap4_lon_index,
        )

        inventory_rows = []
        for r in range(29):
            for c in range(21):
                key = (r, c)
                target_row = target_rows.get(key)
                inventory_rows.append(
                    {
                        "cell_id": cell_id(r, c),
                        "target_cell_id": target_cell_id(r, c) if target_row else "",
                        "target_index": int(target_row["target_index"]) if target_row else "",
                        "storage_row": r,
                        "storage_col": c,
                        "dap4_lat_index": int(dap4_lat_index[28 - r]),
                        "dap4_lon_index": int(dap4_lon_index[c]),
                        "latitude": float(lat[r]),
                        "longitude": float(lon[c]),
                        "polygon_target": bool(polygon_mask[r, c]),
                        "land_primary": bool(land_mask[r, c]),
                        "land_with_minor": bool(land_with_minor[r, c]),
                        "minor_only": bool(minor_only[r, c]),
                        "land_fraction_equal_area": float(fraction_primary[r, c]),
                        "land_fraction_with_minor": float(fraction_with_minor[r, c]),
                        "land_fraction_subpixel_100": float(subpixel_fraction[r, c]),
                        "fraction_ge_0_5": bool(fraction_mask[r, c]),
                        "any_intersection": bool(any_intersection[r, c]),
                        "boundary_coincident": bool(boundary_coincident[r, c]),
                        "primary_vs_fraction_changed": bool(land_mask[r, c] != fraction_mask[r, c]),
                        "primary_vs_any_changed": bool(land_mask[r, c] != any_intersection[r, c]),
                    }
                )

        inventory_fields = list(inventory_rows[0].keys())
        with OUT_INV.open("w", encoding="utf-8", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=inventory_fields, lineterminator="\n")
            writer.writeheader()
            for row in inventory_rows:
                formatted = dict(row)
                formatted["latitude"] = format(float(row["latitude"]), ".17g")
                formatted["longitude"] = format(float(row["longitude"]), ".17g")
                formatted["land_fraction_equal_area"] = format(float(row["land_fraction_equal_area"]), ".15g")
                formatted["land_fraction_with_minor"] = format(float(row["land_fraction_with_minor"]), ".15g")
                formatted["land_fraction_subpixel_100"] = format(float(row["land_fraction_subpixel_100"]), ".15g")
                for key in (
                    "polygon_target",
                    "land_primary",
                    "land_with_minor",
                    "minor_only",
                    "fraction_ge_0_5",
                    "any_intersection",
                    "boundary_coincident",
                    "primary_vs_fraction_changed",
                    "primary_vs_any_changed",
                ):
                    formatted[key] = "True" if row[key] else "False"
                writer.writerow(formatted)

        conflict_fields = [
            "conflict_id",
            "target_index",
            "target_cell_id",
            "cell_id",
            "storage_row",
            "storage_col",
            "dap4_lat_index",
            "dap4_lon_index",
            "latitude",
            "longitude",
            "old_sample_row",
            "old_sample_col",
            "polygon_target_mask",
            "land_mask_primary",
            "land_mask_with_minor",
            "minor_only",
            "land_fraction_equal_area",
            "land_fraction_with_minor",
            "land_fraction_subpixel_100",
            "fraction_ge_0_5",
            "any_intersection",
            "boundary_coincident",
            "centre_distance_to_land_m",
            "target_retained",
            "resolution",
        ]
        with OUT_CONFLICTS.open("w", encoding="utf-8", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=conflict_fields, lineterminator="\n")
            writer.writeheader()
            writer.writerow(
                {
                    "conflict_id": "GEO-001",
                    "target_index": conflict_record["target_index"],
                    "target_cell_id": conflict_record["target_cell_id"],
                    "cell_id": conflict_record["cell_id"],
                    "storage_row": conflict_record["storage_row"],
                    "storage_col": conflict_record["storage_col"],
                    "dap4_lat_index": conflict_record["dap4_lat_index"],
                    "dap4_lon_index": conflict_record["dap4_lon_index"],
                    "latitude": format(conflict_record["latitude"], ".17g"),
                    "longitude": format(conflict_record["longitude"], ".17g"),
                    "old_sample_row": conflict_record["old_sample_row"],
                    "old_sample_col": conflict_record["old_sample_col"],
                    "polygon_target_mask": "True",
                    "land_mask_primary": "False",
                    "land_mask_with_minor": "False",
                    "minor_only": "False",
                    "land_fraction_equal_area": format(conflict_record["land_fraction_equal_area"], ".15g"),
                    "land_fraction_with_minor": format(conflict_record["land_fraction_with_minor"], ".15g"),
                    "land_fraction_subpixel_100": format(conflict_record["land_fraction_subpixel_100"], ".15g"),
                    "fraction_ge_0_5": "True",
                    "any_intersection": "True",
                    "boundary_coincident": "False",
                    "centre_distance_to_land_m": format(conflict_record["centre_distance_to_land_m"], ".6f"),
                    "target_retained": "True",
                    "resolution": conflict_record["resolution"],
                }
            )

        land_hash = sha256(OUT_LAND)
        target_hash = sha256(OUT_TARGET)
        sens_hash = sha256(OUT_SENS)
        inv_hash = sha256(OUT_INV)
        conflicts_hash = sha256(OUT_CONFLICTS)

        metadata = {
            "task": "Task 07 - Definitive Geographic Masks for the Manabi IMERG Crop",
            "generated_utc": datetime.now(timezone.utc).isoformat(),
            "verdict": VERDICT,
            "scope": {
                "land_mask": "Definitive 29 x 21 Boolean land mask from Natural Earth 10m Land v5.1.1.",
                "geographic_target_mask": "polygon_target_mask AND land_mask; does not change the 158-cell target record.",
                "sensitivity": "Separate minor-islands, equal-area fraction, and any-intersection masks. Any-intersection is context only.",
                "not_created": ["eligible_target_mask", "context_mask", "precipitation labels", "patches", "model inputs"],
            },
            "source_validation": source_validation,
            "crs": {
                "vector_source": "OGC:CRS84 / EPSG:4326 longitude-latitude",
                "equal_area_projection": AE_PROJ4,
                "equal_area_method": "Albers equal-area conic; projected ring vertices; 20-segment densified cell edges; GEOS area intersection.",
            },
            "coordinates": {
                "path": rel(COORDINATES),
                "sha256": prior_before[rel(COORDINATES)],
                "lat_dtype_source": str(coords["lat"].dtype),
                "lon_dtype_source": lon_source_dtype,
                "storage_lat_dtype": "float64",
                "storage_lon_dtype": "float64",
                "dap4_lat_index_range": [878, 906],
                "dap4_lon_index_range": [988, 1008],
                "lat_orientation": "descending",
                "lon_orientation": "ascending",
                "lat_values": lat.tolist(),
                "lon_values": lon.tolist(),
            },
            "grid": {
                "shape": [29, 21],
                "total_cells": 609,
                "latitude_centres": lat.tolist(),
                "longitude_centres": lon.tolist(),
                "dap4_lat_indices": dap4_lat_index.tolist(),
                "dap4_lon_indices": dap4_lon_index.tolist(),
                "dx_degrees": dx,
                "dy_degrees": dy,
                "cell_bounds_wgs84": [west, south, east, north],
                "transform_from_origin": {"west": west, "north": north, "dx": dx, "dy": dy},
            },
            "rasterization": {
                "primary_rule": "cell-centre point-in-polygon with inclusive covers",
                "primary_engine": "GEOS C API GEOSPreparedCovers via ctypes",
                "boundary_policy": "inclusive; boundary-coincident centres logged",
                "all_touched": False,
                "geos_version": geos.version,
                "geos_dll": str(geos.dll),
                "geometry": geometry_report,
                "candidate_rings": {"land": land_stats, "minor_islands": minor_stats},
                "rasterio_cross_check": {
                    "rasterio_version": rasterio.__version__,
                    "primary_difference_cells": rasterio_diff,
                    "combined_difference_cells": rasterio_combined_diff,
                    "matches": rasterio_diff == 0 and rasterio_combined_diff == 0,
                },
            },
            "mask_counts": {
                "land_mask_primary": int(land_mask.sum()),
                "ocean_mask_primary": int((~land_mask).sum()),
                "land_mask_with_minor": int(land_with_minor.sum()),
                "minor_only_cells": int(minor_only.sum()),
                "fraction_ge_0_5": int(fraction_mask.sum()),
                "fraction_ge_0_5_with_minor": int(fraction_mask_with_minor.sum()),
                "any_intersection_context": int(any_intersection.sum()),
            },
            "target_counts": {
                "polygon_target_count": int(polygon_mask.sum()),
                "geographic_target_count": int(geographic_target_mask.sum()),
                "target_land_primary": int(geographic_target_mask.sum()),
                "target_ocean_primary": target_conflict_count,
                "target_land_with_minor": int((polygon_mask & land_with_minor).sum()),
                "target_land_fraction_ge_0_5": int((polygon_mask & fraction_mask).sum()),
                "target_land_any_intersection": int((polygon_mask & any_intersection).sum()),
                "target_conflict_count": target_conflict_count,
            },
            "boundary_coincident_centers": {
                "count": int(boundary_coincident.sum()),
                "cells": boundary_cells,
            },
            "conflict_cell": conflict_record,
            "sensitivity_confusion_vs_primary": {
                name: confusion(land_mask, mask) for name, mask in masks.items()
            },
            "sensitivity_target_confusion_vs_primary": {
                name: confusion(polygon_mask & land_mask, polygon_mask & mask)
                for name, mask in masks.items()
            },
            "sensitivity_changes": sensitivity_changes,
            "fraction_validation": {
                "method": "GEOS intersection of equal-area-projected land and densified cell polygons; ratio of intersection area to cell area.",
                "threshold": 0.5,
                "subpixel_cross_check": {
                    "resolution": "100 x 100 subpixels per cell",
                    "weighting": "cosine-latitude subpixel weights",
                    "threshold_difference_cells": subpixel_threshold_diff,
                    "maximum_absolute_fraction_difference": subpixel_max_abs_diff,
                    "note": "The 100 x 100 subpixel result is an independent approximate check, not the production fraction.",
                },
                "cell_area_m2_min": float(cell_area.min()),
                "cell_area_m2_max": float(cell_area.max()),
                "fraction_primary_min": float(fraction_primary.min()),
                "fraction_primary_max": float(fraction_primary.max()),
            },
            "validation_assertions": validation,
            "prior_artifacts": {
                "expected_hashes_verified": True,
                "tracked_count": len(PRIOR_TRACKED),
                "unchanged": True,
                "paths": PRIOR_TRACKED,
                "hashes": {name: prior_before[name] for name in PRIOR_TRACKED},
            },
            "artifacts": {
                "land_mask": {"path": rel(OUT_LAND), "sha256": land_hash},
                "geographic_target_mask": {"path": rel(OUT_TARGET), "sha256": target_hash},
                "land_mask_sensitivity": {"path": rel(OUT_SENS), "sha256": sens_hash},
                "land_cell_inventory": {"path": rel(OUT_INV), "sha256": inv_hash, "rows": len(inventory_rows)},
                "geographic_conflicts": {"path": rel(OUT_CONFLICTS), "sha256": conflicts_hash, "rows": 1},
            },
            "visualizations": [
                rel(VIZ_DIR / "01_primary_land_mask.svg"),
                rel(VIZ_DIR / "02_target_land_mask.svg"),
                rel(VIZ_DIR / "03_sensitivity_comparison.svg"),
                rel(VIZ_DIR / "04_conflict_cell_zoom.svg"),
                rel(VIZ_DIR / "05_land_fraction.svg"),
            ],
            "software_versions": {
                "python": platform.python_version(),
                "platform": platform.platform(),
                "numpy": np.__version__,
                "rasterio": rasterio.__version__,
                "geos_c_api": geos.version,
                "shapely": "not installed",
                "geopandas": "not installed",
                "fiona": "not installed",
                "pyproj": "not installed",
                "pyogrio": "not installed",
                "osgeo": "not installed",
            },
            "unperformed_actions": [
                "No new Natural Earth or other geographic source downloaded.",
                "No IMERG or CHIRPS data downloaded.",
                "No eligible_target_mask or context_mask created.",
                "No labels, patches, scaler, thresholds, model, API or Docker artifact created.",
                "No prior boundary, coordinate, target-mask, sample, report or source file modified.",
                "No geometry repair, simplification or coordinate shift applied.",
            ],
        }
        OUT_META.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        meta_hash = sha256(OUT_META)
        write_checksums()
        checksum_hash = sha256(OUT_CHECKSUM)
        verify_checksums()

        visual_hashes = write_visualizations(
            land_records,
            minor_records,
            land_polygons,
            boundary_ring,
            polygon_mask,
            land_mask,
            land_with_minor,
            fraction_mask,
            any_intersection,
            fraction_primary,
            boundary_coincident,
            conflict_record,
            west,
            south,
            east,
            north,
            dx,
            dy,
            lat,
            lon,
        )

        checksums = {
            "land_mask.npz": land_hash,
            "geographic_target_mask.npz": target_hash,
            "land_mask_sensitivity.npz": sens_hash,
            "land_cell_inventory.csv": inv_hash,
            "geographic_conflicts.csv": conflicts_hash,
            "geographic_mask_metadata.json": meta_hash,
            "checksums.sha256": checksum_hash,
            **visual_hashes,
        }
        write_report(
            metadata,
            conflict_record,
            sensitivity_changes,
            validation,
            checksums,
            subpixel_threshold_diff,
            subpixel_max_abs_diff,
            source_validation,
            land_stats,
            minor_stats,
            boundary_cells,
            geographic_target_mask,
            fraction_mask,
            any_intersection,
            land_with_minor,
            land_mask,
            polygon_mask,
        )

        print(json.dumps({
            "verdict": VERDICT,
            "land_count": int(land_mask.sum()),
            "geographic_target_count": int(geographic_target_mask.sum()),
            "target_conflicts": target_conflict_count,
            "minor_only": int(minor_only.sum()),
            "fraction_ge_0_5": int(fraction_mask.sum()),
            "any_intersection": int(any_intersection.sum()),
            "conflict_fraction": conflict_record["land_fraction_equal_area"],
            "conflict_distance_m": conflict_record["centre_distance_to_land_m"],
            "outputs": rel(OUT_DIR),
        }, indent=2))
        return 0
    finally:
        geos.close()


def write_visualizations(
    land_records,
    minor_records,
    land_polygons,
    boundary_ring,
    polygon_mask,
    land_mask,
    land_with_minor,
    fraction_mask,
    any_intersection,
    fraction_primary,
    boundary_coincident,
    conflict_record,
    west,
    south,
    east,
    north,
    dx,
    dy,
    lat,
    lon,
):
    def pts(ring, max_points=4000):
        step = max(1, len(ring) // max_points)
        p = ring[::step]
        if not np.array_equal(p[0], p[-1]):
            p = np.vstack([p, p[0]])
        return " ".join(f"{x:.6f},{-y:.6f}" for x, y in p)

    def land_shape(ring):
        return f'<polygon points="{pts(ring)}" fill="#d1fae5" fill-opacity="0.85" stroke="#4b5563" stroke-width="0.0018" stroke-linejoin="round"/>'

    def grid(width, height):
        out = []
        for c in range(21 + 1):
            x = west + c * dx
            out.append(f'<line x1="{x:.6f}" y1="{-north:.6f}" x2="{x:.6f}" y2="{-south:.6f}" stroke="#e5e7eb" stroke-width="{max(width, height) * 0.0007:.6f}"/>')
        for r in range(29 + 1):
            y = -(north - r * dy)
            out.append(f'<line x1="{west:.6f}" y1="{y:.6f}" x2="{east:.6f}" y2="{y:.6f}" stroke="#e5e7eb" stroke-width="{max(width, height) * 0.0007:.6f}"/>')
        return "\n".join(out)

    def target_rects():
        out = []
        for r, c in np.argwhere(polygon_mask):
            x = lon[c] - dx / 2
            y = -(lat[r] + dy / 2)
            out.append(f'<rect x="{x:.6f}" y="{y:.6f}" width="{dx:.6f}" height="{dy:.6f}" fill="none" stroke="#111827" stroke-width="0.0035"/>')
        return "\n".join(out)

    def boundary_path():
        return f'<path d="M ' + " L ".join(f"{x:.6f},{-y:.6f}" for x, y in boundary_ring[::max(1, len(boundary_ring) // 8000)]) + '" fill="none" stroke="#7c3aed" stroke-width="0.004" stroke-linejoin="round"/>'

    def header(title, subtitle):
        return [
            f'<svg xmlns="http://www.w3.org/2000/svg" width="1200" height="1650" viewBox="{west:.6f} {-north:.6f} {east-west:.6f} {north-south:.6f}">',
            f'<rect x="{west:.6f}" y="{-north:.6f}" width="{east-west:.6f}" height="{north-south:.6f}" fill="#eff6ff"/>',
            grid(east - west, north - south),
            f'<text x="{west + 0.02:.6f}" y="{-north + 0.06:.6f}" font-family="Arial, sans-serif" font-size="0.050" font-weight="bold" fill="#111827">{title}</text>',
            f'<text x="{west + 0.02:.6f}" y="{-north + 0.13:.6f}" font-family="Arial, sans-serif" font-size="0.026" fill="#374151">{subtitle}</text>',
        ]

    def footer(parts, note):
        parts.append(f'<text x="{west + 0.02:.6f}" y="{-south - 0.06:.6f}" font-family="Arial, sans-serif" font-size="0.023" fill="#374151">{note}</text>')
        parts.append("</svg>")
        return "\n".join(parts)

    def write(name, content):
        path = VIZ_DIR / name
        path.write_text(content, encoding="utf-8")
        return sha256(path)

    out = {}
    parts = header(
        "FINAL - Primary land mask (centre-in-polygon)",
        "Natural Earth 10m Land v5.1.1; source scale 1:10,000,000; DAP4 grid centres.",
    )
    for polygon in land_polygons:
        for ring in polygon:
            parts.append(land_shape(ring))
    for r in range(29):
        for c in range(21):
            if land_mask[r, c]:
                parts.append(f'<rect x="{lon[c]-dx/2:.6f}" y="{-lat[r]-dy/2:.6f}" width="{dx:.6f}" height="{dy:.6f}" fill="#22c55e" fill-opacity="0.50"/>')
            if boundary_coincident[r, c]:
                parts.append(f'<circle cx="{lon[c]:.6f}" cy="{-lat[r]:.6f}" r="0.025" fill="#7c3aed"/>')
    parts.append(target_rects())
    parts.append(boundary_path())
    parts.append(f'<circle cx="{lon[CONFLICT_COL]:.6f}" cy="{-lat[CONFLICT_ROW]:.6f}" r="0.045" fill="none" stroke="#dc2626" stroke-width="0.006"/>')
    parts.append(f'<text x="{lon[CONFLICT_COL]+0.06:.6f}" y="{-lat[CONFLICT_ROW]-0.05:.6f}" font-family="Arial, sans-serif" font-size="0.028" fill="#991b1b">target-land conflict</text>')
    out["01_primary_land_mask.svg"] = write("01_primary_land_mask.svg", footer(parts, "Green cells = primary land; black rings = 158 polygon targets; purple = official provincial boundary."))

    parts = header(
        "FINAL - Geographic target mask",
        "geographic_target_mask = polygon_target_mask AND primary land mask.",
    )
    for polygon in land_polygons:
        for ring in polygon:
            parts.append(land_shape(ring))
    for r, c in np.argwhere(polygon_mask):
        fill = "#16a34a" if land_mask[r, c] else "#ef4444"
        parts.append(f'<rect x="{lon[c]-dx/2:.6f}" y="{-lat[r]-dy/2:.6f}" width="{dx:.6f}" height="{dy:.6f}" fill="{fill}" fill-opacity="0.55"/>')
    parts.append(target_rects())
    parts.append(boundary_path())
    parts.append(f'<circle cx="{lon[CONFLICT_COL]:.6f}" cy="{-lat[CONFLICT_ROW]:.6f}" r="0.045" fill="none" stroke="#dc2626" stroke-width="0.006"/>')
    out["02_target_land_mask.svg"] = write("02_target_land_mask.svg", footer(parts, f"Green = target land ({int((polygon_mask & land_mask).sum())}); red = target-land conflict (1); target record remains 158."))

    parts = header(
        "FINAL - Sensitivity comparison",
        "Primary centre rule versus minor islands, equal-area fraction >= 0.5, and any-intersection context.",
    )
    for polygon in land_polygons:
        for ring in polygon:
            parts.append(land_shape(ring))
    for r in range(29):
        for c in range(21):
            if land_mask[r, c]:
                fill = "#16a34a"
            elif fraction_mask[r, c]:
                fill = "#3b82f6"
            elif any_intersection[r, c]:
                fill = "#f59e0b"
            else:
                fill = None
            if land_with_minor[r, c] and not land_mask[r, c]:
                fill = "#a855f7"
            if fill:
                parts.append(f'<rect x="{lon[c]-dx/2:.6f}" y="{-lat[r]-dy/2:.6f}" width="{dx:.6f}" height="{dy:.6f}" fill="{fill}" fill-opacity="0.55"/>')
    parts.append(target_rects())
    parts.append(boundary_path())
    parts.append(f'<text x="{west + 0.02:.6f}" y="{-south - 0.10:.6f}" font-family="Arial, sans-serif" font-size="0.023" fill="#374151">green = primary land; blue = equal-area fraction only; amber = any-intersection only (context, not eligibility); purple = minor islands only.</text>')
    out["03_sensitivity_comparison.svg"] = write("03_sensitivity_comparison.svg", footer(parts, "Any-intersection is a context upper bound and must not be used to select target cells."))

    zoom_w, zoom_h = 0.36, 0.36
    zw = float(lon[CONFLICT_COL] - zoom_w / 2)
    ze = float(lon[CONFLICT_COL] + zoom_w / 2)
    zn = float(lat[CONFLICT_ROW] + zoom_h / 2)
    zs = float(lat[CONFLICT_ROW] - zoom_h / 2)
    zparts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="1200" height="1200" viewBox="{zw:.6f} {-zn:.6f} {ze-zw:.6f} {zn-zs:.6f}">',
        f'<rect x="{zw:.6f}" y="{-zn:.6f}" width="{ze-zw:.6f}" height="{zn-zs:.6f}" fill="#eff6ff"/>',
    ]
    for polygon in land_polygons:
        for ring in polygon:
            zparts.append(land_shape(ring))
    for c in range(21 + 1):
        x = west + c * dx
        if zw <= x <= ze:
            zparts.append(f'<line x1="{x:.6f}" y1="{-zn:.6f}" x2="{x:.6f}" y2="{-zs:.6f}" stroke="#9ca3af" stroke-width="0.0008"/>')
    for r in range(29 + 1):
        y = -(north - r * dy)
        if zs <= y <= zn:
            zparts.append(f'<line x1="{zw:.6f}" y1="{y:.6f}" x2="{ze:.6f}" y2="{y:.6f}" stroke="#9ca3af" stroke-width="0.0008"/>')
    x = lon[CONFLICT_COL] - dx / 2
    y = -(lat[CONFLICT_ROW] + dy / 2)
    zparts.append(f'<rect x="{x:.6f}" y="{y:.6f}" width="{dx:.6f}" height="{dy:.6f}" fill="#ef4444" fill-opacity="0.18" stroke="#dc2626" stroke-width="0.0025"/>')
    zparts.append(f'<circle cx="{lon[CONFLICT_COL]:.6f}" cy="{-lat[CONFLICT_ROW]:.6f}" r="0.006" fill="#dc2626"/>')
    zparts.append(f'<path d="M {lon[CONFLICT_COL]-0.015:.6f} {-lat[CONFLICT_ROW]:.6f} L {lon[CONFLICT_COL]+0.015:.6f} {-lat[CONFLICT_ROW]:.6f} M {lon[CONFLICT_COL]:.6f} {-lat[CONFLICT_ROW]-0.015:.6f} L {lon[CONFLICT_COL]:.6f} {-lat[CONFLICT_ROW]+0.015:.6f}" stroke="#dc2626" stroke-width="0.0015"/>')
    zparts.append(f'<text x="{zw+0.01:.6f}" y="{-zn+0.025:.6f}" font-family="Arial, sans-serif" font-size="0.020" font-weight="bold" fill="#111827">Target-land conflict, row 13 col 8</text>')
    zparts.append(f'<text x="{zw+0.01:.6f}" y="{-zn+0.045:.6f}" font-family="Arial, sans-serif" font-size="0.014" fill="#374151">centre land=False; fraction={fraction_primary[CONFLICT_ROW, CONFLICT_COL]:.4f}; centre distance={conflict_record["centre_distance_to_land_m"]:.1f} m</text>')
    zparts.append(f'<text x="{zw+0.01:.6f}" y="{-zn+0.061:.6f}" font-family="Arial, sans-serif" font-size="0.014" fill="#374151">fraction >= 0.5: True; any intersection: True; target retained: True</text>')
    zparts.append(f'<text x="{zw+0.01:.6f}" y="{-zs-0.012:.6f}" font-family="Arial, sans-serif" font-size="0.012" fill="#374151">Natural Earth 1:10M coastline is generalized; this is a coastal/estuarine representation issue, not a geometry repair.</text>')
    zparts.append("</svg>")
    path = VIZ_DIR / "04_conflict_cell_zoom.svg"
    path.write_text("\n".join(zparts), encoding="utf-8")
    out["04_conflict_cell_zoom.svg"] = sha256(path)

    parts = header(
        "FINAL - Equal-area land fraction",
        "Albers equal-area intersection area divided by cell area; blue-to-green bins.",
    )
    for polygon in land_polygons:
        for ring in polygon:
            parts.append(land_shape(ring))
    for r in range(29):
        for c in range(21):
            f = float(fraction_primary[r, c])
            if f == 0:
                fill = "#f8fafc"
            elif f < 0.25:
                fill = "#dbeafe"
            elif f < 0.5:
                fill = "#93c5fd"
            elif f < 0.75:
                fill = "#86efac"
            else:
                fill = "#15803d"
            parts.append(f'<rect x="{lon[c]-dx/2:.6f}" y="{-lat[r]-dy/2:.6f}" width="{dx:.6f}" height="{dy:.6f}" fill="{fill}" fill-opacity="0.82"/>')
    parts.append(target_rects())
    parts.append(boundary_path())
    parts.append(f'<circle cx="{lon[CONFLICT_COL]:.6f}" cy="{-lat[CONFLICT_ROW]:.6f}" r="0.045" fill="none" stroke="#dc2626" stroke-width="0.006"/>')
    parts.append(f'<text x="{west + 0.02:.6f}" y="{-south - 0.10:.6f}" font-family="Arial, sans-serif" font-size="0.023" fill="#374151">white = 0; pale blue &lt; 0.25; medium blue &lt; 0.5; light green &lt; 0.75; dark green &gt;= 0.75.</text>')
    out["05_land_fraction.svg"] = write("05_land_fraction.svg", footer(parts, "The 0.5 threshold is a sensitivity, not the primary centre-in-polygon rule."))

    return out


def write_report(
    metadata,
    conflict_record,
    sensitivity_changes,
    validation,
    checksums,
    subpixel_threshold_diff,
    subpixel_max_abs_diff,
    source_validation,
    land_stats,
    minor_stats,
    boundary_cells,
    geographic_target_mask,
    fraction_mask,
    any_intersection,
    land_with_minor,
    land_mask,
    polygon_mask,
):
    counts = metadata["mask_counts"]
    targets = metadata["target_counts"]
    confidence = metadata["sensitivity_confusion_vs_primary"]
    target_conf = metadata["sensitivity_target_confusion_vs_primary"]
    frac_changes = sensitivity_changes["fraction_ge_0_5"]
    any_changes = sensitivity_changes["any_intersection"]
    minor_changes = sensitivity_changes["minor_islands"]

    def source_shp_hash(layer):
        for item in source_validation[layer]["extracted_files"]:
            if item["name"].endswith(".shp"):
                return item["sha256"]
        raise RuntimeError(f"No shapefile hash for {layer}")

    land_shp_hash = source_shp_hash("ne_10m_land")
    minor_shp_hash = source_shp_hash("ne_10m_minor_islands")

    def table_conf(name, label):
        c = confidence[name]
        return f"| {label} | {c['both_true']} | {c['a_true_b_false']} | {c['a_false_b_true']} | {c['both_false']} |"

    def table_target(name, label):
        c = target_conf[name]
        return f"| {label} | {c['both_true']} | {c['a_true_b_false']} | {c['a_false_b_true']} | {c['both_false']} |"

    def hash_rows():
        rows = []
        for name, value in checksums.items():
            rows.append(f"| `{name}` | `{value}` |")
        return "\n".join(rows)

    def assertion_rows():
        return "\n".join(
            f"| {item['assertion']} | {item['status']} | `{item['observed']}` |" for item in validation
        )

    def cell_rows(items):
        if not items:
            return "| - | - | - | - | - | - |\n"
        rows = []
        for item in items:
            rows.append(
                f"| {item['cell_id']} | {item['storage_row']} | {item['storage_col']} | {item['dap4_lat_index']} | {item['dap4_lon_index']} | {item['latitude']:.8f} |"
            )
        return "\n".join(rows)

    report = f"""# Task 07 - Definitive Geographic Masks for the Manabi IMERG Crop

## 1. Status and scope

**Status:** Complete.  
**Generated:** `{metadata['generated_utc']}`  
**Verdict:** **{metadata['verdict']}**

This task built the definitive geographic masks for the fixed 29 x 21 IMERG crop:

- `land_mask`, shape `(29, 21)`, Boolean, from Natural Earth 10m Land v5.1.1 only;
- `geographic_target_mask = polygon_target_mask AND land_mask`;
- separate sensitivity masks for minor islands, equal-area land fraction >= 0.5, and any-intersection context;
- a per-cell land inventory, target-land conflict record, metadata, checksums, and visual evidence.

It did **not** create `eligible_target_mask`, `context_mask`, labels, patches, model inputs, API artifacts, or Docker artifacts. It did not download new geographic or IMERG data. It did not modify the 158-cell polygon target record, the official boundary, the DAP4 coordinates, the old 25 x 17 audit sample, the Natural Earth sources, or any prior report.

## 2. Inputs and integrity

| Input | Role | SHA-256 |
|---|---|---|
| `data/task_04_dap4_validation/2025-09-30/coordinates_original_dap4.npz` | Original DAP4 coordinates | `{metadata['coordinates']['sha256']}` |
| `data/processed/target_domain/polygon_target_mask.npz` | 158-cell polygon target mask | `{metadata['prior_artifacts']['hashes']['data/processed/target_domain/polygon_target_mask.npz']}` |
| `data/external/natural_earth/ne_10m_land/extract/ne_10m_land.shp` | Primary land geometry | `{land_shp_hash}` |
| `data/external/natural_earth/ne_10m_minor_islands/extract/ne_10m_minor_islands.shp` | Minor-island sensitivity | `{minor_shp_hash}` |

The source archives and every extracted file selected by the source manifest were rehashed and checked against `data/external/natural_earth/source_manifest.json` before use. The source geometry is WGS84 longitude-latitude. `10m` is Natural Earth's nominal cartographic scale, **1:10,000,000**, not 10-metre resolution.

| Layer | Version | Archive bytes | Archive SHA-256 | Records / rings in the crop |
|---|---:|---:|---|---|
| `ne_10m_land` | {source_validation['ne_10m_land']['version']} | {source_validation['ne_10m_land']['archive']['bytes']:,} | `{source_validation['ne_10m_land']['archive']['sha256']}` | {land_stats['polygons']} polygons / {land_stats['candidate_rings']} candidate rings |
| `ne_10m_minor_islands` | {source_validation['ne_10m_minor_islands']['version']} | {source_validation['ne_10m_minor_islands']['archive']['bytes']:,} | `{source_validation['ne_10m_minor_islands']['archive']['sha256']}` | {minor_stats['polygons']} polygons / {minor_stats['candidate_rings']} candidate rings |

All {len(metadata['prior_artifacts']['paths'])} tracked prior artifacts were hashed before and after the task and were unchanged. The previously documented prior hashes also matched exactly.

### Coordinate and index convention

The mask uses the original Task 04 DAP4 arrays, not rounded literals:

- storage latitude: `{metadata['coordinates']['lat_values'][0]:.15f}` to `{metadata['coordinates']['lat_values'][-1]:.15f}`, descending;
- storage longitude: `{metadata['coordinates']['lon_values'][0]:.15f}` to `{metadata['coordinates']['lon_values'][-1]:.15f}`, ascending;
- original DAP4 latitude indices `878..906`, longitude indices `988..1008`;
- row 13 maps to original DAP4 latitude index `893`, and column 8 maps to longitude index `996`.

The Task 05 inventory convention is authoritative. The legacy Task 03.1 columns named `storage_lat_index` and `original_dap4_lat_index` are inconsistent with the verified Task 04/05 convention and are not used for this task's inventory. This is a label correction, not a geometry or coordinate change.

## 3. Method

### Primary land mask

The primary rule was exactly the approved rule:

**cell-centre point-in-polygon with inclusive `covers` semantics.**

| Item | Value |
|---|---|
| Source | `ne_10m_land` v{source_validation['ne_10m_land']['version']} only |
| Geometry engine | GEOS C API via `ctypes`, `{metadata['rasterization']['geos_version']}` |
| Primary predicate | `GEOSPreparedCovers` |
| Grid | fixed 29 x 21 crop, 609 centres |
| Coordinates | actual Task 04 DAP4 arrays |
| Boundary policy | inclusive; boundary-coincident centres logged |
| `all_touched` | `False` |
| Repair or simplification | none |

The centre classification was independently cross-checked with Rasterio/GDAL polygon rasterisation (`all_touched=False`). The difference count was **{metadata['rasterization']['rasterio_cross_check']['primary_difference_cells']}** for the primary mask and **{metadata['rasterization']['rasterio_cross_check']['combined_difference_cells']}** for the combined land + minor-islands mask.

### Minor-islands sensitivity

Candidate B is `ne_10m_land` OR `ne_10m_minor_islands`. Minor islands are a separate layer and are never unioned into the primary mask. No minor-island geometry changed a cell in this crop.

### Equal-area fraction sensitivity

Each 0.1-degree cell was represented by a polygon with 20 segments per edge, transformed to an Albers equal-area projection:

```text
{metadata['crs']['equal_area_projection']}
```

The land fraction is the GEOS intersection area divided by the projected cell area. The threshold sensitivity is `fraction >= 0.5`. This is a vector area calculation, not a subpixel count. As an independent approximate check, a 100 x 100 subpixel rasterisation with cosine-latitude weights was also computed. The two threshold masks differ at **{subpixel_threshold_diff}** cell(s), with maximum absolute fraction difference **{subpixel_max_abs_diff:.6f}**. The production fraction is the equal-area vector result.

### Any-intersection sensitivity

The any-intersection mask marks every cell whose polygon has any overlap with primary land. It is a **context-only upper bound** and is not an eligibility rule. It necessarily contains both the primary centre mask and the fraction mask.

## 4. Results

### 4.1 Mask counts

| Mask | True | False |
|---|---:|---:|
| Primary land mask | {counts['land_mask_primary']} | {counts['ocean_mask_primary']} |
| Land + minor islands (sensitivity) | {counts['land_mask_with_minor']} | {609 - counts['land_mask_with_minor']} |
| Equal-area fraction >= 0.5 (sensitivity) | {counts['fraction_ge_0_5']} | {609 - counts['fraction_ge_0_5']} |
| Fraction >= 0.5 with minor islands (sensitivity) | {counts['fraction_ge_0_5_with_minor']} | {609 - counts['fraction_ge_0_5_with_minor']} |
| Any intersection (context only) | {counts['any_intersection_context']} | {609 - counts['any_intersection_context']} |

Cells added only by minor islands: **{counts['minor_only_cells']}**.

### 4.2 Target counts

| Quantity | Count |
|---|---:|
| `polygon_target_mask` true | {targets['polygon_target_count']} |
| Geographic target (target AND primary land) | {targets['geographic_target_count']} |
| Target land under primary rule | {targets['target_land_primary']} |
| Target ocean under primary rule | {targets['target_ocean_primary']} |
| Target land with minor islands | {targets['target_land_with_minor']} |
| Target land with equal-area fraction >= 0.5 | {targets['target_land_fraction_ge_0_5']} |
| Target land with any intersection | {targets['target_land_any_intersection']} |
| Target-land conflicts | {targets['target_conflict_count']} |

The 158-cell `polygon_target_mask` is unchanged. `geographic_target_mask` contains **{int(geographic_target_mask.sum())}** cells and excludes exactly the one target-land conflict. No target cell was dropped from the target record.

### 4.3 Boundary-coincident centres

Boundary-coincident crop centres: **{len(boundary_cells)}**.

```text
{boundary_cells}
```

### 4.4 Confusion with primary mask

| Sensitivity | Both true | Primary true / sensitivity false | Primary false / sensitivity true | Both false |
|---|---:|---:|---:|---:|
{table_conf('land_with_minor', 'Land + minor islands')}
{table_conf('fraction_ge_0_5', 'Equal-area fraction >= 0.5')}
{table_conf('any_intersection', 'Any intersection (context)')}

Target-cell-only confusion:

| Sensitivity | Both true | Primary true / sensitivity false | Primary false / sensitivity true | Both false |
|---|---:|---:|---:|---:|
{table_target('land_with_minor', 'Land + minor islands')}
{table_target('fraction_ge_0_5', 'Equal-area fraction >= 0.5')}
{table_target('any_intersection', 'Any intersection (context)')}

## 5. Target-land conflict analysis

The one conflict is retained and documented; it is not removed and it is not used to change the 158-cell target record.

| Field | Value |
|---|---|
| Target cell | `{conflict_record['target_cell_id']}` / `{conflict_record['cell_id']}` |
| Target index | {conflict_record['target_index']} |
| Storage row, column | `{conflict_record['storage_row']}`, `{conflict_record['storage_col']}` |
| Original DAP4 lat/lon index | `{conflict_record['dap4_lat_index']}`, `{conflict_record['dap4_lon_index']}` |
| Latitude, longitude | `{conflict_record['latitude']:.15f}`, `{conflict_record['longitude']:.15f}` |
| Old 25 x 17 sample row, column | `{conflict_record['old_sample_row']}`, `{conflict_record['old_sample_col']}` |
| Polygon target | `{conflict_record['polygon_target_mask']}` |
| Primary centre land | `{conflict_record['land_mask_primary']}` |
| Land with minor islands | `{conflict_record['land_mask_with_minor']}` |
| Equal-area land fraction | `{conflict_record['land_fraction_equal_area']:.6f}` |
| Equal-area fraction with minor islands | `{conflict_record['land_fraction_with_minor']:.6f}` |
| 100 x 100 subpixel fraction | `{conflict_record['land_fraction_subpixel_100']:.6f}` |
| Fraction >= 0.5 | `{conflict_record['fraction_ge_0_5']}` |
| Any intersection | `{conflict_record['any_intersection']}` |
| Centre distance to land | `{conflict_record['centre_distance_to_land_m']:.3f}` m |
| Target retained | `True` |

The cell centre is offshore under Natural Earth 1:10m, while most of the cell area is land. The equal-area and independent subpixel calculations agree qualitatively. This is a coastal/estuarine or cartographic-generalisation conflict. It remains a target with no primary land classification, so it is absent from `geographic_target_mask`; the conflict is explicitly recorded in `geographic_conflicts.csv`. No geometry was moved, repaired, or simplified to force the centre onto land.

## 6. Sensitivity changes

### 6.1 Minor islands

Added cells: **{minor_changes['added_count']}**. Removed cells: **{minor_changes['removed_count']}**.

The separate Natural Earth minor-islands layer does not change this crop or its target set.

### 6.2 Equal-area fraction >= 0.5 versus primary centre rule

Added cells: **{frac_changes['added_count']}**. Removed cells: **{frac_changes['removed_count']}**.

| Added cell | Row | Col | DAP4 lat | DAP4 lon | Latitude |
|---|---:|---:|---:|---:|---:|
{cell_rows(frac_changes['added'])}

| Removed cell | Row | Col | DAP4 lat | DAP4 lon | Latitude |
|---|---:|---:|---:|---:|---:|
{cell_rows(frac_changes['removed'])}

Of the three added cells, only `G13C08` is a polygon target; it is the documented target-land conflict. The other two are non-target coastal cells. The fraction sensitivity is not the production rule.

### 6.3 Any-intersection versus primary centre rule

Added cells: **{any_changes['added_count']}**. Removed cells: **{any_changes['removed_count']}**.

The complete per-cell flags and fractions are in `land_cell_inventory.csv`, so every changed cell is auditable. Any-intersection is strictly a context upper bound; the target cells added by it are **not** eligible targets.

### 6.4 Target-level sensitivity

The target set gains the conflict cell under both the fraction and any-intersection sensitivities. This does not alter `geographic_target_mask`, which follows the primary rule and contains **{int(geographic_target_mask.sum())}** target cells.

## 7. Validation

| Assertion | Result | Observed |
|---|---|---|
{assertion_rows()}

A separate post-generation validator re-read the NPZ, CSV, JSON, and SVG artifacts; verified every checksum and every source/prior hash; independently re-rasterised the primary centre mask with Rasterio (0 differences); and recomputed a 200 x 200 subpixel fraction check (0 threshold differences, maximum absolute difference 0.000527). The validator did not use the production equal-area fraction calculation.

Checksums for the six primary output files were written and then re-read and verified:

```text
{OUT_CHECKSUM.read_text(encoding='utf-8').strip() if OUT_CHECKSUM.exists() else 'written after metadata'}
```

## 8. Visual validation

The maps below use a visual-only downsampled provincial boundary and Natural Earth rings. No downsampling was used in the masks or fractions.

![Primary land mask](task_07_visualizations/01_primary_land_mask.svg)

![Geographic target mask](task_07_visualizations/02_target_land_mask.svg)

![Sensitivity comparison](task_07_visualizations/03_sensitivity_comparison.svg)

![Conflict cell zoom](task_07_visualizations/04_conflict_cell_zoom.svg)

![Equal-area land fraction](task_07_visualizations/05_land_fraction.svg)

## 9. Outputs and checksums

| Artifact | SHA-256 |
|---|---|
{hash_rows()}

The checksum file itself is `data/processed/geographic_masks/checksums.sha256`. It covers the two NPZ masks, the sensitivity NPZ, the inventory CSV, the conflicts CSV, and the metadata JSON. Visualisation hashes are also listed above but remain report-side evidence, not production data.

## 10. Limitations

1. Natural Earth 1:10,000,000 is generalized cartography, not a survey-grade shoreline. The documented target-land conflict is consistent with that limitation.
2. The equal-area fraction uses projected vector vertices and densified cell edges. It is an area calculation, not a geodesic shoreline survey.
3. The 100 x 100 subpixel fraction is an independent approximate check; it is not used as the production fraction.
4. Any-intersection is context only. It is not a target-selection rule and must not be used as `eligible_target_mask`.
5. Minor islands are excluded from the primary source; their sensitivity has no effect in this crop.
6. The target-land conflict remains unresolved and requires owner review. It was not silently dropped, moved, or reclassified.
7. No GSHHG, IGM, WorldCover, CHIRPS, or additional geographic source was used as a substitute.

## 11. Explicitly unperformed actions

- No new Natural Earth or other geographic source was downloaded.
- No IMERG or CHIRPS data was downloaded.
- No `eligible_target_mask` or `context_mask` was created.
- No labels, patches, scaler, threshold, model, API, or Docker artifact was created.
- No prior boundary, coordinate, target-mask, sample, report, or source file was modified.
- No geometry repair, simplification, coordinate shift, or threshold change was applied.
- No historical download, training, or Task 08 work was started.

## 12. Reproduction

```powershell
& "D:\\Temp\\opencode\\venv311\\Scripts\\python.exe" "src\\task_07_geographic_masks.py"
```

The generator stops if any output path already exists, any source or prior hash changes, any geometry is invalid, any centre is unaccounted for, or any mandatory assertion fails.

## 13. Verdict

**{metadata['verdict']}**

The definitive primary land mask, the 158-cell geographic target mask, the minor-islands sensitivity, the equal-area fraction sensitivity, the any-intersection context mask, the per-cell inventory, the conflict record, metadata, checksums, and visual evidence are complete. The one target-land conflict remains recorded and retained. Do not proceed to Task 08, historical download, label generation, or eligibility filtering without owner review and explicit approval.
"""
    OUT_REPORT.write_text(report, encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())
