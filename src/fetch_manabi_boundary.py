"""Fetch and validate the official Manabi provincial boundary.

Source (official): CONALI "Base de la Organizacion Territorial del Estado",
published on the SNGRE ArcGIS server. No authentication is required.

Outputs
-------
data/raw/manabi_boundary.geojson
reports/manabi_boundary_summary.json

Run
---
    python src/fetch_manabi_boundary.py
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
REPORTS = ROOT / "reports"

QUERY_URL = (
    "https://sgrportal.gestionderiesgos.gob.ec/server/rest/services/"
    "Hosted/OT_PROV_CON_CZ/FeatureServer/0/query"
)
PARAMS = {
    "where": "dpa_despro='MANAB\u00cd'",
    "outFields": "dpa_provin,dpa_despro,dpa_anio",
    "returnGeometry": "true",
    "outSR": "4326",
    "f": "geojson",
}


def iter_positions(geometry: dict):
    """Yield (lon, lat) positions from a GeoJSON Polygon/MultiPolygon."""
    gtype = geometry.get("type")
    coords = geometry.get("coordinates", [])
    if gtype == "Polygon":
        for ring in coords:
            for pos in ring:
                yield pos
    elif gtype == "MultiPolygon":
        for polygon in coords:
            for ring in polygon:
                for pos in ring:
                    yield pos
    else:
        raise ValueError(f"Unexpected geometry type: {gtype}")


def main() -> None:
    RAW.mkdir(parents=True, exist_ok=True)
    REPORTS.mkdir(parents=True, exist_ok=True)

    response = requests.get(QUERY_URL, params=PARAMS, timeout=90)
    response.raise_for_status()
    payload = response.json()

    if payload.get("type") != "FeatureCollection":
        raise RuntimeError(f"Expected FeatureCollection, got: {payload.get('type')}")
    features = payload.get("features", [])
    if len(features) != 1:
        raise RuntimeError(f"Expected exactly 1 Manabi feature, got {len(features)}")

    feature = features[0]
    props = feature.get("properties", {})
    if str(props.get("dpa_provin")) != "13":
        raise RuntimeError(f"Unexpected province code: {props.get('dpa_provin')}")

    xs, ys = [], []
    for lon, lat in iter_positions(feature["geometry"]):
        xs.append(lon)
        ys.append(lat)
    bbox = [min(xs), min(ys), max(xs), max(ys)]

    out_geojson = RAW / "manabi_boundary.geojson"
    out_geojson.write_text(
        json.dumps(payload, ensure_ascii=False, separators=(",", ":")),
        encoding="utf-8",
    )

    summary = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "source": "CONALI via SNGRE ArcGIS (OT_PROV_CON_CZ)",
        "request_url": response.url,
        "feature_count": len(features),
        "geometry_type": feature["geometry"]["type"],
        "properties": props,
        "bbox_wgs84": {
            "xmin": bbox[0],
            "ymin": bbox[1],
            "xmax": bbox[2],
            "ymax": bbox[3],
        },
        "vertex_count": len(xs),
        "output": str(out_geojson.relative_to(ROOT)),
    }
    (REPORTS / "manabi_boundary_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
