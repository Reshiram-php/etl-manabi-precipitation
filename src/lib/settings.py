from __future__ import annotations

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_ROOT = Path(os.environ.get("MANABI_DATA_ROOT", REPO_ROOT / "data")).resolve()
GEO_ROOT = Path(os.environ.get("MANABI_GEO_ROOT", REPO_ROOT / "geo")).resolve()
METADATA_ROOT = Path(os.environ.get("MANABI_METADATA_ROOT", REPO_ROOT / "metadata")).resolve()
REPORT_ROOT = Path(os.environ.get("MANABI_REPORT_ROOT", DATA_ROOT / "qa_reports")).resolve()

RAW_DIR = DATA_ROOT / "raw"
EXTERNAL_DIR = DATA_ROOT / "external"
INTERIM_DIR = DATA_ROOT / "interim"
PROCESSED_DIR = DATA_ROOT / "processed"
ACQUISITION_DIR = DATA_ROOT / "task_08b_acquisition"
MANIFEST_PATH = METADATA_ROOT / "imerg_v07_manabi_download_manifest.csv"
COORDINATES_PATH = GEO_ROOT / "coordinates_original_dap4.npz"
BOUNDARY_PATH = GEO_ROOT / "manabi_boundary.geojson"

TARGET_DOMAIN_DIR = GEO_ROOT / "masks" / "target_domain"
GEOGRAPHIC_MASKS_DIR = GEO_ROOT / "masks" / "geographic_masks"

TRAIN_START = "1998-01-08"
TRAIN_END = "2017-12-31"
PURGE_1_START = "2018-01-01"
PURGE_1_END = "2018-01-07"
VAL_START = "2018-01-08"
VAL_END = "2021-12-31"
PURGE_2_START = "2022-01-01"
PURGE_2_END = "2022-01-07"
TEST_START = "2022-01-08"
TEST_END = "2025-09-30"

FILL_VALUE = -9999.9
EXPECTED_DAYS = 10135
EXPECTED_TARGET_CELLS = 158
EXPECTED_FINAL_CELLS = 157
EXCLUDED_CELL_ID = "G13C08"


def rel(path: Path, base: Path = REPO_ROOT) -> str:
    try:
        return path.resolve().relative_to(base.resolve()).as_posix()
    except ValueError:
        return path.as_posix()
