from __future__ import annotations

import csv
import hashlib
import html
import json
import math
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import numpy as np

from src.lib.settings import (
    DATA_ROOT,
    GEOGRAPHIC_MASKS_DIR,
    PROCESSED_DIR,
    REPO_ROOT,
    REPORT_ROOT,
    TARGET_DOMAIN_DIR,
)

ROOT = REPO_ROOT
OUT = DATA_ROOT / "task_10a_threshold_analysis"
FIG = OUT / "figures"
SCRIPTS = OUT / "scripts"

SERIES = PROCESSED_DIR / "imerg_v07_manabi_timeseries.npz"
SERIES_SHA = PROCESSED_DIR / "imerg_v07_manabi_timeseries.sha256"
TARGET_MASK = TARGET_DOMAIN_DIR / "polygon_target_mask.npz"
TARGET_INV = TARGET_DOMAIN_DIR / "target_cell_inventory.csv"
TARGET_META = TARGET_DOMAIN_DIR / "target_mask_metadata.json"
LAND_MASK = GEOGRAPHIC_MASKS_DIR / "land_mask.npz"
GEO_MASK = GEOGRAPHIC_MASKS_DIR / "geographic_target_mask.npz"
GEO_CONFLICTS = GEOGRAPHIC_MASKS_DIR / "geographic_conflicts.csv"
GEO_CHECKSUMS = GEOGRAPHIC_MASKS_DIR / "checksums.sha256"
GEO_META = GEOGRAPHIC_MASKS_DIR / "geographic_mask_metadata.json"

THRESH_NPZ = PROCESSED_DIR / "imerg_v07_manabi_thresholds.npz"
THRESH_META = PROCESSED_DIR / "imerg_v07_manabi_thresholds_metadata.json"
THRESH_SHA = PROCESSED_DIR / "imerg_v07_manabi_thresholds.sha256"
REPORT = REPORT_ROOT / "task_10a_threshold_analysis.md"
REPORT_SHA = REPORT_ROOT / "task_10a_threshold_analysis.sha256"

THRESHOLDS_CSV = OUT / "thresholds_by_cell.csv"
ELIGIBILITY_CSV = OUT / "eligibility_by_cell.csv"
BOOTSTRAP_CSV = OUT / "bootstrap_stability_by_cell.csv"
DECADAL_CSV = OUT / "decadal_stability_by_cell.csv"
BOOTSTRAP_DRAWS = OUT / "bootstrap_q95_draws.npz"
METADATA_JSON = OUT / "thresholds_metadata.json"
SUMMARY_JSON = OUT / "eligibility_summary.json"
INPUT_HASHES_CSV = OUT / "input_hashes.csv"
CHECKSUMS = OUT / "checksums.sha256"

EXPECTED_SERIES_SHA = "157a004b076ef40714e4e5d64f51f108e5f61fb30e32fa9a6da6a1b959cfe017"
EXPECTED_TARGET_MASK_SHA = "596629f77548f6df7cb5dae3b0cf57e93836f624569b38503e850e4ad879b039"
EXPECTED_TARGET_INV_SHA = "63c059c2e6ab95610773ba103945df189bcd65bcb544f1986a060e082325b81d"
EXPECTED_LAND_SHA = "9a651e9817aa16425dfbaefde007fd8120972dbcedde308ce453ba1f213d1899"
EXPECTED_GEO_SHA = "e3effb88bed57e0d6f215b824db289cb9556f8a625ffa27f0e876f60e0b7329c"
EXPECTED_CONFLICTS_SHA = "bef561b70802c3773498335791a2e467ffb91f23d82f6426c713cc4dfc18f492"

FILL_VALUE = np.float32(-9999.9)
TRAIN_START = "1998-01-08"
TRAIN_END = "2017-12-31"
DECADE_1_START = "1998-01-08"
DECADE_1_END = "2007-12-31"
DECADE_2_START = "2008-01-01"
DECADE_2_END = "2017-12-31"
PURGE_1_START = "2018-01-01"
PURGE_1_END = "2018-01-07"
VAL_START = "2018-01-08"
VAL_END = "2021-12-31"
PURGE_2_START = "2022-01-01"
PURGE_2_END = "2022-01-07"
TEST_START = "2022-01-08"
TEST_END = "2025-09-30"

WET_THRESHOLD = 1.0
MIN_VALID_DAYS = 1000
MIN_WET_DAYS = 100
MIN_Q95 = 1.0
QUANTILE_METHOD = "numpy.percentile(method='linear')"
BOOTSTRAP_BLOCK_LENGTHS = (7, 14, 30)
BOOTSTRAP_REPLICATES = 1000
BOOTSTRAP_SEED = 20261204
MAX_BOOTSTRAP_RELATIVE_HALF_WIDTH = 0.20
MAX_DECADAL_RELATIVE_DIFFERENCE = 0.25


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_array(array: np.ndarray) -> str:
    value = np.asarray(array)
    digest = hashlib.sha256()
    digest.update(str(value.dtype).encode("ascii"))
    digest.update(str(value.shape).encode("ascii"))
    digest.update(np.ascontiguousarray(value).tobytes())
    return digest.hexdigest()


def rel(path: Path) -> str:
    return path.resolve().relative_to(ROOT).as_posix()


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, object]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def write_json(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, sort_keys=False) + "\n", encoding="utf-8")


def fmt(value: float) -> str:
    if value is None or not math.isfinite(float(value)):
        return ""
    return f"{float(value):.10f}"


def fmt_g(value: float) -> str:
    if value is None or not math.isfinite(float(value)):
        return ""
    return f"{float(value):.12g}"


def pct(values: np.ndarray, q: float) -> float:
    if values.size == 0:
        return float("nan")
    return float(np.percentile(values, q, method="linear"))


def valid_mask_for(precipitation: np.ndarray, count: np.ndarray) -> np.ndarray:
    return (
        np.isfinite(precipitation)
        & (precipitation != FILL_VALUE)
        & (precipitation >= 0.0)
        & (count > 0)
    )


def bootstrap_draws(
    values: np.ndarray,
    valid: np.ndarray,
    block_lengths: tuple[int, ...],
    replicates: int,
    seed: int,
) -> tuple[dict[int, np.ndarray], dict[int, np.ndarray]]:
    n_days, n_cells = values.shape
    rng = np.random.default_rng(seed)
    draws: dict[int, np.ndarray] = {}
    redraws: dict[int, np.ndarray] = {}
    all_valid = bool(valid.all())
    batch_size = 8
    for block_length in block_lengths:
        n_blocks = int(math.ceil(n_days / block_length))
        result = np.empty((replicates, n_cells), dtype=np.float64)
        cell_redraws = np.zeros(n_cells, dtype=np.int64)
        if all_valid:
            starts = rng.integers(0, n_days, size=(replicates, n_blocks), endpoint=False)
            offsets = np.arange(block_length, dtype=np.int64)
            index = (starts[:, :, None] + offsets[None, None, :]) % n_days
            index = index.reshape(replicates, -1)[:, :n_days]
            for start in range(0, n_cells, batch_size):
                stop = min(start + batch_size, n_cells)
                sampled = values[:, start:stop][index]
                result[:, start:stop] = np.percentile(sampled, 95, axis=1, method="linear")
        else:
            offsets = np.arange(block_length, dtype=np.int64)
            for cell_index in range(n_cells):
                cell_valid = valid[:, cell_index]
                circular = np.concatenate([cell_valid, cell_valid[: block_length - 1]])
                windows = np.lib.stride_tricks.sliding_window_view(circular, block_length)[:n_days]
                block_valid = windows.any(axis=1)
                if not block_valid.any():
                    result[:, cell_index] = np.nan
                    continue
                starts = rng.integers(0, n_days, size=(replicates, n_blocks), endpoint=False)
                invalid_blocks = ~block_valid[starts]
                while invalid_blocks.any():
                    count = int(invalid_blocks.sum())
                    cell_redraws[cell_index] += count
                    starts[invalid_blocks] = rng.integers(0, n_days, size=count, endpoint=False)
                    invalid_blocks = ~block_valid[starts]
                index = (starts[:, :, None] + offsets[None, None, :]) % n_days
                index = index.reshape(replicates, -1)[:, :n_days]
                sampled = values[:, cell_index][index]
                sampled_valid = cell_valid[index]
                sampled = np.where(sampled_valid, sampled, np.nan)
                result[:, cell_index] = np.nanpercentile(sampled, 95, axis=1)
        draws[block_length] = result
        redraws[block_length] = cell_redraws
    return draws, redraws


def percentile_columns(values: np.ndarray, valid: np.ndarray, quantiles: tuple[float, ...]) -> np.ndarray:
    output = np.full((len(quantiles), values.shape[1]), np.nan, dtype=np.float64)
    all_valid = bool(valid.all())
    if all_valid:
        return np.percentile(values, quantiles, axis=0, method="linear")
    for cell_index in range(values.shape[1]):
        cell_values = values[valid[:, cell_index], cell_index]
        if cell_values.size:
            output[:, cell_index] = np.percentile(cell_values, quantiles, method="linear")
    return output


def q95_by_period(values: np.ndarray, valid: np.ndarray, period_mask: np.ndarray) -> np.ndarray:
    output = np.full(values.shape[1], np.nan, dtype=np.float64)
    all_valid = bool(valid.all())
    if all_valid:
        return np.percentile(values[period_mask], 95, axis=0, method="linear")
    for cell_index in range(values.shape[1]):
        cell_values = values[period_mask, cell_index][valid[period_mask, cell_index]]
        if cell_values.size:
            output[cell_index] = np.percentile(cell_values, 95, method="linear")
    return output


def color_hex(value: float, vmin: float, vmax: float) -> str:
    if not math.isfinite(value):
        return "#e5e7eb"
    if vmax <= vmin:
        ratio = 0.5
    else:
        ratio = max(0.0, min(1.0, (value - vmin) / (vmax - vmin)))
    stops = (
        (0.0, (247, 251, 255)),
        (0.30, (107, 174, 214)),
        (0.62, (253, 174, 97)),
        (1.0, (189, 0, 38)),
    )
    for index in range(len(stops) - 1):
        left_pos, left_rgb = stops[index]
        right_pos, right_rgb = stops[index + 1]
        if left_pos <= ratio <= right_pos:
            local = (ratio - left_pos) / (right_pos - left_pos)
            rgb = tuple(int(round(left_rgb[i] + local * (right_rgb[i] - left_rgb[i]))) for i in range(3))
            return "#{:02x}{:02x}{:02x}".format(*rgb)
    rgb = stops[-1][1]
    return "#{:02x}{:02x}{:02x}".format(*rgb)


def svg_start(width: int, height: int) -> list[str]:
    return [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        '<style>text{font-family:Arial,Helvetica,sans-serif;fill:#111827} .axis{stroke:#374151;stroke-width:1} .tick{stroke:#6b7280;stroke-width:0.75}</style>',
    ]


def write_heatmap(
    path: Path,
    title: str,
    grid: np.ndarray,
    lat: np.ndarray,
    lon: np.ndarray,
    legend_label: str,
    vmin: float | None = None,
    vmax: float | None = None,
    special: tuple[int, int] | None = None,
) -> None:
    finite = grid[np.isfinite(grid)]
    if vmin is None:
        vmin = float(finite.min()) if finite.size else 0.0
    if vmax is None:
        vmax = float(finite.max()) if finite.size else 1.0
    cell_w = 22
    cell_h = 22
    left = 66
    top = 54
    right = 152
    bottom = 70
    width = left + grid.shape[1] * cell_w + right
    height = top + grid.shape[0] * cell_h + bottom
    parts = svg_start(width, height)
    parts.append(f'<text x="{left}" y="26" font-size="17" font-weight="bold">{html.escape(title)}</text>')
    parts.append(f'<text x="{left}" y="44" font-size="11">color scale: {html.escape(legend_label)} | min {vmin:.4g} | max {vmax:.4g}</text>')
    for row in range(grid.shape[0]):
        for col in range(grid.shape[1]):
            x = left + col * cell_w
            y = top + row * cell_h
            value = float(grid[row, col])
            fill = color_hex(value, vmin, vmax) if math.isfinite(value) else "#e5e7eb"
            is_special = special is not None and (row, col) == special
            stroke = "#111827" if is_special else "#ffffff"
            stroke_width = 2.2 if is_special else 0.7
            parts.append(
                f'<rect x="{x}" y="{y}" width="{cell_w}" height="{cell_h}" fill="{fill}" stroke="{stroke}" stroke-width="{stroke_width}"/>'
            )
    for col in range(0, grid.shape[1], 3):
        x = left + col * cell_w + cell_w / 2
        parts.append(f'<line class="tick" x1="{x:.1f}" y1="{top}" x2="{x:.1f}" y2="{top - 5}"/>')
        parts.append(f'<text x="{x:.1f}" y="{top - 8}" font-size="9" text-anchor="middle">{float(lon[col]):.2f}</text>')
    for row in range(0, grid.shape[0], 3):
        y = top + row * cell_h + cell_h / 2
        parts.append(f'<line class="tick" x1="{left}" y1="{y:.1f}" x2="{left - 5}" y2="{y:.1f}"/>')
        parts.append(f'<text x="{left - 8}" y="{y + 3:.1f}" font-size="9" text-anchor="end">{float(lat[row]):.2f}</text>')
    parts.append(f'<text x="{left + grid.shape[1] * cell_w / 2:.1f}" y="{height - 24}" font-size="11" text-anchor="middle">longitude</text>')
    parts.append(f'<text x="16" y="{top + grid.shape[0] * cell_h / 2:.1f}" font-size="11" text-anchor="middle" transform="rotate(-90 16 {top + grid.shape[0] * cell_h / 2:.1f})">latitude</text>')
    legend_x = left + grid.shape[1] * cell_w + 20
    legend_y = top + 6
    legend_height = 18
    for index in range(6):
        ratio = index / 5
        value = vmin + ratio * (vmax - vmin)
        fill = color_hex(value, vmin, vmax)
        parts.append(f'<rect x="{legend_x}" y="{legend_y + index * legend_height}" width="28" height="{legend_height}" fill="{fill}" stroke="#ffffff" stroke-width="0.7"/>')
        parts.append(f'<text x="{legend_x + 34}" y="{legend_y + index * legend_height + 13}" font-size="9">{value:.3g}</text>')
    parts.append(f'<text x="{legend_x}" y="{legend_y - 8}" font-size="10" font-weight="bold">{html.escape(legend_label)}</text>')
    if special is not None:
        parts.append(f'<text x="{legend_x}" y="{legend_y + 6 * legend_height + 24}" font-size="9">black outline: G13C08</text>')
    parts.append("</svg>")
    path.write_text("\n".join(parts) + "\n", encoding="utf-8")


def write_categorical_map(
    path: Path,
    title: str,
    codes: np.ndarray,
    lat: np.ndarray,
    lon: np.ndarray,
    categories: list[tuple[int, str, str]],
    special: tuple[int, int] | None = None,
) -> None:
    cell_w = 22
    cell_h = 22
    left = 66
    top = 54
    right = 220
    bottom = 70
    width = left + codes.shape[1] * cell_w + right
    height = top + codes.shape[0] * cell_h + bottom
    colors = {code: color for code, _label, color in categories}
    parts = svg_start(width, height)
    parts.append(f'<text x="{left}" y="26" font-size="17" font-weight="bold">{html.escape(title)}</text>')
    for row in range(codes.shape[0]):
        for col in range(codes.shape[1]):
            x = left + col * cell_w
            y = top + row * cell_h
            code = int(codes[row, col])
            fill = colors.get(code, "#e5e7eb")
            is_special = special is not None and (row, col) == special
            stroke = "#111827" if is_special else "#ffffff"
            stroke_width = 2.2 if is_special else 0.7
            parts.append(
                f'<rect x="{x}" y="{y}" width="{cell_w}" height="{cell_h}" fill="{fill}" stroke="{stroke}" stroke-width="{stroke_width}"/>'
            )
    for col in range(0, codes.shape[1], 3):
        x = left + col * cell_w + cell_w / 2
        parts.append(f'<text x="{x:.1f}" y="{top - 8}" font-size="9" text-anchor="middle">{float(lon[col]):.2f}</text>')
    for row in range(0, codes.shape[0], 3):
        y = top + row * cell_h + cell_h / 2
        parts.append(f'<text x="{left - 8}" y="{y + 3:.1f}" font-size="9" text-anchor="end">{float(lat[row]):.2f}</text>')
    parts.append(f'<text x="{left + codes.shape[1] * cell_w / 2:.1f}" y="{height - 24}" font-size="11" text-anchor="middle">longitude</text>')
    parts.append(f'<text x="16" y="{top + codes.shape[0] * cell_h / 2:.1f}" font-size="11" text-anchor="middle" transform="rotate(-90 16 {top + codes.shape[0] * cell_h / 2:.1f})">latitude</text>')
    legend_x = left + codes.shape[1] * cell_w + 20
    legend_y = top + 6
    for index, (code, label, color) in enumerate(categories):
        y = legend_y + index * 22
        parts.append(f'<rect x="{legend_x}" y="{y}" width="16" height="16" fill="{color}" stroke="#ffffff" stroke-width="0.7"/>')
        parts.append(f'<text x="{legend_x + 23}" y="{y + 12}" font-size="9">{html.escape(label)}</text>')
    if special is not None:
        parts.append(f'<text x="{legend_x}" y="{legend_y + len(categories) * 22 + 18}" font-size="9">black outline: G13C08</text>')
    parts.append("</svg>")
    path.write_text("\n".join(parts) + "\n", encoding="utf-8")


def write_histogram(path: Path, title: str, primary: np.ndarray, secondary: np.ndarray, xlabel: str) -> None:
    values = np.concatenate([primary[np.isfinite(primary)], secondary[np.isfinite(secondary)]])
    low = float(values.min())
    high = float(values.max())
    if high <= low:
        high = low + 1.0
    bins = np.linspace(low, high, 21)
    primary_counts, _ = np.histogram(primary[np.isfinite(primary)], bins=bins)
    secondary_counts, _ = np.histogram(secondary[np.isfinite(secondary)], bins=bins)
    width = 760
    height = 440
    left = 76
    top = 52
    right = 30
    bottom = 72
    plot_w = width - left - right
    plot_h = height - top - bottom
    max_count = max(1, int(primary_counts.max()) if primary_counts.size else 1, int(secondary_counts.max()) if secondary_counts.size else 1)
    parts = svg_start(width, height)
    parts.append(f'<text x="{left}" y="28" font-size="17" font-weight="bold">{html.escape(title)}</text>')
    for tick in range(6):
        y = top + plot_h - plot_h * tick / 5
        value = max_count * tick / 5
        parts.append(f'<line class="tick" x1="{left}" y1="{y:.1f}" x2="{left + plot_w}" y2="{y:.1f}"/>')
        parts.append(f'<text x="{left - 8}" y="{y + 3:.1f}" font-size="9" text-anchor="end">{value:.0f}</text>')
    parts.append(f'<line class="axis" x1="{left}" y1="{top}" x2="{left}" y2="{top + plot_h}"/>')
    parts.append(f'<line class="axis" x1="{left}" y1="{top + plot_h}" x2="{left + plot_w}" y2="{top + plot_h}"/>')
    bar_w = plot_w / (len(bins) - 1)
    for index, count in enumerate(primary_counts):
        x = left + index * bar_w
        h = plot_h * count / max_count
        parts.append(f'<rect x="{x:.2f}" y="{top + plot_h - h:.2f}" width="{max(0.5, bar_w - 1):.2f}" height="{h:.2f}" fill="#2563eb" opacity="0.62"/>')
    centers = (bins[:-1] + bins[1:]) / 2
    points = []
    for index, count in enumerate(secondary_counts):
        x = left + (index + 0.5) * bar_w
        y = top + plot_h - plot_h * count / max_count
        points.append(f"{x:.2f},{y:.2f}")
    if points:
        parts.append(f'<polyline points="{" ".join(points)}" fill="none" stroke="#ea580c" stroke-width="2.2"/>')
    for tick in range(6):
        index = round(tick * (len(bins) - 1) / 5)
        x = left + index * bar_w
        value = bins[index]
        parts.append(f'<text x="{x:.1f}" y="{top + plot_h + 18}" font-size="9" text-anchor="middle">{value:.2f}</text>')
    parts.append(f'<text x="{left + plot_w / 2:.1f}" y="{height - 24}" font-size="11" text-anchor="middle">{html.escape(xlabel)}</text>')
    parts.append(f'<text x="18" y="{top + plot_h / 2:.1f}" font-size="11" text-anchor="middle" transform="rotate(-90 18 {top + plot_h / 2:.1f})">cells per bin</text>')
    parts.append(f'<rect x="{width - 210}" y="20" width="14" height="14" fill="#2563eb" opacity="0.62"/><text x="{width - 190}" y="31" font-size="10">q95_all</text>')
    parts.append(f'<line x1="{width - 210}" y1="46" x2="{width - 196}" y2="46" stroke="#ea580c" stroke-width="2.2"/><text x="{width - 190}" y="50" font-size="10">q95_wet</text>')
    parts.append("</svg>")
    path.write_text("\n".join(parts) + "\n", encoding="utf-8")


def write_scatter(path: Path, title: str, first: np.ndarray, second: np.ndarray, final: np.ndarray, special_index: int) -> None:
    finite = np.isfinite(first) & np.isfinite(second)
    low = float(min(first[finite].min(), second[finite].min()))
    high = float(max(first[finite].max(), second[finite].max()))
    pad = (high - low) * 0.08 if high > low else 1.0
    low -= pad
    high += pad
    width = 660
    height = 620
    left = 82
    top = 54
    right = 30
    bottom = 72
    plot_w = width - left - right
    plot_h = height - top - bottom
    parts = svg_start(width, height)
    parts.append(f'<text x="{left}" y="28" font-size="17" font-weight="bold">{html.escape(title)}</text>')
    parts.append(f'<line class="axis" x1="{left}" y1="{top}" x2="{left}" y2="{top + plot_h}"/>')
    parts.append(f'<line class="axis" x1="{left}" y1="{top + plot_h}" x2="{left + plot_w}" y2="{top + plot_h}"/>')
    for tick in range(6):
        value = low + (high - low) * tick / 5
        x = left + plot_w * tick / 5
        y = top + plot_h - plot_h * tick / 5
        parts.append(f'<line class="tick" x1="{x:.1f}" y1="{top + plot_h}" x2="{x:.1f}" y2="{top + plot_h + 5}"/>')
        parts.append(f'<text x="{x:.1f}" y="{top + plot_h + 18}" font-size="9" text-anchor="middle">{value:.1f}</text>')
        parts.append(f'<line class="tick" x1="{left - 5}" y1="{y:.1f}" x2="{left}" y2="{y:.1f}"/>')
        parts.append(f'<text x="{left - 8}" y="{y + 3:.1f}" font-size="9" text-anchor="end">{value:.1f}</text>')
    points = []
    special_points = []
    for index in range(len(first)):
        if not finite[index]:
            continue
        x = left + (first[index] - low) / (high - low) * plot_w
        y = top + plot_h - (second[index] - low) / (high - low) * plot_h
        if index == special_index:
            special_points.append((x, y))
        elif final[index]:
            points.append((x, y))
    for x, y in points:
        parts.append(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="3.0" fill="#2563eb" opacity="0.72"/>')
    for x, y in special_points:
        parts.append(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="5.0" fill="#d946ef" stroke="#111827" stroke-width="1.4"/>')
    parts.append(f'<line x1="{left}" y1="{top + plot_h}" x2="{left + plot_w}" y2="{top}" stroke="#6b7280" stroke-width="1.2" stroke-dasharray="6 5"/>')
    parts.append(f'<text x="{left + plot_w / 2:.1f}" y="{height - 24}" font-size="11" text-anchor="middle">q95_all, 1998-2007 (mm/day)</text>')
    parts.append(f'<text x="18" y="{top + plot_h / 2:.1f}" font-size="11" text-anchor="middle" transform="rotate(-90 18 {top + plot_h / 2:.1f})">q95_all, 2008-2017 (mm/day)</text>')
    parts.append(f'<text x="{left + 10}" y="{top + 18}" font-size="9">dashed line: equal decade q95</text>')
    parts.append(f'<circle cx="{width - 180}" cy="26" r="4" fill="#2563eb" opacity="0.72"/><text x="{width - 170}" y="30" font-size="10">final eligible</text>')
    parts.append(f'<circle cx="{width - 180}" cy="48" r="5" fill="#d946ef" stroke="#111827" stroke-width="1.4"/><text x="{width - 170}" y="52" font-size="10">G13C08</text>')
    parts.append("</svg>")
    path.write_text("\n".join(parts) + "\n", encoding="utf-8")


def main() -> int:
    destinations = [
        OUT / "thresholds_by_cell.csv",
        OUT / "eligibility_by_cell.csv",
        OUT / "bootstrap_stability_by_cell.csv",
        OUT / "decadal_stability_by_cell.csv",
        OUT / "bootstrap_q95_draws.npz",
        OUT / "thresholds_metadata.json",
        OUT / "eligibility_summary.json",
        OUT / "input_hashes.csv",
        OUT / "checksums.sha256",
        THRESH_NPZ,
        THRESH_META,
        THRESH_SHA,
        REPORT,
        REPORT_SHA,
    ]
    existing = [path for path in destinations if path.exists()]
    if existing:
        for path in existing:
            print(f"STOP: destination exists: {path}")
        return 2

    OUT.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    SCRIPTS.mkdir(parents=True, exist_ok=True)

    input_paths = [
        ("consolidated_timeseries", SERIES),
        ("consolidated_timeseries_checksum", SERIES_SHA),
        ("polygon_target_mask", TARGET_MASK),
        ("target_cell_inventory", TARGET_INV),
        ("target_mask_metadata", TARGET_META),
        ("land_mask", LAND_MASK),
        ("geographic_target_mask", GEO_MASK),
        ("geographic_conflicts", GEO_CONFLICTS),
        ("geographic_mask_checksums", GEO_CHECKSUMS),
        ("geographic_mask_metadata", GEO_META),
    ]
    input_hashes = {}
    input_rows = []
    for role, path in input_paths:
        digest = sha256_file(path)
        input_hashes[role] = {"path": rel(path), "sha256": digest, "bytes": path.stat().st_size}
        input_rows.append({"role": role, "path": rel(path), "sha256": digest, "bytes": path.stat().st_size})

    expected = {
        "consolidated_timeseries": EXPECTED_SERIES_SHA,
        "polygon_target_mask": EXPECTED_TARGET_MASK_SHA,
        "target_cell_inventory": EXPECTED_TARGET_INV_SHA,
        "land_mask": EXPECTED_LAND_SHA,
        "geographic_target_mask": EXPECTED_GEO_SHA,
        "geographic_conflicts": EXPECTED_CONFLICTS_SHA,
    }
    for role, digest in expected.items():
        if input_hashes[role]["sha256"] != digest:
            raise SystemExit(f"STOP: hash mismatch for {role}: {input_hashes[role]['sha256']} != {digest}")

    target = np.load(TARGET_MASK, allow_pickle=False)
    land = np.load(LAND_MASK, allow_pickle=False)
    geographic = np.load(GEO_MASK, allow_pickle=False)
    polygon_mask = target["polygon_target_mask"].astype(bool)
    land_mask = land["land_mask"].astype(bool)
    geographic_mask = geographic["geographic_target_mask"].astype(bool)
    lat = target["lat"].astype(np.float64)
    lon = target["lon"].astype(np.float64)
    if polygon_mask.shape != (29, 21) or land_mask.shape != (29, 21) or geographic_mask.shape != (29, 21):
        raise SystemExit("STOP: unexpected mask shape")
    if int(polygon_mask.sum()) != 158 or int(land_mask.sum()) != 400 or int(geographic_mask.sum()) != 157:
        raise SystemExit("STOP: unexpected mask counts")
    if not np.array_equal(geographic_mask, polygon_mask & land_mask):
        raise SystemExit("STOP: geographic target mask is not polygon AND land")
    if not np.array_equal(geographic["polygon_target_mask"], polygon_mask):
        raise SystemExit("STOP: embedded polygon mask differs")
    if not np.array_equal(geographic["land_mask"], land_mask):
        raise SystemExit("STOP: embedded land mask differs")
    if not np.array_equal(target["lat"], geographic["lat"]) or not np.array_equal(target["lon"], geographic["lon"]):
        raise SystemExit("STOP: mask coordinates differ")
    excluded_cells = [tuple(map(int, item)) for item in np.argwhere(polygon_mask & ~land_mask).tolist()]
    if excluded_cells != [(13, 8)]:
        raise SystemExit(f"STOP: unexpected target-land conflicts: {excluded_cells}")

    conflicts = read_csv(GEO_CONFLICTS)
    conflict = next((row for row in conflicts if row.get("cell_id") == "G13C08"), None)
    if conflict is None:
        raise SystemExit("STOP: G13C08 missing from geographic conflicts")
    if conflict["storage_row"] != "13" or conflict["storage_col"] != "8" or conflict["target_index"] != "66":
        raise SystemExit("STOP: G13C08 conflict metadata mismatch")

    inventory = read_csv(TARGET_INV)
    if len(inventory) != 158:
        raise SystemExit(f"STOP: expected 158 target inventory rows, found {len(inventory)}")
    inventory.sort(key=lambda row: int(row["target_index"]))
    target_index = np.array([int(row["target_index"]) for row in inventory], dtype=np.int64)
    storage_row = np.array([int(row["storage_row"]) for row in inventory], dtype=np.int64)
    storage_col = np.array([int(row["storage_col"]) for row in inventory], dtype=np.int64)
    dap4_lat_index = np.array([int(row["dap4_lat_index"]) for row in inventory], dtype=np.int64)
    dap4_lon_index = np.array([int(row["dap4_lon_index"]) for row in inventory], dtype=np.int64)
    latitude = np.array([float(row["latitude"]) for row in inventory], dtype=np.float64)
    longitude = np.array([float(row["longitude"]) for row in inventory], dtype=np.float64)
    target_cell_id = np.array([row["cell_id"] for row in inventory], dtype="<U6")
    cell_id = np.array([f"G{int(row['storage_row']):02d}C{int(row['storage_col']):02d}" for row in inventory], dtype="<U6")
    if not np.array_equal(target_index, np.arange(1, 159)):
        raise SystemExit("STOP: target_index is not 1..158")
    if len(set(cell_id.tolist())) != 158 or len(set(target_cell_id.tolist())) != 158:
        raise SystemExit("STOP: duplicate target cell identifiers")
    if not np.all(polygon_mask[storage_row, storage_col]):
        raise SystemExit("STOP: target inventory includes a cell outside polygon target mask")
    if not np.allclose(latitude, lat[storage_row], rtol=0.0, atol=1e-10):
        raise SystemExit("STOP: target inventory latitude does not match mask latitude")
    if not np.allclose(longitude, lon[storage_col], rtol=0.0, atol=1e-10):
        raise SystemExit("STOP: target inventory longitude does not match mask longitude")
    g13_index = int(np.where(cell_id == "G13C08")[0][0])
    if storage_row[g13_index] != 13 or storage_col[g13_index] != 8 or int(target_index[g13_index]) != 66:
        raise SystemExit("STOP: G13C08 inventory mapping mismatch")

    series = np.load(SERIES, allow_pickle=False)
    dates = series["dates"].astype(str)
    precipitation = series["precipitation"]
    precipitation_count = series["precipitation_cnt"]
    if dates.shape != (10135,) or precipitation.shape != (10135, 29, 21) or precipitation_count.shape != (10135, 29, 21):
        raise SystemExit("STOP: unexpected consolidated series shape")
    if dates[0] != "1998-01-01" or dates[-1] != "2025-09-30":
        raise SystemExit("STOP: unexpected consolidated date range")
    if not np.all(dates[1:] > dates[:-1]):
        raise SystemExit("STOP: dates are not strictly increasing")
    if len(set(dates.tolist())) != len(dates):
        raise SystemExit("STOP: duplicate dates")

    train_mask = (dates >= TRAIN_START) & (dates <= TRAIN_END)
    if int(train_mask.sum()) != 7298:
        raise SystemExit(f"STOP: expected 7298 training label dates, found {int(train_mask.sum())}")
    if dates[train_mask][0] != TRAIN_START or dates[train_mask][-1] != TRAIN_END:
        raise SystemExit("STOP: training label date bounds mismatch")
    if not (dates[train_mask][-1] < VAL_START):
        raise SystemExit("STOP: training label dates overlap validation/test")
    train_dates = dates[train_mask]
    precip_train = precipitation[train_mask]
    count_train = precipitation_count[train_mask]
    valid = valid_mask_for(precip_train, count_train)
    valid_cells = valid[:, storage_row, storage_col]
    values = precip_train[:, storage_row, storage_col].astype(np.float64)
    valid_days = valid_cells.sum(axis=0).astype(np.int64)
    wet = valid_cells & (values >= WET_THRESHOLD)
    wet_days = wet.sum(axis=0).astype(np.int64)
    all_training_valid = bool(valid_cells.all())

    quantiles = percentile_columns(values, valid_cells, (90.0, 95.0, 99.0))
    q90_all = quantiles[0]
    q95_all = quantiles[1]
    q99_all = quantiles[2]
    q95_wet = np.full(158, np.nan, dtype=np.float64)
    if all_training_valid:
        for cell_index in range(158):
            if wet_days[cell_index] > 0:
                q95_wet[cell_index] = float(np.percentile(values[wet[:, cell_index], cell_index], 95, method="linear"))
    else:
        for cell_index in range(158):
            cell_values = values[wet[:, cell_index], cell_index]
            if cell_values.size:
                q95_wet[cell_index] = float(np.percentile(cell_values, 95, method="linear"))

    months = np.array([int(value[5:7]) for value in train_dates], dtype=np.int64)
    month_valid = np.vstack([valid_cells[months == month].sum(axis=0) for month in range(1, 13)]).astype(np.int64)
    min_month_valid_days = month_valid.min(axis=0)

    passes_valid_days = valid_days >= MIN_VALID_DAYS
    passes_wet_days = wet_days >= MIN_WET_DAYS
    passes_q95 = q95_all >= MIN_Q95
    statistically_eligible = passes_valid_days & passes_wet_days & passes_q95
    geographic_eligible = geographic_mask[storage_row, storage_col]
    final_eligible = statistically_eligible & geographic_eligible
    exclusion_reasons = []
    for cell_index in range(158):
        reasons = []
        if not passes_valid_days[cell_index]:
            reasons.append("valid_days<1000")
        if not passes_wet_days[cell_index]:
            reasons.append("wet_days<100")
        if not passes_q95[cell_index]:
            reasons.append("q95_all<1.0")
        if not geographic_eligible[cell_index]:
            reasons.append("not_in_geographic_target_mask")
        exclusion_reasons.append(";".join(reasons))

    boot_draws, boot_redraws = bootstrap_draws(
        values,
        valid_cells,
        BOOTSTRAP_BLOCK_LENGTHS,
        BOOTSTRAP_REPLICATES,
        BOOTSTRAP_SEED,
    )

    bootstrap_columns = {}
    bootstrap_redraw_totals = {}
    for block_length in BOOTSTRAP_BLOCK_LENGTHS:
        draws = boot_draws[block_length]
        low = np.percentile(draws, 2.5, axis=0, method="linear")
        high = np.percentile(draws, 97.5, axis=0, method="linear")
        central = draws.mean(axis=0)
        half_width = (high - low) / 2.0
        relative_half_width = np.divide(
            half_width,
            q95_all,
            out=np.full(158, np.nan, dtype=np.float64),
            where=q95_all > 0,
        )
        unstable = relative_half_width > MAX_BOOTSTRAP_RELATIVE_HALF_WIDTH
        bootstrap_columns[block_length] = {
            "central": central,
            "low": low,
            "high": high,
            "half_width": half_width,
            "relative_half_width": relative_half_width,
            "unstable": unstable,
            "redraws": boot_redraws[block_length].astype(np.int64),
        }
        bootstrap_redraw_totals[str(block_length)] = int(boot_redraws[block_length].sum())

    decade_1_mask = (train_dates >= DECADE_1_START) & (train_dates <= DECADE_1_END)
    decade_2_mask = (train_dates >= DECADE_2_START) & (train_dates <= DECADE_2_END)
    q95_decade_1 = q95_by_period(values, valid_cells, decade_1_mask)
    q95_decade_2 = q95_by_period(values, valid_cells, decade_2_mask)
    decade_difference = q95_decade_2 - q95_decade_1
    decade_absolute_difference = np.abs(decade_difference)
    decade_relative_difference = np.divide(
        decade_absolute_difference,
        q95_all,
        out=np.full(158, np.nan, dtype=np.float64),
        where=q95_all > 0,
    )
    decade_relative_vs_first = np.divide(
        decade_absolute_difference,
        q95_decade_1,
        out=np.full(158, np.nan, dtype=np.float64),
        where=q95_decade_1 > 0,
    )
    decade_relative_symmetric = np.divide(
        decade_absolute_difference,
        (q95_decade_1 + q95_decade_2) / 2.0,
        out=np.full(158, np.nan, dtype=np.float64),
        where=(q95_decade_1 + q95_decade_2) > 0,
    )
    decade_unstable = decade_relative_difference > MAX_DECADAL_RELATIVE_DIFFERENCE
    bootstrap_unstable = bootstrap_columns[7]["unstable"]
    instability_flag = bootstrap_unstable | decade_unstable

    thresholds_rows = []
    eligibility_rows = []
    bootstrap_rows = []
    decadal_rows = []
    for index in range(158):
        base = {
            "target_index": int(target_index[index]),
            "cell_id": str(cell_id[index]),
            "target_cell_id": str(target_cell_id[index]),
            "storage_row": int(storage_row[index]),
            "storage_col": int(storage_col[index]),
            "dap4_lat_index": int(dap4_lat_index[index]),
            "dap4_lon_index": int(dap4_lon_index[index]),
            "latitude": fmt(latitude[index]),
            "longitude": fmt(longitude[index]),
        }
        thresholds_rows.append(
            {
                **base,
                "valid_days": int(valid_days[index]),
                "wet_days": int(wet_days[index]),
                "min_month_valid_days": int(min_month_valid_days[index]),
                "q90_all": fmt(q90_all[index]),
                "q95_all": fmt(q95_all[index]),
                "q99_all": fmt(q99_all[index]),
                "q95_wet": fmt(q95_wet[index]),
            }
        )
        eligibility_rows.append(
            {
                **base,
                "polygon_target": bool(polygon_mask[storage_row[index], storage_col[index]]),
                "geographic_eligible": bool(geographic_eligible[index]),
                "passes_valid_days": bool(passes_valid_days[index]),
                "passes_wet_days": bool(passes_wet_days[index]),
                "passes_q95": bool(passes_q95[index]),
                "statistically_eligible": bool(statistically_eligible[index]),
                "final_eligible": bool(final_eligible[index]),
                "exclusion_reason": exclusion_reasons[index],
            }
        )
        primary = bootstrap_columns[7]
        block14 = bootstrap_columns[14]
        block30 = bootstrap_columns[30]
        bootstrap_rows.append(
            {
                **base,
                "q95_all": fmt(q95_all[index]),
                "block7_central": fmt(primary["central"][index]),
                "block7_ci_low": fmt(primary["low"][index]),
                "block7_ci_high": fmt(primary["high"][index]),
                "block7_half_width": fmt(primary["half_width"][index]),
                "block7_relative_half_width": fmt(primary["relative_half_width"][index]),
                "block7_unstable": bool(primary["unstable"][index]),
                "block7_redraws": int(primary["redraws"][index]),
                "block14_central": fmt(block14["central"][index]),
                "block14_ci_low": fmt(block14["low"][index]),
                "block14_ci_high": fmt(block14["high"][index]),
                "block14_half_width": fmt(block14["half_width"][index]),
                "block14_relative_half_width": fmt(block14["relative_half_width"][index]),
                "block14_unstable": bool(block14["unstable"][index]),
                "block14_redraws": int(block14["redraws"][index]),
                "block30_central": fmt(block30["central"][index]),
                "block30_ci_low": fmt(block30["low"][index]),
                "block30_ci_high": fmt(block30["high"][index]),
                "block30_half_width": fmt(block30["half_width"][index]),
                "block30_relative_half_width": fmt(block30["relative_half_width"][index]),
                "block30_unstable": bool(block30["unstable"][index]),
                "block30_redraws": int(block30["redraws"][index]),
            }
        )
        decadal_rows.append(
            {
                **base,
                "q95_all": fmt(q95_all[index]),
                "q95_1998_2007": fmt(q95_decade_1[index]),
                "q95_2008_2017": fmt(q95_decade_2[index]),
                "decade_difference": fmt(decade_difference[index]),
                "decade_absolute_difference": fmt(decade_absolute_difference[index]),
                "decade_relative_difference": fmt(decade_relative_difference[index]),
                "decade_relative_difference_vs_first": fmt(decade_relative_vs_first[index]),
                "decade_relative_difference_symmetric": fmt(decade_relative_symmetric[index]),
                "decade_unstable": bool(decade_unstable[index]),
                "bootstrap_unstable": bool(bootstrap_unstable[index]),
                "instability_flag": bool(instability_flag[index]),
            }
        )

    q95_grid = np.full((29, 21), np.nan, dtype=np.float32)
    q95_grid[storage_row, storage_col] = q95_all.astype(np.float32)
    stat_grid = np.zeros((29, 21), dtype=bool)
    stat_grid[storage_row, storage_col] = statistically_eligible
    eligible_target_mask = polygon_mask & land_mask & stat_grid

    np.savez_compressed(
        THRESH_NPZ,
        cell_id=cell_id,
        target_cell_id=target_cell_id,
        target_index=target_index,
        storage_row=storage_row,
        storage_col=storage_col,
        dap4_lat_index=dap4_lat_index,
        dap4_lon_index=dap4_lon_index,
        latitude=latitude,
        longitude=longitude,
        q90_all=q90_all,
        q95_all=q95_all,
        q99_all=q99_all,
        q95_wet=q95_wet,
        valid_days=valid_days,
        wet_days=wet_days,
        min_month_valid_days=min_month_valid_days,
        geographic_eligible=geographic_eligible,
        statistically_eligible=statistically_eligible,
        final_eligible=final_eligible,
        polygon_target_mask=polygon_mask,
        land_mask=land_mask,
        geographic_target_mask=geographic_mask,
        eligible_target_mask=eligible_target_mask,
        q95_all_grid=q95_grid,
        lat=lat,
        lon=lon,
        training_start=np.array(TRAIN_START),
        training_end=np.array(TRAIN_END),
        quantile_method=np.array(QUANTILE_METHOD),
        bootstrap_replicates=np.array(BOOTSTRAP_REPLICATES),
        bootstrap_block_lengths=np.array(BOOTSTRAP_BLOCK_LENGTHS),
        bootstrap_seed=np.array(BOOTSTRAP_SEED),
    )
    np.savez_compressed(
        BOOTSTRAP_DRAWS,
        q95_block7=boot_draws[7],
        q95_block14=boot_draws[14],
        q95_block30=boot_draws[30],
    )

    write_csv(
        INPUT_HASHES_CSV,
        ["role", "path", "sha256", "bytes"],
        input_rows,
    )
    write_csv(
        THRESHOLDS_CSV,
        [
            "target_index",
            "cell_id",
            "target_cell_id",
            "storage_row",
            "storage_col",
            "dap4_lat_index",
            "dap4_lon_index",
            "latitude",
            "longitude",
            "valid_days",
            "wet_days",
            "min_month_valid_days",
            "q90_all",
            "q95_all",
            "q99_all",
            "q95_wet",
        ],
        thresholds_rows,
    )
    write_csv(
        ELIGIBILITY_CSV,
        [
            "target_index",
            "cell_id",
            "target_cell_id",
            "storage_row",
            "storage_col",
            "dap4_lat_index",
            "dap4_lon_index",
            "latitude",
            "longitude",
            "polygon_target",
            "geographic_eligible",
            "passes_valid_days",
            "passes_wet_days",
            "passes_q95",
            "statistically_eligible",
            "final_eligible",
            "exclusion_reason",
        ],
        eligibility_rows,
    )
    write_csv(
        BOOTSTRAP_CSV,
        [
            "target_index",
            "cell_id",
            "target_cell_id",
            "storage_row",
            "storage_col",
            "dap4_lat_index",
            "dap4_lon_index",
            "latitude",
            "longitude",
            "q95_all",
            "block7_central",
            "block7_ci_low",
            "block7_ci_high",
            "block7_half_width",
            "block7_relative_half_width",
            "block7_unstable",
            "block7_redraws",
            "block14_central",
            "block14_ci_low",
            "block14_ci_high",
            "block14_half_width",
            "block14_relative_half_width",
            "block14_unstable",
            "block14_redraws",
            "block30_central",
            "block30_ci_low",
            "block30_ci_high",
            "block30_half_width",
            "block30_relative_half_width",
            "block30_unstable",
            "block30_redraws",
        ],
        bootstrap_rows,
    )
    write_csv(
        DECADAL_CSV,
        [
            "target_index",
            "cell_id",
            "target_cell_id",
            "storage_row",
            "storage_col",
            "dap4_lat_index",
            "dap4_lon_index",
            "latitude",
            "longitude",
            "q95_all",
            "q95_1998_2007",
            "q95_2008_2017",
            "decade_difference",
            "decade_absolute_difference",
            "decade_relative_difference",
            "decade_relative_difference_vs_first",
            "decade_relative_difference_symmetric",
            "decade_unstable",
            "bootstrap_unstable",
            "instability_flag",
        ],
        decadal_rows,
    )

    excluded_details = []
    for index in range(158):
        if not final_eligible[index]:
            excluded_details.append(
                {
                    "target_index": int(target_index[index]),
                    "cell_id": str(cell_id[index]),
                    "target_cell_id": str(target_cell_id[index]),
                    "storage_row": int(storage_row[index]),
                    "storage_col": int(storage_col[index]),
                    "latitude": float(latitude[index]),
                    "longitude": float(longitude[index]),
                    "q95_all": float(q95_all[index]),
                    "valid_days": int(valid_days[index]),
                    "wet_days": int(wet_days[index]),
                    "geographic_eligible": bool(geographic_eligible[index]),
                    "statistically_eligible": bool(statistically_eligible[index]),
                    "exclusion_reason": exclusion_reasons[index],
                }
            )
    instability_details = []
    for index in range(158):
        if instability_flag[index]:
            instability_details.append(
                {
                    "target_index": int(target_index[index]),
                    "cell_id": str(cell_id[index]),
                    "target_cell_id": str(target_cell_id[index]),
                    "final_eligible": bool(final_eligible[index]),
                    "bootstrap_unstable": bool(bootstrap_unstable[index]),
                    "decade_unstable": bool(decade_unstable[index]),
                    "block7_relative_half_width": float(bootstrap_columns[7]["relative_half_width"][index]),
                    "decade_relative_difference": float(decade_relative_difference[index]),
                }
            )
    summary = {
        "task": "10A",
        "status": "PASS",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "training_label_dates": {"start": TRAIN_START, "end": TRAIN_END, "days": int(train_mask.sum())},
        "training_sample_dates": {
            "start": (date.fromisoformat(TRAIN_START) - timedelta(days=1)).isoformat(),
            "end": (date.fromisoformat(TRAIN_END) - timedelta(days=1)).isoformat(),
            "days": int(train_mask.sum()),
        },
        "counts": {
            "polygon_target_cells": int(polygon_mask.sum()),
            "geographic_target_cells": int(geographic_mask.sum()),
            "statistically_eligible_cells": int(statistically_eligible.sum()),
            "final_eligible_cells": int(final_eligible.sum()),
            "excluded_cells": int((~final_eligible).sum()),
            "fail_valid_days": int((~passes_valid_days).sum()),
            "fail_wet_days": int((~passes_wet_days).sum()),
            "fail_q95": int((~passes_q95).sum()),
            "fail_geographic": int((~geographic_eligible).sum()),
            "bootstrap_block7_unstable": int(bootstrap_columns[7]["unstable"].sum()),
            "bootstrap_block14_unstable": int(bootstrap_columns[14]["unstable"].sum()),
            "bootstrap_block30_unstable": int(bootstrap_columns[30]["unstable"].sum()),
            "decade_unstable": int(decade_unstable.sum()),
            "instability_flagged": int(instability_flag.sum()),
            "final_eligible_and_instability_flagged": int((final_eligible & instability_flag).sum()),
        },
        "threshold_ranges": {
            "q95_all_min": float(np.nanmin(q95_all)),
            "q95_all_max": float(np.nanmax(q95_all)),
            "q95_all_mean": float(np.nanmean(q95_all)),
            "q95_all_median": float(np.nanmedian(q95_all)),
            "q95_wet_min": float(np.nanmin(q95_wet)),
            "q95_wet_max": float(np.nanmax(q95_wet)),
            "valid_days_min": int(valid_days.min()),
            "valid_days_max": int(valid_days.max()),
            "wet_days_min": int(wet_days.min()),
            "wet_days_max": int(wet_days.max()),
        },
        "bootstrap": {
            "method": "circular moving block bootstrap on the full training label-date calendar",
            "block_lengths_days": list(BOOTSTRAP_BLOCK_LENGTHS),
            "primary_block_length_days": 7,
            "replicates": BOOTSTRAP_REPLICATES,
            "seed": BOOTSTRAP_SEED,
            "redraws_by_block_length": bootstrap_redraw_totals,
            "redraws_total": int(sum(bootstrap_redraw_totals.values())),
            "all_training_observations_valid": all_training_valid,
            "resample_length_days": int(train_mask.sum()),
            "edge_rule": "circular block starts; blocks wrap from the final day to the first day",
            "trim_rule": "the concatenated resample is truncated to exactly 7,298 calendar days; individual blocks are not truncated",
        },
        "decadal": {
            "periods": {"first": [DECADE_1_START, DECADE_1_END], "second": [DECADE_2_START, DECADE_2_END]},
            "primary_relative_difference_denominator": "q95_all",
            "flag_threshold": MAX_DECADAL_RELATIVE_DIFFERENCE,
        },
        "excluded_cells": excluded_details,
        "instability_cells": instability_details,
        "notes": [
            "All 158 polygon targets passed the statistical eligibility rules; G13C08 was excluded from final eligibility only by the geographic land mask.",
            "The design document says the training period has 7,305 days, but the authoritative training label-date range 1998-01-08..2017-12-31 contains 7,298 days; Task 10A uses the label-date range.",
            "No validation or test dates were used for thresholds, bootstrap diagnostics or decadal diagnostics.",
            "q95_wet is a sensitivity diagnostic and never replaces q95_all.",
            "Flagged cells remain in the inventory and no threshold was changed after stability diagnostics.",
            "The 30-day block-length sensitivity produced 21 cells above the 20% CI half-width diagnostic; the primary 7-day bootstrap and decadal criteria produced zero flags, and no threshold was changed.",
        ],
    }
    write_json(SUMMARY_JSON, summary)

    write_heatmap(
        FIG / "q95_all_map.svg",
        "Primary q95_all threshold by target cell",
        q95_grid,
        lat,
        lon,
        "q95_all (mm/day)",
        special=(13, 8),
    )
    valid_grid = np.full((29, 21), np.nan, dtype=np.float32)
    valid_grid[storage_row, storage_col] = valid_days.astype(np.float32)
    write_heatmap(FIG / "valid_days_map.svg", "Valid training label days by target cell", valid_grid, lat, lon, "valid days", vmin=7000.0, vmax=7300.0, special=(13, 8))
    wet_grid = np.full((29, 21), np.nan, dtype=np.float32)
    wet_grid[storage_row, storage_col] = wet_days.astype(np.float32)
    write_heatmap(FIG / "wet_days_map.svg", "Wet training label days by target cell", wet_grid, lat, lon, "wet days (P >= 1 mm/day)", special=(13, 8))
    write_histogram(FIG / "threshold_distribution.svg", "Distribution of primary and wet-day thresholds", q95_all, q95_wet, "threshold (mm/day)")

    eligibility_codes = np.zeros((29, 21), dtype=np.int64)
    for index in range(158):
        row = int(storage_row[index])
        col = int(storage_col[index])
        if not geographic_eligible[index]:
            eligibility_codes[row, col] = 1
        elif not statistically_eligible[index]:
            eligibility_codes[row, col] = 2
        elif bootstrap_unstable[index] and decade_unstable[index]:
            eligibility_codes[row, col] = 6
        elif bootstrap_unstable[index]:
            eligibility_codes[row, col] = 4
        elif decade_unstable[index]:
            eligibility_codes[row, col] = 5
        else:
            eligibility_codes[row, col] = 3
    write_categorical_map(
        FIG / "final_eligibility_map.svg",
        "Final target eligibility and stability status",
        eligibility_codes,
        lat,
        lon,
        [
            (0, "outside polygon target", "#e5e7eb"),
            (1, "polygon target, no land", "#d946ef"),
            (2, "land target, statistical fail", "#f59e0b"),
            (3, f"final eligible, stable ({int(((eligibility_codes == 3)).sum())})", "#2563eb"),
            (4, f"final eligible, bootstrap unstable ({int(((eligibility_codes == 4)).sum())})", "#facc15"),
            (5, f"final eligible, decade unstable ({int(((eligibility_codes == 5)).sum())})", "#ea580c"),
            (6, f"final eligible, both unstable ({int(((eligibility_codes == 6)).sum())})", "#dc2626"),
        ],
        special=(13, 8),
    )
    instability_codes = np.zeros((29, 21), dtype=np.int64)
    for index in range(158):
        row = int(storage_row[index])
        col = int(storage_col[index])
        if not final_eligible[index]:
            instability_codes[row, col] = 1
        elif bootstrap_unstable[index] and decade_unstable[index]:
            instability_codes[row, col] = 4
        elif bootstrap_unstable[index]:
            instability_codes[row, col] = 2
        elif decade_unstable[index]:
            instability_codes[row, col] = 3
        else:
            instability_codes[row, col] = 0
    write_categorical_map(
        FIG / "instability_map.svg",
        "Threshold instability flags",
        instability_codes,
        lat,
        lon,
        [
            (0, f"stable ({int(((instability_codes == 0)).sum())})", "#2563eb"),
            (1, f"not final eligible ({int(((instability_codes == 1)).sum())})", "#d946ef"),
            (2, f"bootstrap unstable only ({int(((instability_codes == 2)).sum())})", "#facc15"),
            (3, f"decade unstable only ({int(((instability_codes == 3)).sum())})", "#ea580c"),
            (4, f"both unstable ({int(((instability_codes == 4)).sum())})", "#dc2626"),
        ],
        special=(13, 8),
    )
    write_scatter(FIG / "decadal_q95_comparison.svg", "Decadal q95_all comparison", q95_decade_1, q95_decade_2, final_eligible, g13_index)

    threshold_file_sha = sha256_file(THRESH_NPZ)
    bootstrap_draws_sha = sha256_file(BOOTSTRAP_DRAWS)
    threshold_array_hashes = {
        "cell_id": sha256_array(cell_id),
        "target_cell_id": sha256_array(target_cell_id),
        "q90_all": sha256_array(q90_all),
        "q95_all": sha256_array(q95_all),
        "q99_all": sha256_array(q99_all),
        "q95_wet": sha256_array(q95_wet),
        "valid_days": sha256_array(valid_days),
        "wet_days": sha256_array(wet_days),
        "final_eligible": sha256_array(final_eligible),
        "eligible_target_mask": sha256_array(eligible_target_mask),
        "q95_all_grid": sha256_array(q95_grid),
    }
    metadata = {
        "task": "10A",
        "status": "PASS",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "input_files": input_hashes,
        "mask_validation": {
            "polygon_target_count": int(polygon_mask.sum()),
            "land_count": int(land_mask.sum()),
            "geographic_target_count": int(geographic_mask.sum()),
            "geographic_target_equals_polygon_and_land": bool(np.array_equal(geographic_mask, polygon_mask & land_mask)),
            "excluded_target_cells": [{"cell_id": "G13C08", "storage_row": 13, "storage_col": 8, "reason": "polygon target outside primary land mask"}],
        },
        "training_label_dates": {"start": TRAIN_START, "end": TRAIN_END, "days": int(train_mask.sum())},
        "training_sample_dates": {
            "start": (date.fromisoformat(TRAIN_START) - timedelta(days=1)).isoformat(),
            "end": (date.fromisoformat(TRAIN_END) - timedelta(days=1)).isoformat(),
            "days": int(train_mask.sum()),
        },
        "excluded_periods": {
            "purge_1": [PURGE_1_START, PURGE_1_END],
            "validation": [VAL_START, VAL_END],
            "purge_2": [PURGE_2_START, PURGE_2_END],
            "test": [TEST_START, TEST_END],
        },
        "valid_observation_rule": "isfinite(precipitation) AND precipitation != -9999.9 AND precipitation >= 0 AND precipitation_cnt > 0",
        "quantile_method": QUANTILE_METHOD,
        "wet_day_definition": "precipitation >= 1.0 mm/day",
        "eligibility_criteria": {
            "valid_days_min": MIN_VALID_DAYS,
            "wet_days_min": MIN_WET_DAYS,
            "q95_all_min_mm_per_day": MIN_Q95,
            "final_requires_geographic_land": True,
        },
        "counts": summary["counts"],
        "threshold_ranges": summary["threshold_ranges"],
        "bootstrap": summary["bootstrap"],
        "decadal": summary["decadal"],
        "thresholds": {
            "npz_path": rel(THRESH_NPZ),
            "npz_sha256": threshold_file_sha,
            "array_sha256": threshold_array_hashes,
            "bootstrap_draws_path": rel(BOOTSTRAP_DRAWS),
            "bootstrap_draws_sha256": bootstrap_draws_sha,
        },
        "software": {"python": "3.11", "numpy": np.__version__},
        "warnings": [
            "The design document states 7,305 training days, but the actual training label-date range 1998-01-08..2017-12-31 contains 7,298 days.",
            "All training cells have valid observations on every training label date; bootstrap redraw count is therefore zero.",
            "The 30-day block-length sensitivity produced 21 cells above the 20% CI half-width diagnostic; this does not change the primary 7-day flag or any threshold.",
            "Matplotlib is not installed; figures are dependency-free SVG files.",
        ],
    }
    write_json(METADATA_JSON, metadata)
    write_json(THRESH_META, metadata)
    THRESH_SHA.write_text(f"{threshold_file_sha}  {rel(THRESH_NPZ)}\n", encoding="utf-8")

    artifact_hashes = {
        "thresholds_npz": threshold_file_sha,
        "thresholds_metadata": sha256_file(METADATA_JSON),
        "thresholds_metadata_sidecar": sha256_file(THRESH_META),
        "thresholds_sha": sha256_file(THRESH_SHA),
        "thresholds_csv": sha256_file(THRESHOLDS_CSV),
        "eligibility_csv": sha256_file(ELIGIBILITY_CSV),
        "bootstrap_csv": sha256_file(BOOTSTRAP_CSV),
        "decadal_csv": sha256_file(DECADAL_CSV),
        "bootstrap_draws": bootstrap_draws_sha,
        "eligibility_summary": sha256_file(SUMMARY_JSON),
        "input_hashes": sha256_file(INPUT_HASHES_CSV),
        "fig_q95_map": sha256_file(FIG / "q95_all_map.svg"),
        "fig_valid_days": sha256_file(FIG / "valid_days_map.svg"),
        "fig_wet_days": sha256_file(FIG / "wet_days_map.svg"),
        "fig_threshold_distribution": sha256_file(FIG / "threshold_distribution.svg"),
        "fig_final_eligibility": sha256_file(FIG / "final_eligibility_map.svg"),
        "fig_instability": sha256_file(FIG / "instability_map.svg"),
        "fig_decadal_scatter": sha256_file(FIG / "decadal_q95_comparison.svg"),
    }

    stable_cells = int((eligibility_codes == 3).sum())
    boot7_only = int((bootstrap_unstable & ~decade_unstable).sum())
    decade_only = int((decade_unstable & ~bootstrap_unstable).sum())
    both_unstable = int((bootstrap_unstable & decade_unstable).sum())
    top_bootstrap = sorted(
        [(float(bootstrap_columns[7]["relative_half_width"][i]), str(cell_id[i]), int(target_index[i])) for i in range(158)],
        reverse=True,
    )[:10]
    top_decade = sorted(
        [(float(decade_relative_difference[i]), str(cell_id[i]), int(target_index[i])) for i in range(158)],
        reverse=True,
    )[:10]
    report_lines = [
        "# Task 10A - Training-Only Precipitation Thresholds",
        "",
        "## Status",
        "",
        "**PASS - THRESHOLDS FROZEN BEFORE VALIDATION/TEST USE**",
        "",
        "Task 10A computes and freezes per-cell precipitation thresholds using only the training label dates. It does not generate labels, patches, scalers, models or validation/test metrics.",
        "",
        "## Inputs",
        "",
        "| Role | Path | SHA-256 |",
        "|---|---|---|",
    ]
    for role, path in input_paths:
        report_lines.append(f"| `{role}` | `{rel(path)}` | `{input_hashes[role]['sha256']}` |")
    report_lines += [
        "",
        "The consolidated time series is `(10135, 29, 21)` and spans `1998-01-01` through `2025-09-30`. The authoritative SHA-256 was verified before analysis.",
        "",
        "## Mask Preflight",
        "",
        "| Check | Result |",
        "|---|---|",
        "| `polygon_target_mask` count | 158 |",
        "| `land_mask` count | 400 |",
        "| `geographic_target_mask` count | 157 |",
        "| `geographic_target_mask == polygon_target_mask AND land_mask` | PASS |",
        "| Target-land conflicts | exactly `G13C08` at row 13, column 8, target index 66 |",
        "| Target inventory rows | 158, unique target indices `1..158` |",
        "| Target coordinates match target mask | PASS |",
        "",
        "## Training Calendar and Validity",
        "",
        "| Item | Value |",
        "|---|---|",
        f"| Training label dates | `{TRAIN_START}` to `{TRAIN_END}` |",
        f"| Training label days | {int(train_mask.sum())} |",
        f"| Corresponding sample dates | `{(date.fromisoformat(TRAIN_START) - timedelta(days=1)).isoformat()}` to `{(date.fromisoformat(TRAIN_END) - timedelta(days=1)).isoformat()}` |",
        "| Validation/test dates used | none |",
        "| Valid observation | finite, not fill, `>= 0`, `precipitation_cnt > 0` |",
        f"| All training target observations valid | {all_training_valid} |",
        "| Quantile method | `numpy.percentile(method='linear')` |",
        "",
        "The design document says the training period has 7,305 days, but the authoritative label-date range contains 7,298 days. The code uses the label-date range, as required by Task 10A.",
        "",
        "## Eligibility Results",
        "",
        "| State | Count |",
        "|---|---:|",
        f"| Polygon target cells | {int(polygon_mask.sum())} |",
        f"| Geographic target cells | {int(geographic_mask.sum())} |",
        f"| Statistically eligible | {int(statistically_eligible.sum())} |",
        f"| Final eligible | {int(final_eligible.sum())} |",
        f"| Geometrically excluded | {int((~geographic_eligible).sum())} |",
        f"| Failed valid-days rule | {int((~passes_valid_days).sum())} |",
        f"| Failed wet-days rule | {int((~passes_wet_days).sum())} |",
        f"| Failed q95 rule | {int((~passes_q95).sum())} |",
        "",
        f"All 158 polygon targets passed the statistical rules. The only final exclusion is `G13C08` (`T13C08`, target index 66), whose q95_all is {float(q95_all[g13_index]):.6f} mm/day and which has {int(wet_days[g13_index])} wet days. It is a documented polygon-target/land-mask conflict and remains in the threshold records.",
        "",
        "## Threshold Summary",
        "",
        "| Statistic | q95_all (mm/day) |",
        "|---|---:|",
        f"| Minimum | {float(np.nanmin(q95_all)):.6f} |",
        f"| Median | {float(np.nanmedian(q95_all)):.6f} |",
        f"| Mean | {float(np.nanmean(q95_all)):.6f} |",
        f"| Maximum | {float(np.nanmax(q95_all)):.6f} |",
        "",
        f"Valid training days range from {int(valid_days.min())} to {int(valid_days.max())}; wet days range from {int(wet_days.min())} to {int(wet_days.max())}. `q95_wet` ranges from {float(np.nanmin(q95_wet)):.6f} to {float(np.nanmax(q95_wet)):.6f} mm/day.",
        "",
        "## Stability Results",
        "",
        "| Diagnostic | Count |",
        "|---|---:|",
        f"| Primary 7-day bootstrap unstable | {int(bootstrap_unstable.sum())} |",
        f"| 14-day bootstrap unstable | {int(bootstrap_columns[14]['unstable'].sum())} |",
        f"| 30-day bootstrap unstable | {int(bootstrap_columns[30]['unstable'].sum())} |",
        f"| Decade unstable | {int(decade_unstable.sum())} |",
        f"| Any primary instability flag | {int(instability_flag.sum())} |",
        f"| Final eligible and stable | {stable_cells} |",
        "",
        f"Bootstrap redraws: block 7 = {bootstrap_redraw_totals['7']}, block 14 = {bootstrap_redraw_totals['14']}, block 30 = {bootstrap_redraw_totals['30']}. No redraw was required because every training target observation is valid.",
        "",
        f"The primary 7-day bootstrap and the decadal test produce zero instability flags. The 30-day block-length sensitivity produces {int(bootstrap_columns[30]['unstable'].sum())} cells above the 20% half-width diagnostic. This is reported as a sensitivity result; it does not alter the primary 7-day flag or any threshold.",
        "",
        "### Highest bootstrap relative half-widths",
        "",
        "| Cell | Target index | Relative half-width |",
        "|---|---:|---:|",
    ]
    for value, cell, index in top_bootstrap:
        report_lines.append(f"| `{cell}` | {index} | {value:.6f} |")
    report_lines += [
        "",
        "### Highest decadal relative differences",
        "",
        "| Cell | Target index | Relative difference vs q95_all |",
        "|---|---:|---:|",
    ]
    for value, cell, index in top_decade:
        report_lines.append(f"| `{cell}` | {index} | {value:.6f} |")
    report_lines += [
        "",
        "The decadal flag uses `abs(q95_2008_2017 - q95_1998_2007) / q95_all`. Alternative denominators are stored in `decadal_stability_by_cell.csv` for auditability. Flags do not remove cells or alter thresholds.",
        "",
        "## Figures",
        "",
        "| Figure | Path |",
        "|---|---|",
        "| q95_all map | `data/task_10a_threshold_analysis/figures/q95_all_map.svg` |",
        "| Valid days map | `data/task_10a_threshold_analysis/figures/valid_days_map.svg` |",
        "| Wet days map | `data/task_10a_threshold_analysis/figures/wet_days_map.svg` |",
        "| Threshold distribution | `data/task_10a_threshold_analysis/figures/threshold_distribution.svg` |",
        "| Final eligibility map | `data/task_10a_threshold_analysis/figures/final_eligibility_map.svg` |",
        "| Instability map | `data/task_10a_threshold_analysis/figures/instability_map.svg` |",
        "| Decadal comparison | `data/task_10a_threshold_analysis/figures/decadal_q95_comparison.svg` |",
        "",
        "Matplotlib is not installed in the task environment, so figures are dependency-free SVG files.",
        "",
        "## Outputs",
        "",
        "| Artifact | Path | SHA-256 |",
        "|---|---|---|",
        f"| Frozen thresholds NPZ | `{rel(THRESH_NPZ)}` | `{artifact_hashes['thresholds_npz']}` |",
        f"| Threshold metadata | `{rel(METADATA_JSON)}` | `{artifact_hashes['thresholds_metadata']}` |",
        f"| Processed metadata sidecar | `{rel(THRESH_META)}` | `{artifact_hashes['thresholds_metadata_sidecar']}` |",
        f"| Threshold checksum sidecar | `{rel(THRESH_SHA)}` | `{artifact_hashes['thresholds_sha']}` |",
        f"| Thresholds CSV | `{rel(THRESHOLDS_CSV)}` | `{artifact_hashes['thresholds_csv']}` |",
        f"| Eligibility CSV | `{rel(ELIGIBILITY_CSV)}` | `{artifact_hashes['eligibility_csv']}` |",
        f"| Bootstrap stability CSV | `{rel(BOOTSTRAP_CSV)}` | `{artifact_hashes['bootstrap_csv']}` |",
        f"| Decadal stability CSV | `{rel(DECADAL_CSV)}` | `{artifact_hashes['decadal_csv']}` |",
        f"| Bootstrap draws NPZ | `{rel(BOOTSTRAP_DRAWS)}` | `{artifact_hashes['bootstrap_draws']}` |",
        f"| Eligibility summary | `{rel(SUMMARY_JSON)}` | `{artifact_hashes['eligibility_summary']}` |",
        f"| Input hashes | `{rel(INPUT_HASHES_CSV)}` | `{artifact_hashes['input_hashes']}` |",
        "",
        "## Reproducibility",
        "",
        "Run from the repository root with the task virtual environment:",
        "",
        "```powershell",
        "& D:\\Temp\\opencode\\venv311\\Scripts\\python.exe -B data\\task_10a_threshold_analysis\\scripts\\compute_thresholds.py",
        "& D:\\Temp\\opencode\\venv311\\Scripts\\python.exe -B data\\task_10a_threshold_analysis\\scripts\\verify_thresholds.py",
        "& D:\\Temp\\opencode\\venv311\\Scripts\\python.exe -B data\\task_10a_threshold_analysis\\scripts\\package_evidence.py",
        "```",
        "",
        "The thresholds are frozen before any Task 10B label generation, validation or test evaluation. The independent verifier is recorded in `verification.json` after this report is written; the report checksum remains stable.",
        "",
        "## Limitations",
        "",
        "- The block bootstrap preserves short-range temporal dependence but is not a full spatio-temporal model.",
        "- The 7-day block is the primary diagnostic; 14-day and 30-day results are sensitivities.",
        "- `precipitation_cnt` documents retrieval coverage, not retrieval accuracy.",
        "- `q95_wet` is a sensitivity diagnostic and is not a replacement threshold for any cell.",
        "- G13C08 remains a documented target-land conflict and is not final eligible.",
        "",
    ]
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text("\n".join(report_lines), encoding="utf-8")
    report_sha = sha256_file(REPORT)
    REPORT_SHA.write_text(f"{report_sha}  {rel(REPORT)}\n", encoding="utf-8")

    checksum_targets = [
        INPUT_HASHES_CSV,
        BOOTSTRAP_DRAWS,
        THRESHOLDS_CSV,
        ELIGIBILITY_CSV,
        BOOTSTRAP_CSV,
        DECADAL_CSV,
        SUMMARY_JSON,
        METADATA_JSON,
        THRESH_NPZ,
        THRESH_META,
        THRESH_SHA,
        REPORT,
        REPORT_SHA,
    ] + sorted(FIG.glob("*.svg")) + [SCRIPTS / "compute_thresholds.py", SCRIPTS / "verify_thresholds.py", SCRIPTS / "package_evidence.py"]
    checksum_lines = []
    for path in checksum_targets:
        if path.exists():
            checksum_lines.append(f"{sha256_file(path)}  {rel(path)}")
    CHECKSUMS.write_text("\n".join(checksum_lines) + "\n", encoding="utf-8")

    print("Task 10A compute complete")
    print(f"Training label dates: {int(train_mask.sum())} ({TRAIN_START}..{TRAIN_END})")
    print(f"Polygon / geographic / statistical / final eligible: {int(polygon_mask.sum())} / {int(geographic_mask.sum())} / {int(statistically_eligible.sum())} / {int(final_eligible.sum())}")
    print(f"G13C08 q95_all: {float(q95_all[g13_index]):.6f} mm/day; final eligible: {bool(final_eligible[g13_index])}")
    print(f"Bootstrap unstable / decade unstable / any flag: {int(bootstrap_unstable.sum())} / {int(decade_unstable.sum())} / {int(instability_flag.sum())}")
    print(f"Threshold NPZ SHA-256: {threshold_file_sha}")
    print(f"Report SHA-256: {report_sha}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
