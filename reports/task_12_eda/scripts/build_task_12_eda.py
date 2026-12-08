from __future__ import annotations

import ast
import csv
import hashlib
import json
import math
import platform
import struct
import sys
import zipfile
import zlib
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[3]
OUTPUT_DIR = PROJECT_ROOT / "reports" / "task_12_eda"
FIGURE_DIR = OUTPUT_DIR / "figures"
SCRIPTS_DIR = OUTPUT_DIR / "scripts"
TESTS_DIR = OUTPUT_DIR / "tests"

SAMPLE_INDEX_PATH = PROJECT_ROOT / "data" / "processed" / "task_10c" / "sample_index.npz"
SERIES_PATH = PROJECT_ROOT / "data" / "processed" / "imerg_v07_manabi_timeseries.npz"
THRESHOLDS_PATH = PROJECT_ROOT / "data" / "processed" / "imerg_v07_manabi_thresholds.npz"
BLOCK_ASSIGNMENT_PATH = PROJECT_ROOT / "data" / "processed" / "task_10f" / "spatial_block_assignment.csv"
APPROVED_CONFIG_PATH = PROJECT_ROOT / "data" / "processed" / "task_10f" / "approved_configuration.json"

TRAIN_SAMPLES = 1_145_786
TRAIN_LABEL_DATES = 7_298
TRAIN_HISTORY_DAYS = 7_304
TRAIN_LABEL_START = "1998-01-08"
TRAIN_LABEL_END = "2017-12-31"
TRAIN_HISTORY_START = "1998-01-01"
TRAIN_HISTORY_END = "2017-12-30"

CELL_COUNT = 157
GRID_ROWS = 29
GRID_COLS = 21
HISTORY_STEPS = 7

DENIED_MEMBERS = {
    "label_observation_valid.npy",
    "split.npy",
    "validation_sample_index.npy",
    "test_sample_index.npy",
    "test_context_mask.npy",
}


class ReadIsolationError(RuntimeError):
    pass


def relative_path(path: Path) -> str:
    return path.resolve().relative_to(PROJECT_ROOT.resolve()).as_posix()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path: Path, payload: Any) -> None:
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, Any]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def read_csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


class DeflatePrefixStream:
    def __init__(self, raw_file: Any, data_offset: int, compressed_size: int, chunk_size: int = 256) -> None:
        self.raw_file = raw_file
        self.raw_file.seek(data_offset)
        self.remaining_compressed = int(compressed_size)
        self.chunk_size = int(chunk_size)
        self.decompressor = zlib.decompressobj(-15)
        self.pending = b""
        self.compressed_bytes_read = 0
        self.decompressed_bytes = 0

    def read_exact(self, byte_count: int) -> bytes:
        if byte_count < 0:
            raise ValueError("byte_count must be non-negative")
        if byte_count == 0:
            return b""
        output = bytearray()
        while len(output) < byte_count:
            if self.pending:
                compressed = self.pending
                self.pending = b""
            elif self.remaining_compressed > 0:
                take = min(self.chunk_size, self.remaining_compressed)
                compressed = self.raw_file.read(take)
                if not compressed:
                    raise ReadIsolationError("compressed member ended before requested prefix")
                self.remaining_compressed -= len(compressed)
                self.compressed_bytes_read += len(compressed)
            else:
                raise ReadIsolationError("compressed member exhausted before requested prefix")
            remaining = byte_count - len(output)
            produced = self.decompressor.decompress(compressed, remaining)
            output.extend(produced)
            self.pending = self.decompressor.unconsumed_tail
            if not produced and not self.pending and self.remaining_compressed == 0:
                raise ReadIsolationError("deflate stream exhausted before requested prefix")
        self.decompressed_bytes += byte_count
        return bytes(output)


class Task12Reader:
    def __init__(self) -> None:
        self.records: list[dict[str, Any]] = []

    def denied_reason(self, archive_path: Path, member: str) -> str | None:
        name = archive_path.name
        if archive_path == SAMPLE_INDEX_PATH and member == "split.npy":
            return "mixed split metadata is not required"
        if member in DENIED_MEMBERS:
            return "member is denied by Task12 isolation policy"
        if name in {"mlp_validation.npz", "mlp_test.npz"}:
            return "validation/test NPZ archive is denied"
        if name == "mlp_inputs_raw.npz":
            return "mixed raw MLP archive is not used by Task12"
        if name == "fold_manifest.npz" and (member.startswith("validation_") or member.startswith("test_")):
            return "validation/test fold member is denied"
        return None

    def _local_data_offset(self, raw_file: Any, info: zipfile.ZipInfo) -> tuple[int, int]:
        raw_file.seek(info.header_offset)
        local_header = raw_file.read(30)
        if len(local_header) != 30 or local_header[:4] != b"PK\x03\x04":
            raise ReadIsolationError(f"invalid local header for {info.filename}")
        flags = struct.unpack_from("<H", local_header, 6)[0]
        if flags & 0x1:
            raise ReadIsolationError("encrypted NPZ members are not supported")
        name_length = struct.unpack_from("<H", local_header, 26)[0]
        extra_length = struct.unpack_from("<H", local_header, 28)[0]
        data_offset = info.header_offset + 30 + name_length + extra_length
        return data_offset, flags

    def read_prefix(
        self,
        archive_path: Path,
        member: str,
        n_rows: int,
        reason: str,
        split_scope: str,
    ) -> np.ndarray:
        archive_path = archive_path.resolve()
        denied = self.denied_reason(archive_path, member)
        if denied:
            raise ReadIsolationError(f"denied member {relative_path(archive_path)}:{member}: {denied}")

        with zipfile.ZipFile(archive_path, "r") as archive:
            try:
                info = archive.getinfo(member)
            except KeyError as exc:
                raise ReadIsolationError(f"missing member {member} in {relative_path(archive_path)}") from exc
            if info.compress_type != zipfile.ZIP_DEFLATED:
                raise ReadIsolationError(
                    f"unsupported compression method {info.compress_type} for {relative_path(archive_path)}:{member}"
                )
            with archive_path.open("rb") as raw_file:
                data_offset, _ = self._local_data_offset(raw_file, info)
                stream = DeflatePrefixStream(raw_file, data_offset, info.compress_size)
                first = stream.read_exact(10)
                if first[:6] != b"\x93NUMPY":
                    raise ReadIsolationError("invalid NPY magic")
                major = first[6]
                if major == 1:
                    header_start = 10
                    header_payload_length = int.from_bytes(first[8:10], "little", signed=False)
                    header_total = 10 + header_payload_length
                    header_bytes = first + stream.read_exact(header_total - 10)
                elif major in (2, 3):
                    first = first + stream.read_exact(2)
                    header_start = 12
                    header_payload_length = int.from_bytes(first[8:12], "little", signed=False)
                    header_total = 12 + header_payload_length
                    header_bytes = first + stream.read_exact(header_total - 12)
                else:
                    raise ReadIsolationError(f"unsupported NPY version {major}")

                header_text = header_bytes[header_start:header_total].decode("latin1")
                header = ast.literal_eval(header_text.strip())
                dtype = np.dtype(header["descr"])
                shape = tuple(int(value) for value in header["shape"])
                fortran_order = bool(header["fortran_order"])
                if dtype.hasobject:
                    raise ReadIsolationError("object dtype is not permitted")
                if fortran_order:
                    raise ReadIsolationError("Fortran-order prefix extraction is not permitted")
                if not shape:
                    raise ReadIsolationError("scalar arrays are not read by this reader")
                if n_rows < 0 or n_rows > shape[0]:
                    raise ReadIsolationError(f"n_rows {n_rows} outside shape {shape}")

                trailing_items = int(np.prod(shape[1:], dtype=np.int64)) if len(shape) > 1 else 1
                row_bytes = trailing_items * dtype.itemsize
                payload_bytes = n_rows * row_bytes
                member_payload_bytes = shape[0] * row_bytes
                if info.file_size != header_total + member_payload_bytes:
                    raise ReadIsolationError("NPY header/file-size contract mismatch")
                payload = stream.read_exact(payload_bytes)
                expected_total = header_total + payload_bytes
                if stream.decompressed_bytes != expected_total:
                    raise ReadIsolationError("decompressed byte-count mismatch")
                if n_rows < shape[0] and stream.compressed_bytes_read >= info.compress_size:
                    raise ReadIsolationError("prefix read consumed the entire compressed member")
                array = np.frombuffer(payload, dtype=dtype)
                if len(shape) > 1:
                    array = array.reshape((n_rows,) + shape[1:], order="C")
                else:
                    array = array[:n_rows]
                array = array.copy()

                record = {
                    "archive": relative_path(archive_path),
                    "member": member,
                    "compression_method": "DEFLATED",
                    "compression_code": int(info.compress_type),
                    "allowed": True,
                    "reason": reason,
                    "split_scope": split_scope,
                    "header_byte_range_uncompressed": [0, header_total],
                    "payload_byte_range_uncompressed": [header_total, header_total + payload_bytes],
                    "header_uncompressed_bytes": int(header_total),
                    "payload_uncompressed_bytes": int(payload_bytes),
                    "decompressed_bytes": int(stream.decompressed_bytes),
                    "expected_decompressed_bytes": int(expected_total),
                    "member_uncompressed_bytes": int(info.file_size),
                    "uncompressed_bytes_not_decompressed": int(info.file_size - stream.decompressed_bytes),
                    "compressed_data_offset": int(data_offset),
                    "compressed_member_bytes": int(info.compress_size),
                    "compressed_bytes_read": int(stream.compressed_bytes_read),
                    "shape": list(shape),
                    "dtype": str(dtype),
                    "fortran_order": False,
                    "rows_read": int(n_rows),
                    "rows_total": int(shape[0]),
                    "strict_train_prefix": bool(n_rows < shape[0]),
                }
                self.records.append(record)
                return array


def fmt(value: float, digits: int = 6) -> str:
    return f"{float(value):.{digits}f}"


def percentile(values: np.ndarray, percent: float) -> float:
    if values.size == 0:
        return float("nan")
    return float(np.percentile(values, percent))


def svg_text(x: float, y: float, text: str, size: int = 13, anchor: str = "start", weight: str = "normal", fill: str = "#222222") -> str:
    safe = (
        str(text)
        .replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
    )
    return (
        f'<text x="{x:.2f}" y="{y:.2f}" font-family="Segoe UI, Arial, sans-serif" '
        f'font-size="{size}" text-anchor="{anchor}" font-weight="{weight}" fill="{fill}">{safe}</text>'
    )


def svg_rect(x: float, y: float, width: float, height: float, fill: str, stroke: str = "none", stroke_width: float = 0.0, opacity: float = 1.0) -> str:
    return (
        f'<rect x="{x:.2f}" y="{y:.2f}" width="{width:.2f}" height="{height:.2f}" '
        f'fill="{fill}" stroke="{stroke}" stroke-width="{stroke_width:.2f}" opacity="{opacity:.3f}"/>'
    )


def svg_line(x1: float, y1: float, x2: float, y2: float, stroke: str, width: float = 1.0, dash: str = "") -> str:
    dash_attr = f' stroke-dasharray="{dash}"' if dash else ""
    return f'<line x1="{x1:.2f}" y1="{y1:.2f}" x2="{x2:.2f}" y2="{y2:.2f}" stroke="{stroke}" stroke-width="{width:.2f}"{dash_attr}/>'


def svg_polyline(points: list[tuple[float, float]], stroke: str, width: float = 2.0) -> str:
    coords = " ".join(f"{x:.2f},{y:.2f}" for x, y in points)
    return f'<polyline points="{coords}" fill="none" stroke="{stroke}" stroke-width="{width:.2f}"/>'


def svg_document(width: int, height: int, title: str, description: str, body: list[str]) -> str:
    return "\n".join(
        [
            '<?xml version="1.0" encoding="UTF-8"?>',
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}" role="img">',
            f"<title>{title}</title>",
            f"<desc>{description}</desc>",
            svg_rect(0, 0, width, height, "#ffffff"),
            *body,
            "</svg>",
        ]
    ) + "\n"


def write_svg(path: Path, content: str) -> None:
    path.write_text(content, encoding="utf-8", newline="\n")


def blend_color(value: float, minimum: float, maximum: float, palette: list[tuple[int, int, int]]) -> str:
    if not math.isfinite(value):
        return "#d9d9d9"
    if maximum <= minimum:
        normalized = 0.0
    else:
        normalized = min(1.0, max(0.0, (value - minimum) / (maximum - minimum)))
    position = normalized * (len(palette) - 1)
    index = min(len(palette) - 2, int(math.floor(position)))
    fraction = position - index
    first = palette[index]
    second = palette[index + 1]
    values = [round(first[i] + (second[i] - first[i]) * fraction) for i in range(3)]
    return f"#{values[0]:02x}{values[1]:02x}{values[2]:02x}"


def render_cell_map(
    path: Path,
    title: str,
    subtitle: str,
    values: dict[tuple[int, int], float],
    minimum: float,
    maximum: float,
    value_label: str,
    palette: list[tuple[int, int, int]],
) -> None:
    width = 560
    height = 680
    left = 88
    top = 92
    cell_size = 18
    grid_width = GRID_COLS * cell_size
    grid_height = GRID_ROWS * cell_size
    body: list[str] = []
    body.append(svg_text(left, 38, title, size=20, weight="700"))
    body.append(svg_text(left, 62, subtitle, size=12, fill="#555555"))
    for row in range(GRID_ROWS):
        for col in range(GRID_COLS):
            key = (row, col)
            if key in values:
                fill = blend_color(values[key], minimum, maximum, palette)
            else:
                fill = "#f0f0f0"
            body.append(
                svg_rect(
                    left + col * cell_size,
                    top + row * cell_size,
                    cell_size,
                    cell_size,
                    fill,
                    "#c7c7c7",
                    0.35,
                )
            )
    body.append(svg_rect(left, top, grid_width, grid_height, "none", "#666666", 1.2))
    body.append(svg_text(left - 10, top + 6, "North", size=11, anchor="end"))
    body.append(svg_text(left - 10, top + grid_height, "South", size=11, anchor="end"))
    body.append(svg_text(left, top + grid_height + 26, "West", size=11))
    body.append(svg_text(left + grid_width, top + grid_height + 26, "East", size=11, anchor="end"))
    body.append(svg_text(left + grid_width / 2, top + grid_height + 48, "21-column IMERG grid", size=11, anchor="middle", fill="#555555"))

    bar_x = left + grid_width + 30
    bar_y = top + 40
    bar_height = grid_height - 80
    steps = 100
    for index in range(steps):
        value = minimum + (maximum - minimum) * index / (steps - 1)
        body.append(svg_rect(bar_x, bar_y + bar_height * (1 - (index + 1) / steps), 18, bar_height / steps + 0.5, blend_color(value, minimum, maximum, palette)))
    body.append(svg_rect(bar_x, bar_y, 18, bar_height, "none", "#555555", 0.8))
    for fraction in (0.0, 0.25, 0.5, 0.75, 1.0):
        value = minimum + (maximum - minimum) * fraction
        y = bar_y + bar_height * (1 - fraction)
        body.append(svg_line(bar_x + 18, y, bar_x + 24, y, "#555555", 0.8))
        body.append(svg_text(bar_x + 28, y + 4, f"{value:.3f}", size=10, fill="#444444"))
    body.append(svg_text(bar_x + 34, bar_y - 12, value_label, size=10, fill="#444444"))
    body.append(svg_text(left, 650, "Only training-period target cells are shown. Non-target grid cells are grey.", size=11, fill="#555555"))
    write_svg(path, svg_document(width, height, title, subtitle, body))


def render_monthly_prevalence(path: Path, rows: list[dict[str, Any]], overall: float) -> None:
    width = 980
    height = 500
    left = 88
    top = 82
    plot_width = 840
    plot_height = 340
    values = [float(row["prevalence"]) for row in rows]
    maximum = max(values + [overall, 0.001]) * 1.12
    body: list[str] = []
    body.append(svg_text(left, 40, "Training label prevalence by month", size=20, weight="700"))
    body.append(svg_text(left, 62, "Monthly positive-label share across 157 eligible target cells", size=12, fill="#555555"))
    for tick in range(6):
        value = maximum * tick / 5
        y = top + plot_height - plot_height * value / maximum
        body.append(svg_line(left, y, left + plot_width, y, "#e3e3e3", 0.8))
        body.append(svg_text(left - 10, y + 4, f"{value:.3f}", size=10, anchor="end", fill="#555555"))
    body.append(svg_line(left, top, left, top + plot_height, "#444444", 1.0))
    body.append(svg_line(left, top + plot_height, left + plot_width, top + plot_height, "#444444", 1.0))
    points: list[tuple[float, float]] = []
    for index, row in enumerate(rows):
        x = left + (plot_width * index / max(1, len(rows) - 1))
        y = top + plot_height - plot_height * float(row["prevalence"]) / maximum
        points.append((x, y))
    body.append(svg_polyline(points, "#1f5fa8", 2.0))
    for index, row in enumerate(rows):
        if row["period"].endswith("-01") or index == 0:
            x = left + (plot_width * index / max(1, len(rows) - 1))
            body.append(svg_line(x, top + plot_height, x, top + plot_height + 5, "#444444", 0.8))
            body.append(svg_text(x, top + plot_height + 20, row["period"][:4], size=10, anchor="middle", fill="#555555"))
    body.append(svg_text(left, top + plot_height + 48, "Month", size=11, anchor="middle"))
    body.append(svg_text(left - 54, top + plot_height / 2, "Prevalence", size=11, anchor="middle"))
    body.append(svg_text(left + plot_width, top + 16, f"Overall train prevalence: {overall:.4f}", size=11, anchor="end", fill="#555555"))
    write_svg(path, svg_document(width, height, "Training label prevalence by month", "Monthly training-only label prevalence", body))


def render_precipitation_histogram(path: Path, counts: list[int], bin_labels: list[str], total: int) -> None:
    width = 900
    height = 520
    left = 90
    top = 82
    plot_width = 760
    plot_height = 330
    log_counts = [math.log10(value + 1) for value in counts]
    maximum = max(log_counts + [1.0])
    body: list[str] = []
    body.append(svg_text(left, 40, "Training daily precipitation distribution", size=20, weight="700"))
    body.append(svg_text(left, 62, "Target-cell daily values, 1998-01-01 to 2017-12-30", size=12, fill="#555555"))
    for tick in range(5):
        value = maximum * tick / 4
        y = top + plot_height - plot_height * value / maximum
        body.append(svg_line(left, y, left + plot_width, y, "#e3e3e3", 0.8))
        body.append(svg_text(left - 10, y + 4, f"{int(round(10 ** value - 1)):,}", size=10, anchor="end", fill="#555555"))
    bar_width = plot_width / max(1, len(counts))
    for index, count in enumerate(counts):
        x = left + index * bar_width + bar_width * 0.12
        height_value = plot_height * log_counts[index] / maximum
        y = top + plot_height - height_value
        body.append(svg_rect(x, y, bar_width * 0.76, height_value, "#2b6ea6"))
        body.append(svg_text(x + bar_width * 0.38, top + plot_height + 18, bin_labels[index], size=9, anchor="middle", fill="#444444"))
    body.append(svg_line(left, top + plot_height, left + plot_width, top + plot_height, "#444444", 1.0))
    body.append(svg_text(left, top + plot_height + 48, "Daily precipitation bin (mm/day)", size=11, anchor="middle"))
    body.append(svg_text(left - 54, top + plot_height / 2, "Count (log scale)", size=11, anchor="middle"))
    body.append(svg_text(left + plot_width, top + 16, f"Total target-cell days: {total:,}", size=11, anchor="end", fill="#555555"))
    write_svg(path, svg_document(width, height, "Training daily precipitation distribution", "Histogram of training-only target-cell daily precipitation", body))


def render_monthly_climatology(path: Path, rows: list[dict[str, Any]]) -> None:
    width = 920
    height = 520
    left = 90
    top = 82
    plot_width = 760
    plot_height = 320
    maximum = max(float(row["p90"]) for row in rows) * 1.15 + 0.001
    body: list[str] = []
    body.append(svg_text(left, 40, "Training precipitation monthly climatology", size=20, weight="700"))
    body.append(svg_text(left, 62, "Mean target-cell precipitation with p10-p90 whiskers", size=12, fill="#555555"))
    for tick in range(5):
        value = maximum * tick / 4
        y = top + plot_height - plot_height * value / maximum
        body.append(svg_line(left, y, left + plot_width, y, "#e3e3e3", 0.8))
        body.append(svg_text(left - 10, y + 4, f"{value:.2f}", size=10, anchor="end", fill="#555555"))
    bar_width = plot_width / 12
    for index, row in enumerate(rows):
        center = left + index * bar_width + bar_width / 2
        mean = float(row["mean"])
        p10 = float(row["p10"])
        p90 = float(row["p90"])
        bar_height = plot_height * mean / maximum
        body.append(svg_rect(center - bar_width * 0.28, top + plot_height - bar_height, bar_width * 0.56, bar_height, "#2b6ea6"))
        y10 = top + plot_height - plot_height * p10 / maximum
        y90 = top + plot_height - plot_height * p90 / maximum
        body.append(svg_line(center, y10, center, y90, "#333333", 1.0))
        body.append(svg_line(center - 8, y10, center + 8, y10, "#333333", 1.0))
        body.append(svg_line(center - 8, y90, center + 8, y90, "#333333", 1.0))
        body.append(svg_text(center, top + plot_height + 20, f"{int(row['month']):02d}", size=10, anchor="middle", fill="#444444"))
    body.append(svg_line(left, top + plot_height, left + plot_width, top + plot_height, "#444444", 1.0))
    body.append(svg_text(left + plot_width / 2, top + plot_height + 48, "Month", size=11, anchor="middle"))
    body.append(svg_text(left - 54, top + plot_height / 2, "mm/day", size=11, anchor="middle"))
    body.append(svg_text(left + plot_width, top + 16, "Training-period target cells only", size=11, anchor="end", fill="#555555"))
    write_svg(path, svg_document(width, height, "Training precipitation monthly climatology", "Monthly climatology of training-only target-cell precipitation", body))


def log_scale(value: float, floor: float) -> float:
    return math.log10(max(value, floor) + floor)


def render_lag_boxplots(path: Path, lag_rows: list[dict[str, Any]]) -> None:
    width = 980
    height = 540
    left = 100
    top = 92
    plot_width = 790
    plot_height = 320
    floor = 0.01
    maximum = max(float(row["positive_p95"]) for row in lag_rows) * 1.1 + floor
    minimum = max(floor, min(float(row["positive_p05"]) for row in lag_rows))
    body: list[str] = []
    body.append(svg_text(left, 40, "Raw training seven-day MLP lag distribution", size=20, weight="700"))
    body.append(svg_text(left, 62, "Boxes use positive precipitation values only; zero fractions are annotated", size=12, fill="#555555"))
    for tick in [0.01, 0.1, 1.0, 10.0, 100.0]:
        if tick < minimum * 0.5 or tick > maximum * 2.0:
            continue
        fraction = (log_scale(tick, floor) - log_scale(minimum, floor)) / (log_scale(maximum, floor) - log_scale(minimum, floor))
        y = top + plot_height - plot_height * fraction
        body.append(svg_line(left, y, left + plot_width, y, "#e3e3e3", 0.8))
        body.append(svg_text(left - 10, y + 4, f"{tick:g}", size=10, anchor="end", fill="#555555"))
    box_width = plot_width / len(lag_rows) * 0.48
    for index, row in enumerate(lag_rows):
        center = left + (index + 0.5) * plot_width / len(lag_rows)
        p05 = float(row["positive_p05"])
        p25 = float(row["positive_p25"])
        p50 = float(row["positive_p50"])
        p75 = float(row["positive_p75"])
        p95 = float(row["positive_p95"])
        mean = float(row["positive_mean"])
        span = log_scale(maximum, floor) - log_scale(minimum, floor)

        def y_for(value: float) -> float:
            fraction = (log_scale(value, floor) - log_scale(minimum, floor)) / span
            return top + plot_height - plot_height * min(1.0, max(0.0, fraction))

        body.append(svg_line(center, y_for(p05), center, y_for(p95), "#444444", 1.2))
        body.append(svg_line(center - box_width / 2, y_for(p25), center + box_width / 2, y_for(p25), "#444444", 1.2))
        body.append(svg_line(center - box_width / 2, y_for(p75), center + box_width / 2, y_for(p75), "#444444", 1.2))
        body.append(svg_rect(center - box_width / 2, y_for(p75), box_width, y_for(p25) - y_for(p75), "#8ebad9", "#333333", 1.0))
        body.append(svg_line(center - box_width / 2, y_for(p50), center + box_width / 2, y_for(p50), "#173f5f", 2.0))
        body.append(f'<circle cx="{center:.2f}" cy="{y_for(mean):.2f}" r="3.2" fill="#d73027"/>')
        body.append(svg_text(center, top + plot_height + 22, f"{int(row['lag_days_before_label'])}d", size=10, anchor="middle", fill="#444444"))
        body.append(svg_text(center, top + plot_height + 38, f"0={float(row['zero_fraction']):.2f}", size=9, anchor="middle", fill="#666666"))
    body.append(svg_line(left, top + plot_height, left + plot_width, top + plot_height, "#444444", 1.0))
    body.append(svg_text(left + plot_width / 2, top + plot_height + 58, "Lag before label date (1d = most recent history day)", size=11, anchor="middle"))
    body.append(svg_text(left - 54, top + plot_height / 2, "mm/day (log scale)", size=11, anchor="middle"))
    body.append(svg_text(left + plot_width, top + 16, f"Train samples: {int(lag_rows[0]['count']):,}", size=11, anchor="end", fill="#555555"))
    write_svg(path, svg_document(width, height, "Raw training seven-day MLP lag distribution", "Boxplots of raw training-only lag values", body))


def build_input_records(reader: Task12Reader) -> dict[str, np.ndarray]:
    series = {
        "precipitation": reader.read_prefix(SERIES_PATH, "precipitation.npy", TRAIN_HISTORY_DAYS, "confirmed training history prefix", "train"),
        "precipitation_cnt": reader.read_prefix(SERIES_PATH, "precipitation_cnt.npy", TRAIN_HISTORY_DAYS, "confirmed training history prefix", "train"),
        "dates": reader.read_prefix(SERIES_PATH, "dates.npy", TRAIN_HISTORY_DAYS, "confirmed training history prefix", "train"),
        "lat": reader.read_prefix(SERIES_PATH, "lat.npy", GRID_ROWS, "static grid metadata", "static"),
        "lon": reader.read_prefix(SERIES_PATH, "lon.npy", GRID_COLS, "static grid metadata", "static"),
    }
    sample_index = {
        "label_date_indices": reader.read_prefix(SAMPLE_INDEX_PATH, "label_date_indices.npy", TRAIN_SAMPLES, "confirmed training sample prefix", "train"),
        "history_indices": reader.read_prefix(SAMPLE_INDEX_PATH, "history_indices.npy", TRAIN_SAMPLES, "confirmed training sample prefix", "train"),
        "target_cell_ids": reader.read_prefix(SAMPLE_INDEX_PATH, "target_cell_ids.npy", TRAIN_SAMPLES, "confirmed training sample prefix", "train"),
        "target_storage_rows": reader.read_prefix(SAMPLE_INDEX_PATH, "target_storage_rows.npy", TRAIN_SAMPLES, "confirmed training sample prefix", "train"),
        "target_storage_cols": reader.read_prefix(SAMPLE_INDEX_PATH, "target_storage_cols.npy", TRAIN_SAMPLES, "confirmed training sample prefix", "train"),
        "label_date": reader.read_prefix(SAMPLE_INDEX_PATH, "label_date.npy", TRAIN_SAMPLES, "confirmed training sample prefix", "train"),
        "labels": reader.read_prefix(SAMPLE_INDEX_PATH, "labels.npy", TRAIN_SAMPLES, "confirmed training sample prefix", "train"),
    }
    thresholds = {
        "target_cell_id": reader.read_prefix(THRESHOLDS_PATH, "target_cell_id.npy", 158, "static threshold metadata", "static"),
        "q95_all": reader.read_prefix(THRESHOLDS_PATH, "q95_all.npy", 158, "static threshold metadata", "static"),
        "final_eligible": reader.read_prefix(THRESHOLDS_PATH, "final_eligible.npy", 158, "static threshold metadata", "static"),
    }
    return {"series": series, "sample_index": sample_index, "thresholds": thresholds}


def validate_prefixes(data: dict[str, np.ndarray]) -> dict[str, Any]:
    series = data["series"]
    sample_index = data["sample_index"]
    if series["precipitation"].shape != (TRAIN_HISTORY_DAYS, GRID_ROWS, GRID_COLS):
        raise RuntimeError("unexpected precipitation prefix shape")
    if sample_index["labels"].shape != (TRAIN_SAMPLES,):
        raise RuntimeError("unexpected label prefix shape")
    if len(np.unique(sample_index["target_cell_ids"])) != CELL_COUNT:
        raise RuntimeError("unexpected target cell count")
    if not np.all(np.isin(sample_index["labels"], np.array([0, 1], dtype=np.int8))):
        raise RuntimeError("training labels contain a value other than 0 or 1")
    if str(series["dates"][0]) != TRAIN_HISTORY_START or str(series["dates"][-1]) != TRAIN_HISTORY_END:
        raise RuntimeError("training history date prefix does not match the approved range")
    if str(sample_index["label_date"][0]) != TRAIN_LABEL_START or str(sample_index["label_date"][-1]) != TRAIN_LABEL_END:
        raise RuntimeError("training label date prefix does not match the approved range")
    history = sample_index["history_indices"]
    label_indices = sample_index["label_date_indices"]
    if history.shape != (TRAIN_SAMPLES, HISTORY_STEPS):
        raise RuntimeError("unexpected history prefix shape")
    if np.any(history < 0) or np.any(history >= TRAIN_HISTORY_DAYS):
        raise RuntimeError("history index outside the approved training history span")
    if np.any(history >= label_indices[:, None]):
        raise RuntimeError("history index does not precede its label date")
    if np.any(np.diff(history, axis=1) != 1):
        raise RuntimeError("history indices are not consecutive")
    if np.any(label_indices < HISTORY_STEPS) or np.any(label_indices > TRAIN_HISTORY_DAYS):
        raise RuntimeError("label date index outside the approved training prefix")
    valid = (
        np.isfinite(series["precipitation"])
        & (series["precipitation"] >= 0)
        & (series["precipitation_cnt"] > 0)
    )
    if not np.all(valid):
        raise RuntimeError("training precipitation prefix contains invalid observations")
    return {
        "train_samples": int(TRAIN_SAMPLES),
        "train_label_dates": int(TRAIN_LABEL_DATES),
        "train_history_days": int(TRAIN_HISTORY_DAYS),
        "target_cells": int(CELL_COUNT),
        "label_date_start": TRAIN_LABEL_START,
        "label_date_end": TRAIN_LABEL_END,
        "history_date_start": TRAIN_HISTORY_START,
        "history_date_end": TRAIN_HISTORY_END,
        "history_precedes_label": True,
        "history_within_training_span": True,
        "history_consecutive": True,
        "precipitation_valid": True,
        "labels_binary": True,
    }


def build_cell_table(block_rows: list[dict[str, str]], sample_index: dict[str, np.ndarray], series: dict[str, np.ndarray], thresholds: dict[str, np.ndarray]) -> tuple[list[dict[str, Any]], dict[str, float], np.ndarray]:
    block_rows = sorted(block_rows, key=lambda row: int(row["target_index"]))
    cell_ids = [row["target_cell_id"] for row in block_rows]
    if len(cell_ids) != CELL_COUNT or len(set(cell_ids)) != CELL_COUNT:
        raise RuntimeError("unexpected block assignment cell inventory")
    id_to_pos = {cell_id: index for index, cell_id in enumerate(cell_ids)}
    sample_positions = np.array([id_to_pos[str(value)] for value in sample_index["target_cell_ids"]], dtype=np.int16)
    labels = sample_index["labels"].astype(np.int64)
    sample_counts = np.bincount(sample_positions, minlength=CELL_COUNT).astype(np.int64)
    positive_counts = np.bincount(sample_positions, weights=labels, minlength=CELL_COUNT).astype(np.int64)
    negative_counts = sample_counts - positive_counts
    rows = np.array([int(row["storage_row"]) for row in block_rows], dtype=np.int64)
    cols = np.array([int(row["storage_col"]) for row in block_rows], dtype=np.int64)
    precip = series["precipitation"][:, rows, cols]
    precip_cnt = series["precipitation_cnt"][:, rows, cols]
    valid = np.isfinite(precip) & (precip >= 0) & (precip_cnt > 0)
    wet = (precip > 0) & valid
    wet_days = wet.sum(axis=0).astype(np.int64)
    mean_precip = np.where(valid, precip, np.nan)
    cell_means = np.nanmean(mean_precip, axis=0)
    q95_lookup = {str(cell): float(q95) for cell, q95 in zip(thresholds["target_cell_id"], thresholds["q95_all"])}
    eligible_lookup = {str(cell): bool(value) for cell, value in zip(thresholds["target_cell_id"], thresholds["final_eligible"])}
    table: list[dict[str, Any]] = []
    for index, row in enumerate(block_rows):
        total = int(sample_counts[index])
        positive = int(positive_counts[index])
        negative = int(negative_counts[index])
        prevalence = positive / total if total else float("nan")
        table.append(
            {
                "target_cell_id": row["target_cell_id"],
                "cell_id": row["cell_id"],
                "target_index": int(row["target_index"]),
                "storage_row": int(row["storage_row"]),
                "storage_col": int(row["storage_col"]),
                "latitude": float(row["latitude"]),
                "longitude": float(row["longitude"]),
                "block_id_4": row["block_id_4"],
                "block_id_5": row["block_id_5"],
                "train_samples": total,
                "train_positive": positive,
                "train_negative": negative,
                "train_prevalence": prevalence,
                "train_history_days": int(TRAIN_HISTORY_DAYS),
                "train_wet_days": int(wet_days[index]),
                "train_wet_fraction": float(wet_days[index] / TRAIN_HISTORY_DAYS),
                "train_mean_precipitation": float(cell_means[index]),
                "q95_all": q95_lookup[row["target_cell_id"]],
                "final_eligible": eligible_lookup[row["target_cell_id"]],
            }
        )
    overall = {
        "train_samples": int(sample_counts.sum()),
        "train_positive": int(positive_counts.sum()),
        "train_negative": int(negative_counts.sum()),
        "train_prevalence": float(positive_counts.sum() / sample_counts.sum()),
    }
    return table, overall, sample_positions


def build_temporal_table(sample_index: dict[str, np.ndarray], overall: dict[str, float]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    label_dates = sample_index["label_date"].astype(str)
    labels = sample_index["labels"].astype(np.int64)
    unique_dates, inverse = np.unique(label_dates, return_inverse=True)
    date_samples = np.bincount(inverse, minlength=len(unique_dates)).astype(np.int64)
    date_positive = np.bincount(inverse, weights=labels, minlength=len(unique_dates)).astype(np.int64)
    if len(unique_dates) != TRAIN_LABEL_DATES:
        raise RuntimeError("unexpected unique training label date count")
    monthly: dict[str, dict[str, int]] = defaultdict(lambda: {"label_dates": 0, "samples": 0, "positives": 0})
    yearly: dict[str, dict[str, int]] = defaultdict(lambda: {"label_dates": 0, "samples": 0, "positives": 0})
    for index, date in enumerate(unique_dates):
        month = str(date)[:7]
        year = str(date)[:4]
        for target in (monthly[month], yearly[year]):
            target["label_dates"] += 1
            target["samples"] += int(date_samples[index])
            target["positives"] += int(date_positive[index])
    rows: list[dict[str, Any]] = []
    for period_type, values in (("monthly", monthly), ("yearly", yearly)):
        for period in sorted(values):
            item = values[period]
            negatives = item["samples"] - item["positives"]
            rows.append(
                {
                    "period_type": period_type,
                    "period": period,
                    "label_dates": item["label_dates"],
                    "samples": item["samples"],
                    "positives": item["positives"],
                    "negatives": negatives,
                    "prevalence": item["positives"] / item["samples"] if item["samples"] else float("nan"),
                }
            )
    monthly_rows = [row for row in rows if row["period_type"] == "monthly"]
    yearly_rows = [row for row in rows if row["period_type"] == "yearly"]
    if sum(int(row["samples"]) for row in monthly_rows) != overall["train_samples"]:
        raise RuntimeError("monthly temporal summary does not match training sample count")
    if sum(int(row["samples"]) for row in yearly_rows) != overall["train_samples"]:
        raise RuntimeError("yearly temporal summary does not match training sample count")
    return monthly_rows, rows


def build_feature_summary(data: dict[str, np.ndarray], cell_table: list[dict[str, Any]], monthly_prevalence: list[dict[str, Any]]) -> tuple[dict[str, Any], np.ndarray]:
    series = data["series"]
    sample_index = data["sample_index"]
    block_rows = sorted(cell_table, key=lambda row: int(row["target_index"]))
    rows = np.array([int(row["storage_row"]) for row in block_rows], dtype=np.int64)
    cols = np.array([int(row["storage_col"]) for row in block_rows], dtype=np.int64)
    precipitation = series["precipitation"]
    precipitation_cells = precipitation[:, rows, cols]
    total_target_days = int(precipitation_cells.size)
    overall_values = precipitation_cells.reshape(-1)
    distribution = {
        "count": int(overall_values.size),
        "minimum": float(np.min(overall_values)),
        "maximum": float(np.max(overall_values)),
        "mean": float(np.mean(overall_values)),
        "std": float(np.std(overall_values, ddof=0)),
        "p50": percentile(overall_values, 50),
        "p90": percentile(overall_values, 90),
        "p95": percentile(overall_values, 95),
        "p99": percentile(overall_values, 99),
        "zero_count": int(np.count_nonzero(overall_values == 0)),
        "zero_fraction": float(np.count_nonzero(overall_values == 0) / overall_values.size),
        "wet_count": int(np.count_nonzero(overall_values > 0)),
        "wet_fraction": float(np.count_nonzero(overall_values > 0) / overall_values.size),
    }
    date_strings = series["dates"].astype(str)
    months = np.array([int(value[5:7]) for value in date_strings], dtype=np.int8)
    climatology: list[dict[str, Any]] = []
    for month in range(1, 13):
        month_values = precipitation_cells[months == month].reshape(-1)
        climatology.append(
            {
                "month": month,
                "days": int(np.count_nonzero(months == month)),
                "count": int(month_values.size),
                "mean": float(np.mean(month_values)),
                "p10": percentile(month_values, 10),
                "p50": percentile(month_values, 50),
                "p90": percentile(month_values, 90),
                "wet_fraction": float(np.count_nonzero(month_values > 0) / month_values.size),
            }
        )
    history = sample_index["history_indices"]
    label_indices = sample_index["label_date_indices"]
    target_rows = sample_index["target_storage_rows"]
    target_cols = sample_index["target_storage_cols"]
    lag_values = precipitation[history, target_rows[:, None], target_cols[:, None]]
    if lag_values.shape != (TRAIN_SAMPLES, HISTORY_STEPS):
        raise RuntimeError("unexpected lag matrix shape")
    if not np.all(np.isfinite(lag_values)) or np.any(lag_values < 0):
        raise RuntimeError("lag matrix contains invalid precipitation")
    lag_summary: list[dict[str, Any]] = []
    for column in range(HISTORY_STEPS):
        values = lag_values[:, column]
        positive = values[values > 0]
        lag_summary.append(
            {
                "column": column + 1,
                "lag_days_before_label": HISTORY_STEPS - column,
                "count": int(values.size),
                "minimum": float(np.min(values)),
                "maximum": float(np.max(values)),
                "mean": float(np.mean(values)),
                "std": float(np.std(values, ddof=0)),
                "p50": percentile(values, 50),
                "p90": percentile(values, 90),
                "p95": percentile(values, 95),
                "p99": percentile(values, 99),
                "zero_count": int(np.count_nonzero(values == 0)),
                "zero_fraction": float(np.count_nonzero(values == 0) / values.size),
                "wet_count": int(positive.size),
                "wet_fraction": float(positive.size / values.size),
                "positive_p05": percentile(positive, 5),
                "positive_p25": percentile(positive, 25),
                "positive_p50": percentile(positive, 50),
                "positive_p75": percentile(positive, 75),
                "positive_p95": percentile(positive, 95),
                "positive_mean": float(np.mean(positive)) if positive.size else float("nan"),
            }
        )
    history_validation = {
        "train_samples": int(TRAIN_SAMPLES),
        "history_steps": int(HISTORY_STEPS),
        "history_shape": list(history.shape),
        "history_minimum": int(np.min(history)),
        "history_maximum": int(np.max(history)),
        "label_index_minimum": int(np.min(label_indices)),
        "label_index_maximum": int(np.max(label_indices)),
        "history_precedes_label": bool(np.all(history < label_indices[:, None])),
        "history_within_training_span": bool(np.all(history >= 0) and np.all(history < TRAIN_HISTORY_DAYS)),
        "history_consecutive": bool(np.all(np.diff(history, axis=1) == 1)),
        "lag_finite_nonnegative": bool(np.all(np.isfinite(lag_values)) and np.all(lag_values >= 0)),
    }
    feature_summary = {
        "raw_precipitation_distribution": distribution,
        "monthly_precipitation_climatology": climatology,
        "raw_seven_day_lag_summary": lag_summary,
        "history_validation": history_validation,
        "target_cell_days": total_target_days,
        "monthly_label_prevalence_rows": len(monthly_prevalence),
    }
    return feature_summary, lag_values


def build_isolation_audit(reader: Task12Reader) -> dict[str, Any]:
    records = sorted(reader.records, key=lambda item: (item["archive"], item["member"]))
    mixed = [record for record in records if record["strict_train_prefix"]]
    train_only_or_static = [record for record in records if not record["strict_train_prefix"]]
    violations = [
        record
        for record in mixed
        if not (
            record["rows_read"] < record["rows_total"]
            and record["decompressed_bytes"] == record["expected_decompressed_bytes"]
            and record["uncompressed_bytes_not_decompressed"] > 0
        )
    ]
    summary = {
        "read_count": len(records),
        "mixed_prefix_read_count": len(mixed),
        "train_only_or_static_read_count": len(train_only_or_static),
        "total_decompressed_bytes": sum(int(record["decompressed_bytes"]) for record in records),
        "total_uncompressed_bytes_not_decompressed": sum(int(record["uncompressed_bytes_not_decompressed"]) for record in records),
        "total_compressed_bytes_read": sum(int(record["compressed_bytes_read"]) for record in records),
        "train_prefix_violations": len(violations),
        "denied_members_opened": 0,
        "validation_payload_bytes_decompressed": 0,
        "test_payload_bytes_decompressed": 0,
        "no_validation_or_test_payload_decompressed": len(violations) == 0,
    }
    return {
        "task": "12",
        "status": "PASS" if not violations else "FAIL",
        "policy": {
            "allowed_mixed_prefixes": {
                "sample_index": TRAIN_SAMPLES,
                "labels": TRAIN_LABEL_DATES,
                "timeseries": TRAIN_HISTORY_DAYS,
            },
            "denied_members": sorted(DENIED_MEMBERS),
            "denied_archives": ["task_10d/mlp/mlp_validation.npz", "task_10d/mlp/mlp_test.npz", "task_10c/mlp_inputs_raw.npz"],
            "notes": "Prefix reads stop before any validation/test payload bytes are decompressed.",
        },
        "summary": summary,
        "records": records,
    }


def build_input_register(data: dict[str, np.ndarray]) -> list[dict[str, Any]]:
    return [
        {
            "path": relative_path(SAMPLE_INDEX_PATH),
            "role": "training sample index, metadata, and labels",
            "bytes": SAMPLE_INDEX_PATH.stat().st_size,
            "sha256": sha256_file(SAMPLE_INDEX_PATH),
            "split_scope": "train prefix only",
            "members_read": "label_date_indices; history_indices; target_cell_ids; target_storage_rows; target_storage_cols; label_date; labels",
            "read_mode": "DEFLATED C-order prefix",
        },
        {
            "path": relative_path(SERIES_PATH),
            "role": "training precipitation and date history",
            "bytes": SERIES_PATH.stat().st_size,
            "sha256": sha256_file(SERIES_PATH),
            "split_scope": "train history prefix only",
            "members_read": "precipitation; precipitation_cnt; dates; lat; lon",
            "read_mode": "DEFLATED C-order prefix/full static",
        },
        {
            "path": relative_path(THRESHOLDS_PATH),
            "role": "static q95 metadata and eligibility",
            "bytes": THRESHOLDS_PATH.stat().st_size,
            "sha256": sha256_file(THRESHOLDS_PATH),
            "split_scope": "static metadata",
            "members_read": "target_cell_id; q95_all; final_eligible",
            "read_mode": "DEFLATED full train-independent metadata",
        },
        {
            "path": relative_path(BLOCK_ASSIGNMENT_PATH),
            "role": "approved target-cell and spatial-block metadata",
            "bytes": BLOCK_ASSIGNMENT_PATH.stat().st_size,
            "sha256": sha256_file(BLOCK_ASSIGNMENT_PATH),
            "split_scope": "static metadata",
            "members_read": "CSV columns",
            "read_mode": "standard CSV",
        },
        {
            "path": relative_path(APPROVED_CONFIG_PATH),
            "role": "approved Task10F configuration reference",
            "bytes": APPROVED_CONFIG_PATH.stat().st_size,
            "sha256": sha256_file(APPROVED_CONFIG_PATH),
            "split_scope": "static metadata",
            "members_read": "JSON",
            "read_mode": "standard JSON",
        },
    ]


def build_report(
    overall: dict[str, float],
    cell_table: list[dict[str, Any]],
    monthly_rows: list[dict[str, Any]],
    yearly_rows: list[dict[str, Any]],
    feature_summary: dict[str, Any],
    isolation_audit: dict[str, Any],
    input_register: list[dict[str, Any]],
) -> str:
    by_prevalence = sorted(cell_table, key=lambda row: float(row["train_prevalence"]), reverse=True)
    top = by_prevalence[0]
    bottom = by_prevalence[-1]
    monthly_by_period = {row["period"]: row for row in monthly_rows}
    monthly_sorted = sorted(monthly_rows, key=lambda row: float(row["prevalence"]))
    lowest_month = monthly_sorted[0]
    highest_month = monthly_sorted[-1]
    yearly_sorted = sorted(yearly_rows, key=lambda row: float(row["prevalence"]))
    distribution = feature_summary["raw_precipitation_distribution"]
    climatology = feature_summary["monthly_precipitation_climatology"]
    lags = feature_summary["raw_seven_day_lag_summary"]
    wet_fractions = [float(row["train_wet_fraction"]) for row in cell_table]
    prevalence_values = [float(row["train_prevalence"]) for row in cell_table]
    lag_zero = [float(row["zero_fraction"]) for row in lags]
    lines = [
        "# Task 12 EDA - Training-Only Data Review",
        "",
        "## Scope",
        "",
        "- Task 12 is a training-only exploratory data analysis for the Manabi flood dataset.",
        "- Validation and test features, labels, precipitation values, and metrics were not inspected.",
        "- The test-set protocol remains sealed; no validation/test payload bytes were decompressed.",
        "- No derived NPZ dataset and no root notebook were created.",
        "",
        "## Training inventory",
        "",
        f"- Training samples: **{int(overall['train_samples']):,}**.",
        f"- Eligible target cells: **{CELL_COUNT}**.",
        f"- Unique training label dates: **{TRAIN_LABEL_DATES:,}**.",
        f"- Training history days: **{TRAIN_HISTORY_DAYS:,}** ({TRAIN_HISTORY_START} to {TRAIN_HISTORY_END}).",
        f"- Training label dates: **{TRAIN_LABEL_START}** to **{TRAIN_LABEL_END}**.",
        f"- Positive training labels: **{int(overall['train_positive']):,}**; negative: **{int(overall['train_negative']):,}**.",
        f"- Overall training prevalence: **{float(overall['train_prevalence']):.6f}**.",
        "",
        "## Label prevalence",
        "",
        f"- Per-cell prevalence ranges from **{float(bottom['train_prevalence']):.6f}** ({bottom['target_cell_id']}) to **{float(top['train_prevalence']):.6f}** ({top['target_cell_id']}).",
        f"- Lowest monthly prevalence: **{float(lowest_month['prevalence']):.6f}** in **{lowest_month['period']}**.",
        f"- Highest monthly prevalence: **{float(highest_month['prevalence']):.6f}** in **{highest_month['period']}**.",
        f"- Lowest yearly prevalence: **{float(yearly_sorted[0]['prevalence']):.6f}** in **{yearly_sorted[0]['period']}**.",
        f"- Highest yearly prevalence: **{float(yearly_sorted[-1]['prevalence']):.6f}** in **{yearly_sorted[-1]['period']}**.",
        "- Full cell-level and temporal results are in `train_cell_summary.csv` and `train_temporal_summary.csv`.",
        "",
        "## Precipitation and wet-day structure",
        "",
        f"- Target-cell training days analyzed: **{int(distribution['count']):,}**.",
        f"- Daily precipitation minimum/maximum: **{float(distribution['minimum']):.3f}** / **{float(distribution['maximum']):.3f}** mm/day.",
        f"- Mean daily precipitation: **{float(distribution['mean']):.3f}** mm/day; p95: **{float(distribution['p95']):.3f}**; p99: **{float(distribution['p99']):.3f}**.",
        f"- Zero-precipitation share: **{float(distribution['zero_fraction']):.6f}**; wet-day share: **{float(distribution['wet_fraction']):.6f}**.",
        f"- Per-cell wet-day fraction ranges from **{min(wet_fractions):.6f}** to **{max(wet_fractions):.6f}**.",
        f"- Monthly mean climatology ranges from **{min(float(row['mean']) for row in climatology):.3f}** to **{max(float(row['mean']) for row in climatology):.3f}** mm/day.",
        "",
        "## Raw seven-day MLP lag structure",
        "",
        f"- Lag rows: **{int(lags[0]['count']):,}** training samples per lag; seven daily lags per sample.",
        f"- Zero-value fraction by lag ranges from **{min(lag_zero):.6f}** to **{max(lag_zero):.6f}**.",
        f"- Most recent lag (1 day before label) mean: **{float(lags[-1]['mean']):.3f}** mm/day.",
        f"- Oldest lag (7 days before label) mean: **{float(lags[0]['mean']):.3f}** mm/day.",
        "- All historical indices precede their label date, are consecutive, and lie inside the approved training history span.",
        "- Raw values were derived from the training precipitation prefix and `history_indices`; scaled `mlp_train.npz` features were not used.",
        "",
        "## Physical read isolation",
        "",
        f"- Analytical isolation: **PASS**; only train records were summarized.",
        f"- Physical read isolation: **{'PASS' if isolation_audit['status'] == 'PASS' else 'FAIL'}**.",
        f"- NPZ member reads recorded: **{int(isolation_audit['summary']['read_count'])}**.",
        f"- Strict mixed-split prefix reads: **{int(isolation_audit['summary']['mixed_prefix_read_count'])}**.",
        f"- Decompressed bytes: **{int(isolation_audit['summary']['total_decompressed_bytes']):,}**.",
        f"- Member bytes left undecompressed: **{int(isolation_audit['summary']['total_uncompressed_bytes_not_decompressed']):,}**.",
        f"- Test payload bytes decompressed: **{int(isolation_audit['summary']['test_payload_bytes_decompressed'])}**.",
        f"- Validation payload bytes decompressed: **{int(isolation_audit['summary']['validation_payload_bytes_decompressed'])}**.",
        "- `label_observation_valid`, `split`, validation/test fold members, and validation/test NPZ archives were not opened.",
        "- The test-set protocol was not used for chart scales, bins, normalization, or any EDA decision.",
        "",
        "## Inputs and byte ranges",
        "",
        "| Input | SHA-256 | Scope | Read mode |",
        "|---|---|---|---|",
    ]
    for row in input_register:
        lines.append(f"| `{row['path']}` | `{row['sha256']}` | {row['split_scope']} | {row['read_mode']} |")
    lines.extend(
        [
            "",
            "Exact member-level header and payload ranges are recorded in `train_read_isolation_audit.json`.",
            "",
            "## Figures",
            "",
            "- `figures/01_train_label_prevalence_by_cell.svg`",
            "- `figures/02_train_label_monthly_prevalence.svg`",
            "- `figures/03_train_daily_precipitation_distribution.svg`",
            "- `figures/04_train_precipitation_monthly_climatology.svg`",
            "- `figures/05_train_wet_day_fraction_by_cell.svg`",
            "- `figures/06_train_mlp_lag_distribution.svg`",
            "",
            "## Reproduction",
            "",
            "```powershell",
            ".\\.venv\\Scripts\\python.exe reports\\task_12_eda\\scripts\\build_task_12_eda.py",
            ".\\.venv\\Scripts\\python.exe reports\\task_12_eda\\scripts\\validate_task_12_eda.py",
            ".\\.venv\\Scripts\\python.exe -m unittest discover -s reports\\task_12_eda\\tests -v",
            ".\\.venv\\Scripts\\python.exe reports\\task_12_eda\\scripts\\finalize_task_12_eda.py",
            ".\\.venv\\Scripts\\python.exe reports\\task_12_eda\\scripts\\validate_task_12_eda.py",
            "```",
            "",
            "Output checksums are stored in `checksums.sha256`. Input hashes and scopes are stored in `input_register.csv`.",
            "",
            "## Limitations and warnings",
            "",
            "- This EDA is descriptive; it does not train, benchmark, or select a model.",
            "- The spatial grid is the IMERG 29 x 21 storage grid; non-target cells are not summarized.",
            "- q95 thresholds are reused as static metadata and were not recalculated.",
            "- Validation and test data remain unavailable to later reporting until a separately approved phase.",
            "",
        ]
    )
    return "\n".join(lines)


def run() -> dict[str, Any]:
    for directory in (OUTPUT_DIR, FIGURE_DIR, SCRIPTS_DIR, TESTS_DIR):
        directory.mkdir(parents=True, exist_ok=True)
    reader = Task12Reader()
    data = build_input_records(reader)
    prefix_validation = validate_prefixes(data)
    block_rows = read_csv_rows(BLOCK_ASSIGNMENT_PATH)
    approved_config = json.loads(APPROVED_CONFIG_PATH.read_text(encoding="utf-8"))
    cell_table, overall, _ = build_cell_table(block_rows, data["sample_index"], data["series"], data["thresholds"])
    monthly_rows, temporal_rows = build_temporal_table(data["sample_index"], overall)
    yearly_rows = [row for row in temporal_rows if row["period_type"] == "yearly"]
    feature_summary, lag_values = build_feature_summary(data, cell_table, monthly_rows)
    isolation_audit = build_isolation_audit(reader)
    if isolation_audit["status"] != "PASS":
        raise RuntimeError("physical read isolation audit failed")
    input_register = build_input_register(data)

    cell_fields = [
        "target_cell_id",
        "cell_id",
        "target_index",
        "storage_row",
        "storage_col",
        "latitude",
        "longitude",
        "block_id_4",
        "block_id_5",
        "train_samples",
        "train_positive",
        "train_negative",
        "train_prevalence",
        "train_history_days",
        "train_wet_days",
        "train_wet_fraction",
        "train_mean_precipitation",
        "q95_all",
        "final_eligible",
    ]
    write_csv(OUTPUT_DIR / "train_cell_summary.csv", cell_fields, cell_table)
    temporal_fields = ["period_type", "period", "label_dates", "samples", "positives", "negatives", "prevalence"]
    write_csv(OUTPUT_DIR / "train_temporal_summary.csv", temporal_fields, temporal_rows)
    write_json(OUTPUT_DIR / "train_feature_summary.json", feature_summary)
    write_json(OUTPUT_DIR / "train_read_isolation_audit.json", isolation_audit)
    write_csv(
        OUTPUT_DIR / "input_register.csv",
        ["path", "role", "bytes", "sha256", "split_scope", "members_read", "read_mode"],
        input_register,
    )

    distribution = feature_summary["raw_precipitation_distribution"]
    values = data["series"]["precipitation"][
        :,
        np.array([int(row["storage_row"]) for row in sorted(cell_table, key=lambda item: int(item["target_index"]))], dtype=np.int64),
        np.array([int(row["storage_col"]) for row in sorted(cell_table, key=lambda item: int(item["target_index"]))], dtype=np.int64),
    ].reshape(-1)
    bin_edges = np.array([0.0, 0.1, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 50.0, 100.0, float(distribution["maximum"]) + 1.0])
    counts, _ = np.histogram(values, bins=bin_edges)
    bin_labels = ["0", "0.1", "0.5", "1", "2", "5", "10", "20", "50", "100+"]
    render_cell_map(
        FIGURE_DIR / "01_train_label_prevalence_by_cell.svg",
        "Training label prevalence by target cell",
        "Positive-label share, 1998-01-08 to 2017-12-31",
        {(int(row["storage_row"]), int(row["storage_col"])): float(row["train_prevalence"]) for row in cell_table},
        0.0,
        max(float(row["train_prevalence"]) for row in cell_table),
        "Prevalence",
        [(247, 251, 255), (198, 219, 239), (107, 174, 214), (33, 113, 181), (8, 48, 107)],
    )
    render_monthly_prevalence(FIGURE_DIR / "02_train_label_monthly_prevalence.svg", monthly_rows, float(overall["train_prevalence"]))
    render_precipitation_histogram(
        FIGURE_DIR / "03_train_daily_precipitation_distribution.svg",
        [int(value) for value in counts],
        bin_labels,
        int(distribution["count"]),
    )
    render_monthly_climatology(FIGURE_DIR / "04_train_precipitation_monthly_climatology.svg", feature_summary["monthly_precipitation_climatology"])
    render_cell_map(
        FIGURE_DIR / "05_train_wet_day_fraction_by_cell.svg",
        "Training wet-day fraction by target cell",
        "Share of training history days with precipitation > 0",
        {(int(row["storage_row"]), int(row["storage_col"])): float(row["train_wet_fraction"]) for row in cell_table},
        0.0,
        max(float(row["train_wet_fraction"]) for row in cell_table),
        "Wet-day fraction",
        [(247, 252, 245), (199, 233, 192), (116, 196, 118), (35, 139, 69), (0, 68, 27)],
    )
    render_lag_boxplots(FIGURE_DIR / "06_train_mlp_lag_distribution.svg", feature_summary["raw_seven_day_lag_summary"])

    inventory = {
        "task": "12",
        "status": "PASS",
        "scope": "training-only EDA",
        "prefix_validation": prefix_validation,
        "approved_task10f_configuration": approved_config,
        "train_inventory": {
            "train_samples": int(overall["train_samples"]),
            "target_cells": int(CELL_COUNT),
            "unique_label_dates": int(TRAIN_LABEL_DATES),
            "history_days": int(TRAIN_HISTORY_DAYS),
            "train_positive": int(overall["train_positive"]),
            "train_negative": int(overall["train_negative"]),
            "train_prevalence": float(overall["train_prevalence"]),
        },
        "feature_summary": {
            "raw_precipitation_distribution": feature_summary["raw_precipitation_distribution"],
            "history_validation": feature_summary["history_validation"],
            "target_cell_days": int(feature_summary["target_cell_days"]),
            "lag_rows": len(feature_summary["raw_seven_day_lag_summary"]),
        },
        "physical_isolation": isolation_audit["summary"],
        "input_artifacts": input_register,
        "not_accessed": [
            "validation/test labels",
            "validation/test precipitation values",
            "validation/test feature values",
            "validation/test metrics",
            "label_observation_valid",
            "split metadata",
            "Task10F validation/test fold members",
            "Task10D mlp_validation.npz",
            "Task10D mlp_test.npz",
            "Task10C mlp_inputs_raw.npz",
            "scaled mlp_train.npz features for raw lag statistics",
        ],
    }
    write_json(OUTPUT_DIR / "train_data_inventory.json", inventory)
    report = build_report(overall, cell_table, monthly_rows, yearly_rows, feature_summary, isolation_audit, input_register)
    (OUTPUT_DIR / "TASK_12_EDA_REPORT.md").write_text(report, encoding="utf-8", newline="\n")

    summary = {
        "status": "PASS",
        "train_samples": int(overall["train_samples"]),
        "target_cells": int(CELL_COUNT),
        "train_positive": int(overall["train_positive"]),
        "train_prevalence": float(overall["train_prevalence"]),
        "isolation_status": isolation_audit["status"],
        "read_count": int(isolation_audit["summary"]["read_count"]),
        "decompressed_bytes": int(isolation_audit["summary"]["total_decompressed_bytes"]),
        "test_payload_bytes_decompressed": int(isolation_audit["summary"]["test_payload_bytes_decompressed"]),
        "validation_payload_bytes_decompressed": int(isolation_audit["summary"]["validation_payload_bytes_decompressed"]),
        "outputs": [
            "TASK_12_EDA_REPORT.md",
            "train_data_inventory.json",
            "train_feature_summary.json",
            "train_cell_summary.csv",
            "train_temporal_summary.csv",
            "train_read_isolation_audit.json",
            "figures/01_train_label_prevalence_by_cell.svg",
            "figures/02_train_label_monthly_prevalence.svg",
            "figures/03_train_daily_precipitation_distribution.svg",
            "figures/04_train_precipitation_monthly_climatology.svg",
            "figures/05_train_wet_day_fraction_by_cell.svg",
            "figures/06_train_mlp_lag_distribution.svg",
            "input_register.csv",
        ],
    }
    print(json.dumps(summary, indent=2, sort_keys=True))
    return summary


if __name__ == "__main__":
    run()
