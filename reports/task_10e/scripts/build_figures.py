from __future__ import annotations

import csv
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]
REPORT_DIR = PROJECT_ROOT / "reports" / "task_10e"
COLORS = {
    "B1": "#1f77b4",
    "B2": "#ff7f0e",
    "B3": "#2ca02c",
    "B4": "#d62728",
    "B5": "#9467bd",
}
CELL = 26
MARGIN_LEFT = 145
MARGIN_TOP = 78


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def block_svg(scheme: int) -> str:
    rows = read_csv(REPORT_DIR / f"spatial_blocks_{scheme}.csv")
    grid_rows = range(min(int(row["storage_row"]) for row in rows) - 1, max(int(row["storage_row"]) for row in rows) + 2)
    grid_cols = range(min(int(row["storage_col"]) for row in rows) - 1, max(int(row["storage_col"]) for row in rows) + 2)
    width = MARGIN_LEFT + len(list(grid_cols)) * CELL + 30
    height = MARGIN_TOP + len(list(grid_rows)) * CELL + 90
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        f'<text x="20" y="30" font-family="Arial, sans-serif" font-size="18" font-weight="bold">Task 10E - {scheme} bloques latitudinales candidatos</text>',
        f'<text x="20" y="52" font-family="Arial, sans-serif" font-size="12" fill="#444">Norte arriba; cada celda elegible se colorea por bloque. Fronteras pendientes de aprobacion.</text>',
    ]
    for row_index, storage_row in enumerate(grid_rows):
        y = MARGIN_TOP + row_index * CELL
        parts.append(
            f'<text x="20" y="{y + 17}" font-family="Arial, sans-serif" font-size="11" fill="#333">row {storage_row}</text>'
        )
    for col_index, storage_col in enumerate(grid_cols):
        x = MARGIN_LEFT + col_index * CELL
        parts.append(
            f'<text x="{x + 7}" y="{MARGIN_TOP - 8}" font-family="Arial, sans-serif" font-size="10" fill="#333">{storage_col}</text>'
        )
    for row_index, storage_row in enumerate(grid_rows):
        for col_index, storage_col in enumerate(grid_cols):
            x = MARGIN_LEFT + col_index * CELL
            y = MARGIN_TOP + row_index * CELL
            parts.append(
                f'<rect x="{x}" y="{y}" width="{CELL}" height="{CELL}" fill="#f7f7f7" stroke="#dddddd" stroke-width="0.7"/>'
            )
    for row in rows:
        row_index = int(row["storage_row"]) - min(grid_rows)
        col_index = int(row["storage_col"]) - min(grid_cols)
        x = MARGIN_LEFT + col_index * CELL
        y = MARGIN_TOP + row_index * CELL
        color = COLORS[row["block_id"]]
        parts.append(
            f'<rect x="{x + 2}" y="{y + 2}" width="{CELL - 4}" height="{CELL - 4}" rx="3" fill="{color}" fill-opacity="0.88" stroke="#222" stroke-width="0.5"/>'
        )
    legend_y = height - 52
    for index, block_id in enumerate(sorted({row["block_id"] for row in rows})):
        x = 20 + index * 112
        parts.append(f'<rect x="{x}" y="{legend_y}" width="16" height="16" fill="{COLORS[block_id]}"/>')
        parts.append(
            f'<text x="{x + 24}" y="{legend_y + 13}" font-family="Arial, sans-serif" font-size="12">{block_id}</text>'
        )
    parts.append("</svg>")
    return "\n".join(parts)


def protocol_svg() -> str:
    width = 980
    height = 430
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        '<text x="20" y="32" font-family="Arial, sans-serif" font-size="18" font-weight="bold">Task 10E - Protocolos candidatos de evaluacion espacial</text>',
        '<text x="20" y="54" font-family="Arial, sans-serif" font-size="12" fill="#444">Particiones temporales aprobadas: train 1998-01-08..2017-12-31; validation 2018-01-08..2021-12-31; test 2022-01-08..2025-09-30.</text>',
    ]
    rows = [
        (
            "A",
            "Diagnostico espacial puro",
            [(70, 300, "#1f77b4", "train: otros bloques"), (270, 300, "#d62728", "test: bloque retenido"), (570, 320, "#ffffff", "sin validation temporal")],
            "Solo dentro de anos de entrenamiento. Requiere split temporal interno no autorizado.",
        ),
        (
            "B",
            "No recomendado",
            [(70, 820, "#1f77b4", "train: otros bloques, todos los anos"), (890, 60, "#d62728", "test: bloque retenido")],
            "Sin aislamiento temporal: train contiene anos de validation/test de otros bloques.",
        ),
        (
            "C",
            "Recomendado para evaluacion combinada espacio-tiempo",
            [(70, 300, "#1f77b4", "train: otros bloques"), (370, 200, "#2ca02c", "validation: otros bloques"), (570, 320, "#d62728", "test: bloque retenido")],
            "Train/validation/test usan sus propios anos; mide generalizacion espacio-temporal combinada.",
        ),
    ]
    for index, (key, title, segments, note) in enumerate(rows):
        y = 96 + index * 105
        parts.append(f'<text x="20" y="{y + 22}" font-family="Arial, sans-serif" font-size="17" font-weight="bold">{key}</text>')
        parts.append(f'<text x="52" y="{y + 22}" font-family="Arial, sans-serif" font-size="14">{title}</text>')
        for x, segment_width, color, label in segments:
            if color == "#ffffff":
                continue
            parts.append(
                f'<rect x="{x}" y="{y + 34}" width="{segment_width}" height="28" rx="4" fill="{color}" fill-opacity="0.82"/>'
            )
            parts.append(
                f'<text x="{x + 8}" y="{y + 53}" font-family="Arial, sans-serif" font-size="11" fill="#ffffff">{label}</text>'
            )
        parts.append(
            f'<text x="70" y="{y + 80}" font-family="Arial, sans-serif" font-size="11" fill="#333">{note}</text>'
        )
    parts.append("</svg>")
    return "\n".join(parts)


def main() -> None:
    (REPORT_DIR / "spatial_blocks_4.svg").write_text(block_svg(4), encoding="utf-8")
    (REPORT_DIR / "spatial_blocks_5.svg").write_text(block_svg(5), encoding="utf-8")
    (REPORT_DIR / "protocol_comparison.svg").write_text(protocol_svg(), encoding="utf-8")
    print("wrote 3 SVG figures")


if __name__ == "__main__":
    main()
