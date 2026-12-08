from __future__ import annotations

import csv
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]
REPORT_DIR = PROJECT_ROOT / "reports" / "task_10e"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def relative_path(path: Path) -> str:
    return str(path.resolve().relative_to(PROJECT_ROOT.resolve())).replace("\\", "/")


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> None:
    audit = load_json(REPORT_DIR / "audit_summary.json")
    decision = load_json(REPORT_DIR / "design_decision_required.json")
    docs = load_json(REPORT_DIR / "documentation_consistency.json")
    buffer_geometry = load_json(REPORT_DIR / "buffer_geometry_audit.json")
    protocol = load_json(REPORT_DIR / "protocol_comparison.json")
    architecture = load_json(REPORT_DIR / "architecture_compatibility.json")
    distribution = load_json(REPORT_DIR / "distribution_audit.json")
    tests = load_json(REPORT_DIR / "test_results.json")
    inputs = read_csv(REPORT_DIR / "input_register.csv")
    outputs = read_csv(REPORT_DIR / "output_register.csv")
    geometry = read_csv(REPORT_DIR / "block_geometry_summary.csv")
    fold_buffer = read_csv(REPORT_DIR / "fold_buffer_summary.csv")
    overlap_zone = read_csv(REPORT_DIR / "buffer_overlap_zone.csv")
    protocol_rows = read_csv(REPORT_DIR / "protocol_comparison.csv")
    excluded = read_csv(REPORT_DIR / "excluded_target_cells.csv")

    if audit["design_audit_status"] != "PASS":
        raise RuntimeError("design audit is not PASS")
    if tests["status"] != "PASS":
        raise RuntimeError("automated tests are not PASS")
    for row in outputs:
        path = PROJECT_ROOT / row["path"]
        if sha256_file(path) != row["sha256"]:
            raise RuntimeError(f"stale output register entry: {row['path']}")
    for row in inputs:
        if sha256_file(PROJECT_ROOT / row["path"]) != row["sha256"]:
            raise RuntimeError(f"stale input register entry: {row['path']}")

    lines: list[str] = []
    lines.append("# Task 10E - Diseno y auditoria de evaluacion espacial")
    lines.append("")
    lines.append(f"- Proyecto: `{PROJECT_ROOT}`")
    lines.append(f"- Fecha UTC de finalizacion: `{datetime.now(timezone.utc).isoformat()}`")
    lines.append("- Alcance: bloques latitudinales, buffer, leakage, protocolos, compatibilidad de arquitecturas, pruebas y evidencia.")
    lines.append("- Sin entrenamiento, sin descargas, sin creacion de datasets, sin cambios de particiones/etiquetas/umbrales y sin modificar artefactos previos.")
    lines.append(f"- Veredicto de ejecucion: **{audit['status']}**")
    lines.append(f"- Auditoria de diseno: **{audit['design_audit_status']}**")
    lines.append("")
    lines.append("## Resumen ejecutivo")
    lines.append("")
    lines.append("- El universo nominal tiene 158 celdas; 157 son elegibles y `T13C08` queda excluida con `labels_all=-1` (`not_in_geographic_target_mask`).")
    lines.append("- No existe un artefacto previo con la asignacion espacial aprobada. Se genero un candidato determinista de bandas latitudinales contiguas minimax, pero no se guardo como dataset ni se uso para entrenamiento.")
    lines.append("- El esquema candidato de 4 bloques produce 44/38/39/36 celdas elegibles; el de 5 bloques, 34/30/27/30/36.")
    lines.append("- La tabla documental de 39-40 celdas por bloque (4 bloques) y 31-32 (5 bloques) no se reproduce con las 157 celdas elegibles actuales.")
    lines.append("- El buffer aprobado de 3 celdas no elimina el solapamiento directo de parches 7x7. Se necesita un buffer de 6 celdas para separacion Chebyshev >=7.")
    lines.append("- Se recomienda protocolo C (combinado espacio-tiempo) como primario, protocolo A solo como diagnostico espacial secundario tras autorizar un split temporal interno, y protocolo B no recomendado.")
    lines.append("- Los escaladores globales de Task 10D incluyen todos los bloques; cualquier evaluacion espacial estricta requiere reajuste por fold. No se reajusto nada en Task 10E.")
    lines.append("- No se entreno ni se creo ningun dataset. El estado queda bloqueado hasta aprobar D1-D4.")
    lines.append("")
    lines.append("## Entradas verificadas")
    lines.append("")
    lines.append("| Rol | Ruta | SHA-256 | Bytes | Verificado |")
    lines.append("|---|---|---|---:|---|")
    for row in inputs:
        lines.append(
            f"| {row['role']} | `{row['path']}` | `{row['sha256']}` | {int(row['bytes'])} | {row['verified']} |"
        )
    lines.append("")
    lines.append("- Se verificaron los manifiestos `reports/task_10b/checksums.sha256`, `reports/task_10c/checksums.sha256` y `reports/task_10d/checksums.sha256` antes y despues de la auditoria.")
    lines.append("- Los hashes de entrada y los artefactos previos no cambiaron.")
    lines.append("")
    lines.append("## Universo objetivo y exclusion")
    lines.append("")
    lines.append(f"- Celdas objetivo nominales: {audit['eligible_cells'] + len(excluded)}.")
    lines.append(f"- Celdas elegibles: {audit['eligible_cells']}.")
    lines.append(f"- Celda excluida: `{excluded[0]['target_cell_id']}` / `{excluded[0]['cell_id']}` (fila {excluded[0]['storage_row']}, columna {excluded[0]['storage_col']}).")
    lines.append(f"- Razon: `{excluded[0]['exclusion_reason']}`; `labels_all={excluded[0]['labels_all']}`.")
    lines.append("- La celda excluida no se trato como negativa ni se incluyo en ningun bloque.")
    lines.append("")
    lines.append("## Bloques candidatos")
    lines.append("")
    lines.append("| Esquema | Bloque | Filas | Latitud max | Latitud min | Celdas elegibles | Celdas nominales |")
    lines.append("|---|---|---|---:|---:|---:|---:|")
    for row in geometry:
        lines.append(
            f"| {row['scheme']} | {row['block_id']} | {row['row_min']}-{row['row_max']} | {row['lat_max']} | {row['lat_min']} | {row['eligible_cells']} | {row['nominal_target_cells']} |"
        )
    lines.append("")
    lines.append("![Bloques 4](spatial_blocks_4.svg)")
    lines.append("")
    lines.append("![Bloques 5](spatial_blocks_5.svg)")
    lines.append("")
    lines.append("La asignacion es un candidato de trabajo, no un artefacto aprobado. No se creo `imerg_v07_manabi_spatial_blocks.npz` ni ningun dataset derivado.")
    lines.append("")
    lines.append("## Inconsistencia documental")
    lines.append("")
    lines.append("| Esquema | Holdout documentado | Holdout candidato | Entrenamiento documentado tras buffer 3 | Entrenamiento candidato tras buffer 3 |")
    lines.append("|---|---:|---:|---:|---:|")
    for key in ("4_blocks", "5_blocks"):
        item = docs["schemes"][key]
        lines.append(
            f"| {key} | {item['documented_holdout_cells_range'][0]}-{item['documented_holdout_cells_range'][1]} | "
            f"{'/'.join(str(value) for value in item['actual_candidate_cell_counts'])} | "
            f"{item['documented_training_cells_after_3_buffer_range'][0]}-{item['documented_training_cells_after_3_buffer_range'][1]} | "
            f"{'/'.join(str(value) for value in item['actual_candidate_training_cells_after_3_buffer'])} |"
        )
    lines.append("")
    lines.append("- El desacuerdo no se resolvio cambiando la documentacion ni recalculando etiquetas/umbrales.")
    lines.append("- La documentacion fue escrita antes de la elegibilidad final; las tablas son geometria-only. Aun con 158 celdas nominales no se reproducen los rangos documentados de holdout.")
    lines.append("")
    lines.append("## Geometria de buffer y leakage")
    lines.append("")
    lines.append(f"- Parche: {buffer_geometry['patch_size_cells']}x{buffer_geometry['patch_size_cells']} (radio {buffer_geometry['patch_radius_cells']}).")
    lines.append(f"- Solapamiento directo: `{buffer_geometry['direct_overlap_condition']}`; separacion minima sin solapamiento: {buffer_geometry['minimum_center_separation_for_no_direct_overlap_cells']} celdas.")
    lines.append(f"- Buffer aprobado: {buffer_geometry['approved_buffer_width_cells']} celdas; suficiente para evitar solapamiento directo: `{buffer_geometry['approved_buffer_sufficient_for_no_direct_overlap']}`.")
    lines.append(f"- Buffer estricto recomendado: {buffer_geometry['strict_no_direct_overlap_buffer_width_cells']} celdas.")
    lines.append("- La autocorrelacion espacial y la dependencia meteorologica no se eliminan con ningun buffer geometrico; las metricas deben reportarse por bloque.")
    lines.append("")
    lines.append("### Zona de solapamiento con buffer de 3 celdas (4 bloques)")
    lines.append("")
    lines.append("| Fold | Celdas en zona 4-6 | Muestras train | Positivos train | Negativos train |")
    lines.append("|---|---:|---:|---:|---:|")
    for row in overlap_zone:
        if row["scheme"] != "4_blocks":
            continue
        lines.append(
            f"| {row['fold_block']} | {row['overlap_zone_cells']} | {row['overlap_zone_samples_train']} | {row['overlap_zone_positive_train']} | {row['overlap_zone_negative_train']} |"
        )
    lines.append("")
    lines.append("### Estadisticas de fold con buffer (4 bloques)")
    lines.append("")
    lines.append("| Buffer | Fold | Holdout celdas | Buffer celdas | Train celdas | Train muestras | Train positivos | Distancia minima | Solapamiento directo | Pares |")
    lines.append("|---:|---|---:|---:|---:|---:|---:|---:|---|---:|")
    for row in fold_buffer:
        if row["scheme"] != "4_blocks":
            continue
        lines.append(
            f"| {row['buffer_width_cells']} | {row['fold_block']} | {row['holdout_cells']} | {row['buffer_cells']} | {row['train_cells']} | {row['train_samples']} | {row['train_positive']} | {row['min_training_chebyshev_distance']} | {row['direct_overlap_possible']} | {row['overlap_pair_count']} |"
        )
    lines.append("")
    lines.append("### Esquema de 5 bloques")
    lines.append("")
    lines.append("| Buffer | Fold | Train celdas | Train muestras | Train positivos | Distancia minima | Solapamiento directo | Pares |")
    lines.append("|---:|---|---:|---:|---:|---:|---|---:|")
    for row in fold_buffer:
        if row["scheme"] != "5_blocks":
            continue
        lines.append(
            f"| {row['buffer_width_cells']} | {row['fold_block']} | {row['train_cells']} | {row['train_samples']} | {row['train_positive']} | {row['min_training_chebyshev_distance']} | {row['direct_overlap_possible']} | {row['overlap_pair_count']} |"
        )
    lines.append("")
    lines.append(f"- Regla de merge (<20 positivos train): violaciones = {buffer_geometry['merge_audit']['violations_count']}; no se requiere merge con el candidato.")
    lines.append("- Con buffer de 6 celdas, los folds interiores de 4 bloques quedan con 26 celdas de entrenamiento, pero mantienen >=9,489 positivos.")
    lines.append("")
    lines.append("## Comparacion de protocolos")
    lines.append("")
    lines.append("| Protocolo | Train | Validation | Test | Aislamiento temporal | Estado |")
    lines.append("|---|---|---|---|---|---|")
    lines.append("| A | Otros bloques, anos train | No autorizado | Bloque retenido, anos train | Parcial | Secundario condicionado |")
    lines.append("| B | Otros bloques, todos los anos | Ninguno | Bloque retenido, todos los anos | No | No recomendado |")
    lines.append("| C | Otros bloques, anos train | Otros bloques, anos validation | Bloque retenido, anos test | Si | Primario recomendado |")
    lines.append("")
    lines.append("![Protocolos](protocol_comparison.svg)")
    lines.append("")
    lines.append("### Conteos del protocolo C (4 bloques)")
    lines.append("")
    lines.append("| Buffer | Fold | Train muestras | Train pos | Validation muestras | Validation pos | Test muestras | Test pos |")
    lines.append("|---:|---|---:|---:|---:|---:|---:|---:|")
    for row in protocol_rows:
        if row["protocol"] != "C":
            continue
        lines.append(
            f"| {row['buffer_width_cells']} | {row['fold_block']} | {row['train_samples']} | {row['train_positive']} | {row['validation_samples']} | {row['validation_positive']} | {row['test_samples']} | {row['test_positive']} |"
        )
    lines.append("")
    lines.append(f"- Protocolo recomendado: **{protocol['recommended_protocol']}**; buffer recomendado: **{protocol['recommended_buffer_width_cells']}** celdas; bloques recomendados: **{protocol['recommended_blocks']}**.")
    lines.append(f"- Advertencia: {protocol['warning']}")
    lines.append("- Protocolo A requiere un split temporal interno dentro de los anos de entrenamiento; no existe en las particiones aprobadas y no se creo.")
    lines.append("- Etiquetas de test nunca se usaron para umbrales, escaladores o seleccion de bloques.")
    lines.append("")
    lines.append("## Compatibilidad de arquitecturas")
    lines.append("")
    lines.append("| Elemento | Resultado |")
    lines.append("|---|---|")
    lines.append(f"| Estado | {architecture['status']} |")
    lines.append(f"| Mismas celdas/etiquetas | {architecture['same_target_cells_and_labels_for_all_architectures']} |")
    lines.append(f"| Acceso lazy preservado | {architecture['lazy_patch_access_preserved']} |")
    lines.append(f"| Parches materializados | {architecture['patches_materialized_for_all_samples']} |")
    lines.append(f"| MLP | X={tuple(architecture['mlp']['shape'])}, y={tuple(architecture['mlp']['labels'])} |")
    lines.append(f"| CNN | patch={tuple(architecture['cnn']['input_patch_shape'])}, reshaped={tuple(architecture['cnn']['reshaped_shape'])} |")
    lines.append(f"| CNN-LSTM | {tuple(architecture['cnn_lstm']['shape'])} |")
    lines.append(f"| ConvLSTM | {tuple(architecture['convlstm']['shape'])} |")
    lines.append("")
    lines.append("- La auditoria solo verifico formas y acceso lazy con una muestra de test por bloque; no entreno ni creo un dataset de parches.")
    lines.append("")
    lines.append("## Integridad temporal")
    lines.append("")
    temporal = distribution["temporal"]
    lines.append("| Split | Muestras | Fecha minima | Fecha maxima | Fechas unicas |")
    lines.append("|---|---:|---|---|---:|")
    for name in ("train", "validation", "test"):
        item = temporal[name]
        lines.append(
            f"| {name} | {item['samples']} | {item['label_date_min']} | {item['label_date_max']} | {item['unique_label_dates']} |"
        )
    lines.append("")
    lines.append(f"- Purga 2018 presente en particiones: `{temporal['purge_2018']['present_in_partitions']}`.")
    lines.append(f"- Purga 2022 presente en particiones: `{temporal['purge_2022']['present_in_partitions']}`.")
    lines.append(f"- `train < validation < test`: `{temporal['train_before_validation']}` / `{temporal['validation_before_test']}`.")
    lines.append(f"- Conteos de split sin cambios: `{temporal['counts_match']}`.")
    lines.append("")
    lines.append("## Decisiones requeridas")
    lines.append("")
    for blocker in decision["blockers"]:
        lines.append(f"- **{blocker['id']}** ({blocker['status']}): {blocker['issue']}")
        lines.append(f"  Recomendacion: {blocker['recommendation']}")
    lines.append("")
    lines.append("Configuracion recomendada si se aprueba:")
    lines.append("")
    for key, value in decision["recommended_configuration"].items():
        lines.append(f"- `{key}`: `{value}`")
    lines.append("")
    lines.append("## Validacion y evidencia")
    lines.append("")
    lines.append(f"- Tests automatizados: **{tests['tests_run']}/{tests['tests_run']} PASS** (failures={tests['failures']}, errors={tests['errors']}, skipped={tests['skipped']}).")
    lines.append(f"- Auditoria de diseno: **{audit['design_audit_status']}**; estado de Task 10E: **{audit['status']}**.")
    lines.append("- No se entreno ningun modelo, no se descargo nada, no se creo dataset Task 10E y no se modifico ningun artefacto previo.")
    lines.append("- Se verificaron hashes de entradas y manifiestos Task 10B/10C/10D antes y despues.")
    lines.append("")
    lines.append("Tests:")
    lines.append("")
    for name, status in tests["records"].items():
        lines.append(f"- `{name}`: {status}")
    lines.append("")
    lines.append("## Limites y advertencias")
    lines.append("")
    lines.append("- El candidato de bloques no esta aprobado y no debe usarse para generar folds de entrenamiento hasta resolver D1.")
    lines.append("- El buffer de 3 celdas es insuficiente para separacion directa de parches; usar 6 celdas si se requiere evitar solapamiento de pixeles, aceptando la perdida de celdas de entrenamiento.")
    lines.append("- Un buffer geometrico no elimina autocorrelacion espacial ni dependencia meteorologica; no se deben reportar muestras como independientes.")
    lines.append("- El protocolo C mide generalizacion espacio-temporal combinada, no generalizacion puramente espacial.")
    lines.append("- No se creo el split temporal interno que requiere el protocolo A.")
    lines.append("- Los escaladores globales de Task 10D no son fold-specific; se requiere reajuste futuro por fold.")
    lines.append("")
    lines.append("## Salidas")
    lines.append("")
    lines.append("| Ruta | Bytes | SHA-256 |")
    lines.append("|---|---:|---|")
    for row in outputs:
        lines.append(f"| `{row['path']}` | {int(row['bytes'])} | `{row['sha256']}` |")
    lines.append("")
    lines.append("- `reports/task_10e/output_register.csv` no incluye reporte, tests, checksums ni manifiesto de evidencia por diseno.")
    lines.append("- Reporte: `reports/task_10e/TASK_10E_REPORT.md`.")
    lines.append("- Checksums: `reports/task_10e/checksums.sha256`.")
    lines.append("- ZIP de evidencia: `reports/task_10e_spatial_design_evidence.zip` (se crea y verifica despues del reporte).")
    lines.append("")
    lines.append("## Veredicto")
    lines.append("")
    lines.append("**BLOCKED_PENDING_APPROVAL** - La auditoria de diseno paso y no se entreno ni creo ningun dataset, pero la ejecucion de folds espaciales queda bloqueada hasta aprobar: limites/artefacto de bloques, politica de buffer, autorizacion del protocolo A o uso de C, y reajuste de escaladores por fold.")
    lines.append("")

    report_path = REPORT_DIR / "TASK_10E_REPORT.md"
    report_path.write_text("\n".join(lines), encoding="utf-8")

    checksum_paths: list[Path] = []
    for path in REPORT_DIR.rglob("*"):
        if not path.is_file():
            continue
        if "__pycache__" in path.parts or path.suffix.lower() == ".pyc":
            continue
        if path.name in {"checksums.sha256", "evidence_manifest.json"}:
            continue
        checksum_paths.append(path)
    checksum_paths = sorted(set(checksum_paths), key=lambda path: relative_path(path))
    checksum_lines = [f"{sha256_file(path)}  {relative_path(path)}" for path in checksum_paths]
    (REPORT_DIR / "checksums.sha256").write_text("\n".join(checksum_lines) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "status": "BLOCKED_PENDING_APPROVAL",
                "report": relative_path(report_path),
                "checksums": len(checksum_paths),
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
