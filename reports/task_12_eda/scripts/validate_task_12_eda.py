from __future__ import annotations

import csv
import hashlib
import json
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

import build_task_12_eda as build


REQUIRED_OUTPUTS = [
    "TASK_12_EDA_REPORT.md",
    "train_data_inventory.json",
    "train_feature_summary.json",
    "train_cell_summary.csv",
    "train_temporal_summary.csv",
    "train_read_isolation_audit.json",
    "input_register.csv",
    "figures/01_train_label_prevalence_by_cell.svg",
    "figures/02_train_label_monthly_prevalence.svg",
    "figures/03_train_daily_precipitation_distribution.svg",
    "figures/04_train_precipitation_monthly_climatology.svg",
    "figures/05_train_wet_day_fraction_by_cell.svg",
    "figures/06_train_mlp_lag_distribution.svg",
]

EXPECTED_STRICT_READS = {
    ("data/processed/imerg_v07_manabi_timeseries.npz", "precipitation.npy"): (build.TRAIN_HISTORY_DAYS, (10_135, 29, 21)),
    ("data/processed/imerg_v07_manabi_timeseries.npz", "precipitation_cnt.npy"): (build.TRAIN_HISTORY_DAYS, (10_135, 29, 21)),
    ("data/processed/imerg_v07_manabi_timeseries.npz", "dates.npy"): (build.TRAIN_HISTORY_DAYS, (10_135,)),
    ("data/processed/task_10c/sample_index.npz", "label_date_indices.npy"): (build.TRAIN_SAMPLES, (1_587_898,)),
    ("data/processed/task_10c/sample_index.npz", "history_indices.npy"): (build.TRAIN_SAMPLES, (1_587_898, build.HISTORY_STEPS)),
    ("data/processed/task_10c/sample_index.npz", "target_cell_ids.npy"): (build.TRAIN_SAMPLES, (1_587_898,)),
    ("data/processed/task_10c/sample_index.npz", "target_storage_rows.npy"): (build.TRAIN_SAMPLES, (1_587_898,)),
    ("data/processed/task_10c/sample_index.npz", "target_storage_cols.npy"): (build.TRAIN_SAMPLES, (1_587_898,)),
    ("data/processed/task_10c/sample_index.npz", "label_date.npy"): (build.TRAIN_SAMPLES, (1_587_898,)),
    ("data/processed/task_10c/sample_index.npz", "labels.npy"): (build.TRAIN_SAMPLES, (1_587_898,)),
}

EXPECTED_FULL_READS = {
    ("data/processed/imerg_v07_manabi_timeseries.npz", "lat.npy"): ((29,), 29),
    ("data/processed/imerg_v07_manabi_timeseries.npz", "lon.npy"): ((21,), 21),
    ("data/processed/imerg_v07_manabi_thresholds.npz", "target_cell_id.npy"): ((158,), 158),
    ("data/processed/imerg_v07_manabi_thresholds.npz", "q95_all.npy"): ((158,), 158),
    ("data/processed/imerg_v07_manabi_thresholds.npz", "final_eligible.npy"): ((158,), 158),
}

DENIED_NAMES = {
    "label_observation_valid.npy",
    "split.npy",
    "validation_sample_index.npy",
    "test_sample_index.npy",
    "test_context_mask.npy",
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def main() -> int:
    errors: list[str] = []
    checks = 0

    def check(condition: bool, message: str) -> None:
        nonlocal checks
        checks += 1
        if not condition:
            errors.append(message)

    for rel_path in REQUIRED_OUTPUTS:
        path = build.OUTPUT_DIR / rel_path
        check(path.is_file(), f"missing output: {rel_path}")
        if path.is_file():
            check(path.stat().st_size > 0, f"empty output: {rel_path}")

    inventory_path = build.OUTPUT_DIR / "train_data_inventory.json"
    feature_path = build.OUTPUT_DIR / "train_feature_summary.json"
    audit_path = build.OUTPUT_DIR / "train_read_isolation_audit.json"
    cell_path = build.OUTPUT_DIR / "train_cell_summary.csv"
    temporal_path = build.OUTPUT_DIR / "train_temporal_summary.csv"
    register_path = build.OUTPUT_DIR / "input_register.csv"
    report_path = build.OUTPUT_DIR / "TASK_12_EDA_REPORT.md"

    if errors:
        for error in errors:
            print(f"FAIL: {error}")
        return 1

    inventory = read_json(inventory_path)
    feature = read_json(feature_path)
    audit = read_json(audit_path)
    input_register_file = read_csv(register_path)
    cell_rows = read_csv(cell_path)
    temporal_rows = read_csv(temporal_path)
    report = report_path.read_text(encoding="utf-8")

    check(inventory.get("task") == "12", "inventory task is not 12")
    check(inventory.get("status") == "PASS", "inventory status is not PASS")
    train_inventory = inventory["train_inventory"]
    check(train_inventory["train_samples"] == build.TRAIN_SAMPLES, "inventory train sample count mismatch")
    check(train_inventory["unique_label_dates"] == build.TRAIN_LABEL_DATES, "inventory label date count mismatch")
    check(train_inventory["history_days"] == build.TRAIN_HISTORY_DAYS, "inventory history day count mismatch")
    check(train_inventory["target_cells"] == build.CELL_COUNT, "inventory target cell count mismatch")
    check(train_inventory["train_positive"] + train_inventory["train_negative"] == build.TRAIN_SAMPLES, "inventory label counts do not add up")
    check(abs(float(train_inventory["train_prevalence"]) - train_inventory["train_positive"] / build.TRAIN_SAMPLES) < 1e-15, "inventory prevalence mismatch")

    prefix = inventory["prefix_validation"]
    check(prefix["train_samples"] == build.TRAIN_SAMPLES, "prefix validation sample count mismatch")
    check(prefix["train_label_dates"] == build.TRAIN_LABEL_DATES, "prefix validation label date count mismatch")
    check(prefix["train_history_days"] == build.TRAIN_HISTORY_DAYS, "prefix validation history count mismatch")
    check(prefix["target_cells"] == build.CELL_COUNT, "prefix validation target cell count mismatch")
    check(prefix["history_precedes_label"] is True, "history precedence validation failed")
    check(prefix["history_within_training_span"] is True, "history-span validation failed")
    check(prefix["history_consecutive"] is True, "history-consecutive validation failed")
    check(prefix["precipitation_valid"] is True, "precipitation validation failed")
    check(prefix["labels_binary"] is True, "label binary validation failed")

    check(feature["target_cell_days"] == build.CELL_COUNT * build.TRAIN_HISTORY_DAYS, "feature target-cell day count mismatch")
    check(len(feature["raw_seven_day_lag_summary"]) == build.HISTORY_STEPS, "lag column count mismatch")
    for lag in feature["raw_seven_day_lag_summary"]:
        check(lag["count"] == build.TRAIN_SAMPLES, f"lag {lag['column']} row count mismatch")
        check(lag["zero_count"] + lag["wet_count"] == lag["count"], f"lag {lag['column']} zero/wet counts do not add up")
        check(lag["minimum"] >= 0.0, f"lag {lag['column']} has a negative minimum")
    history_validation = feature["history_validation"]
    check(history_validation["train_samples"] == build.TRAIN_SAMPLES, "lag validation sample count mismatch")
    check(history_validation["history_shape"] == [build.TRAIN_SAMPLES, build.HISTORY_STEPS], "lag validation shape mismatch")
    check(history_validation["history_minimum"] == 0, "lag validation minimum index mismatch")
    check(history_validation["history_maximum"] == build.TRAIN_HISTORY_DAYS - 1, "lag validation maximum index mismatch")
    check(history_validation["label_index_maximum"] == build.TRAIN_HISTORY_DAYS, "label index maximum mismatch")
    check(history_validation["history_precedes_label"] is True, "lag history precedence failed")
    check(history_validation["history_within_training_span"] is True, "lag history span failed")
    check(history_validation["history_consecutive"] is True, "lag history consecutiveness failed")
    check(history_validation["lag_finite_nonnegative"] is True, "lag finite/non-negative failed")
    distribution = feature["raw_precipitation_distribution"]
    check(distribution["count"] == build.CELL_COUNT * build.TRAIN_HISTORY_DAYS, "precipitation distribution count mismatch")
    check(distribution["zero_count"] + distribution["wet_count"] == distribution["count"], "precipitation zero/wet counts do not add up")
    check(abs(distribution["zero_fraction"] + distribution["wet_fraction"] - 1.0) < 1e-15, "precipitation fractions do not sum to one")
    check(distribution["minimum"] >= 0.0, "precipitation minimum is negative")
    check(distribution["maximum"] >= distribution["minimum"], "precipitation maximum is below minimum")
    check(len(feature["monthly_precipitation_climatology"]) == 12, "monthly climatology does not have 12 rows")
    check(feature["monthly_label_prevalence_rows"] == 240, "monthly label prevalence row count mismatch")

    check(len(cell_rows) == build.CELL_COUNT, "cell summary row count mismatch")
    check(len({row["target_cell_id"] for row in cell_rows}) == build.CELL_COUNT, "cell summary has duplicate cells")
    check(sum(int(row["train_samples"]) for row in cell_rows) == build.TRAIN_SAMPLES, "cell summary sample total mismatch")
    check(sum(int(row["train_positive"]) for row in cell_rows) == train_inventory["train_positive"], "cell summary positive total mismatch")
    check(sum(int(row["train_negative"]) for row in cell_rows) == train_inventory["train_negative"], "cell summary negative total mismatch")
    for row in cell_rows:
        total = int(row["train_samples"])
        positive = int(row["train_positive"])
        negative = int(row["train_negative"])
        check(total == build.TRAIN_LABEL_DATES, f"{row['target_cell_id']} sample count mismatch")
        check(positive + negative == total, f"{row['target_cell_id']} label counts do not add up")
        check(abs(float(row["train_prevalence"]) - positive / total) < 1e-15, f"{row['target_cell_id']} prevalence mismatch")
        check(0.0 <= float(row["train_wet_fraction"]) <= 1.0, f"{row['target_cell_id']} wet fraction out of range")
        check(float(row["q95_all"]) >= 0.0, f"{row['target_cell_id']} q95 is negative")

    monthly_rows = [row for row in temporal_rows if row["period_type"] == "monthly"]
    yearly_rows = [row for row in temporal_rows if row["period_type"] == "yearly"]
    check(len(monthly_rows) == 240, "monthly temporal summary row count mismatch")
    check(len(yearly_rows) == 20, "yearly temporal summary row count mismatch")
    check(len(monthly_rows) + len(yearly_rows) == len(temporal_rows), "temporal summary has an unexpected row type")
    for label, rows in (("monthly", monthly_rows), ("yearly", yearly_rows)):
        check(sum(int(row["samples"]) for row in rows) == build.TRAIN_SAMPLES, f"{label} sample total mismatch")
        check(sum(int(row["positives"]) for row in rows) == train_inventory["train_positive"], f"{label} positive total mismatch")
        check(sum(int(row["negatives"]) for row in rows) == train_inventory["train_negative"], f"{label} negative total mismatch")
        for row in rows:
            samples = int(row["samples"])
            positives = int(row["positives"])
            check(positives + int(row["negatives"]) == samples, f"{label} {row['period']} label counts do not add up")
            check(abs(float(row["prevalence"]) - positives / samples) < 1e-15, f"{label} {row['period']} prevalence mismatch")
    check(len({row["period"] for row in monthly_rows}) == len(monthly_rows), "monthly periods are not unique")
    check(len({row["period"] for row in yearly_rows}) == len(yearly_rows), "yearly periods are not unique")

    check(audit.get("task") == "12", "isolation audit task is not 12")
    check(audit.get("status") == "PASS", "isolation audit status is not PASS")
    summary = audit["summary"]
    records = audit["records"]
    check(summary["read_count"] == len(records), "isolation read count mismatch")
    check(summary["mixed_prefix_read_count"] == len(EXPECTED_STRICT_READS), "mixed prefix read count mismatch")
    check(summary["train_only_or_static_read_count"] == len(EXPECTED_FULL_READS), "static read count mismatch")
    check(summary["train_prefix_violations"] == 0, "isolation audit reports prefix violations")
    check(summary["denied_members_opened"] == 0, "isolation audit reports denied members opened")
    check(summary["validation_payload_bytes_decompressed"] == 0, "validation payload bytes were decompressed")
    check(summary["test_payload_bytes_decompressed"] == 0, "test payload bytes were decompressed")
    check(summary["no_validation_or_test_payload_decompressed"] is True, "isolation flag is false")
    check(summary["total_decompressed_bytes"] == sum(int(record["decompressed_bytes"]) for record in records), "total decompressed bytes mismatch")
    check(summary["total_uncompressed_bytes_not_decompressed"] == sum(int(record["uncompressed_bytes_not_decompressed"]) for record in records), "total undecompressed bytes mismatch")
    check(summary["total_compressed_bytes_read"] == sum(int(record["compressed_bytes_read"]) for record in records), "total compressed bytes mismatch")
    check(audit["policy"]["allowed_mixed_prefixes"] == {"sample_index": build.TRAIN_SAMPLES, "labels": build.TRAIN_LABEL_DATES, "timeseries": build.TRAIN_HISTORY_DAYS}, "allowed mixed prefix policy mismatch")

    seen: set[tuple[str, str]] = set()
    strict_seen: set[tuple[str, str]] = set()
    full_seen: set[tuple[str, str]] = set()
    for record in records:
        key = (record["archive"], record["member"])
        check(key not in seen, f"duplicate audit record: {key}")
        seen.add(key)
        check(record["allowed"] is True, f"audit record not allowed: {key}")
        check(record["member"] not in DENIED_NAMES, f"denied member in audit: {record['member']}")
        check("mlp_validation" not in record["archive"], f"validation archive in audit: {record['archive']}")
        check("mlp_test" not in record["archive"], f"test archive in audit: {record['archive']}")
        check("mlp_inputs_raw" not in record["archive"], f"mixed raw MLP archive in audit: {record['archive']}")
        check("fold_manifest" not in record["archive"], f"fold manifest in audit: {record['archive']}")
        check(record["compression_method"] == "DEFLATED", f"non-deflated member: {key}")
        check(record["compression_code"] == 8, f"unexpected compression code: {key}")
        check(record["fortran_order"] is False, f"Fortran-order member in audit: {key}")
        check(record["member_uncompressed_bytes"] == record["header_uncompressed_bytes"] + (record["rows_total"] * record["payload_uncompressed_bytes"] // max(1, record["rows_read"])), f"member size contract mismatch: {key}")
        check(record["payload_byte_range_uncompressed"][0] == record["header_uncompressed_bytes"], f"payload start mismatch: {key}")
        check(record["payload_byte_range_uncompressed"][1] == record["header_uncompressed_bytes"] + record["payload_uncompressed_bytes"], f"payload end mismatch: {key}")
        check(record["decompressed_bytes"] == record["expected_decompressed_bytes"], f"decompressed byte count mismatch: {key}")
        check(record["decompressed_bytes"] == record["header_uncompressed_bytes"] + record["payload_uncompressed_bytes"], f"decompressed range mismatch: {key}")
        check(record["compressed_bytes_read"] <= record["compressed_member_bytes"], f"compressed bytes exceed member: {key}")
        if record["strict_train_prefix"]:
            strict_seen.add(key)
            check(record["rows_read"] < record["rows_total"], f"strict prefix does not stop early: {key}")
            check(record["uncompressed_bytes_not_decompressed"] > 0, f"strict prefix left no bytes unread: {key}")
            check(record["compressed_bytes_read"] < record["compressed_member_bytes"], f"strict prefix consumed full compressed member: {key}")
        else:
            full_seen.add(key)
            check(record["rows_read"] == record["rows_total"], f"full read is incomplete: {key}")
            check(record["uncompressed_bytes_not_decompressed"] == 0, f"full read left bytes unread: {key}")

    check(strict_seen == set(EXPECTED_STRICT_READS), "strict prefix read set mismatch")
    check(full_seen == set(EXPECTED_FULL_READS), "static/full read set mismatch")
    for key, (expected_rows, expected_shape) in EXPECTED_STRICT_READS.items():
        record = next((item for item in records if (item["archive"], item["member"]) == key), None)
        check(record is not None, f"missing strict read record: {key}")
        if record is not None:
            check(record["rows_read"] == expected_rows, f"strict row count mismatch: {key}")
            check(tuple(record["shape"]) == expected_shape, f"strict shape mismatch: {key}")
    for key, (expected_shape, expected_rows) in EXPECTED_FULL_READS.items():
        record = next((item for item in records if (item["archive"], item["member"]) == key), None)
        check(record is not None, f"missing full read record: {key}")
        if record is not None:
            check(tuple(record["shape"]) == expected_shape, f"full shape mismatch: {key}")
            check(record["rows_read"] == expected_rows, f"full row count mismatch: {key}")

    expected_register = {
        "data/processed/task_10c/sample_index.npz": "e9a629b377b7f60dd71025d1bdeae75612bd61c2cc88d829abaf398f97191da0",
        "data/processed/imerg_v07_manabi_timeseries.npz": "157a004b076ef40714e4e5d64f51f108e5f61fb30e32fa9a6da6a1b959cfe017",
        "data/processed/imerg_v07_manabi_thresholds.npz": "960f02baaeaf7e27a41c5d12ce4ddbb9f44357695dc18f9717d9303b1aa1014e",
        "data/processed/task_10f/spatial_block_assignment.csv": "1ec8950040135f6bbfbb5c0ac684aff37483aa45669c85b0c530bdcbc9603d83",
        "data/processed/task_10f/approved_configuration.json": "a560d51a20d04c44ce35637bf02b58e5cf4a5d13c56ed5da617d2073f78c7532",
    }
    check(len(input_register_file) == len(expected_register), "input register row count mismatch")
    for row in input_register_file:
        path = build.PROJECT_ROOT / row["path"]
        check(path.is_file(), f"input register path missing: {row['path']}")
        if path.is_file():
            check(int(row["bytes"]) == path.stat().st_size, f"input register byte count mismatch: {row['path']}")
            check(row["sha256"] == sha256_file(path), f"input register hash mismatch: {row['path']}")
            check(row["sha256"] == expected_register.get(row["path"]), f"unexpected input hash: {row['path']}")
    check({row["path"] for row in input_register_file} == set(expected_register), "input register paths mismatch")
    check(inventory["physical_isolation"] == summary, "inventory isolation summary mismatch")
    check(inventory["feature_summary"]["target_cell_days"] == feature["target_cell_days"], "inventory feature day count mismatch")

    for rel_path in REQUIRED_OUTPUTS:
        if not rel_path.endswith(".svg"):
            continue
        path = build.OUTPUT_DIR / rel_path
        try:
            root = ET.parse(path).getroot()
        except ET.ParseError as exc:
            check(False, f"invalid SVG {rel_path}: {exc}")
            continue
        check(root.tag.endswith("svg"), f"SVG root is not svg: {rel_path}")
        check(root.find("{http://www.w3.org/2000/svg}title") is not None, f"SVG title missing: {rel_path}")

    check("Training-Only Data Review" in report, "report title missing")
    check("Physical read isolation: **PASS**" in report, "report isolation status missing")
    check("Validation and test features, labels, precipitation values, and metrics were not inspected." in report, "report scope warning missing")
    check("Lowest yearly prevalence" in report and "1998-11" not in report.split("Lowest yearly prevalence", 1)[1].split("\n", 1)[0], "yearly prevalence line is contaminated by monthly rows")
    check(not (build.OUTPUT_DIR / "train_missingness_summary.csv").exists(), "unapproved missingness summary exists")
    check(not (build.PROJECT_ROOT / "notebook.ipynb").exists(), "root notebook exists")

    checksum_path = build.OUTPUT_DIR / "checksums.sha256"
    if checksum_path.is_file():
        checksum_entries: dict[str, str] = {}
        for line in checksum_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            digest, rel_path = line.split("  ", 1)
            checksum_entries[rel_path.strip()] = digest
        check(len(checksum_entries) == len(set(checksum_entries)), "checksum file has duplicate paths")
        for rel_path, digest in checksum_entries.items():
            path = build.OUTPUT_DIR / rel_path
            check(path.is_file(), f"checksum path missing: {rel_path}")
            if path.is_file():
                check(sha256_file(path) == digest, f"checksum mismatch: {rel_path}")
        for rel_path in REQUIRED_OUTPUTS:
            check(rel_path in checksum_entries, f"checksum missing required output: {rel_path}")

    register_path = build.OUTPUT_DIR / "output_register.csv"
    if register_path.is_file():
        register_rows = read_csv(register_path)
        register_paths = {row["path"] for row in register_rows}
        check(len(register_rows) == 20, "output register row count mismatch")
        check(len(register_paths) == len(register_rows), "output register has duplicate paths")
        check(set(REQUIRED_OUTPUTS).issubset(register_paths), "output register is missing a required output")
        check("execution_audit.json" in register_paths, "output register is missing execution_audit.json")
        check("checksums.sha256" in register_paths, "output register is missing checksums.sha256")
        check("output_register.csv" in register_paths, "output register does not list itself")
        for row in register_rows:
            path = build.OUTPUT_DIR / row["path"]
            check(path.is_file(), f"output register path missing: {row['path']}")
            if path.is_file() and row["bytes"]:
                check(int(row["bytes"]) == path.stat().st_size, f"output register byte count mismatch: {row['path']}")
            if path.is_file() and row["sha256"]:
                check(sha256_file(path) == row["sha256"], f"output register hash mismatch: {row['path']}")

    execution_audit_path = build.OUTPUT_DIR / "execution_audit.json"
    if execution_audit_path.is_file():
        execution_audit = read_json(execution_audit_path)
        check(execution_audit.get("task") == "12", "execution audit task is not 12")
        check(execution_audit.get("status") == "PASS", "execution audit status is not PASS")
        check(execution_audit.get("physical_isolation") == summary, "execution audit isolation summary mismatch")
        commands = execution_audit.get("commands", [])
        check(len(commands) == 3, "execution audit command count mismatch")
        for command in commands:
            check(command.get("returncode") == 0, f"execution audit command failed: {command.get('name')}")
            check(command.get("status") == "PASS", f"execution audit command status is not PASS: {command.get('name')}")
        tests_command = next((item for item in commands if item.get("name") == "tests"), None)
        check(tests_command is not None, "execution audit is missing tests command")
        if tests_command is not None:
            check(tests_command["summary"]["tests_run"] == 14, "execution audit test count mismatch")
            check(tests_command["summary"]["ok"] is True, "execution audit tests did not finish OK")
        existing = execution_audit.get("existing_task10_checksum_verification", {})
        check(existing.get("status") == "PASS", "existing Task10 checksum verification failed")
        check(existing.get("failures") == [], "existing Task10 checksum verification has failures")
        check(existing.get("entries_verified") == 182, "existing Task10 checksum entry count mismatch")
        artifacts = execution_audit.get("artifacts", {})
        check(len(artifacts) == 17, "execution audit artifact count mismatch")
        for rel_path, digest in artifacts.items():
            path = build.OUTPUT_DIR / rel_path
            check(path.is_file(), f"execution audit artifact missing: {rel_path}")
            if path.is_file():
                check(sha256_file(path) == digest, f"execution audit hash mismatch: {rel_path}")

    if errors:
        for error in errors:
            print(f"FAIL: {error}")
        print(json.dumps({"status": "FAIL", "checks": checks, "failures": len(errors)}, indent=2))
        return 1

    print(
        json.dumps(
            {
                "status": "PASS",
                "checks": checks,
                "outputs": len(REQUIRED_OUTPUTS),
                "audit_records": len(records),
                "strict_prefix_reads": len(strict_seen),
                "static_reads": len(full_seen),
                "decompressed_bytes": summary["total_decompressed_bytes"],
                "undecompressed_bytes": summary["total_uncompressed_bytes_not_decompressed"],
                "checksum_verified": checksum_path.is_file(),
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
