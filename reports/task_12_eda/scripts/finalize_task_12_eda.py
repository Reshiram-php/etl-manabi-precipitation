from __future__ import annotations

import csv
import hashlib
import json
import platform
import re
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

import build_task_12_eda as build
import numpy as np


CORE_OUTPUTS = [
    ("TASK_12_EDA_REPORT.md", "training-only EDA technical report"),
    ("train_data_inventory.json", "training inventory and prefix validation"),
    ("train_feature_summary.json", "training precipitation and lag summary"),
    ("train_cell_summary.csv", "per-cell training label and precipitation summary"),
    ("train_temporal_summary.csv", "monthly and yearly training label summary"),
    ("train_read_isolation_audit.json", "physical NPZ read isolation audit"),
    ("figures/01_train_label_prevalence_by_cell.svg", "training label prevalence by target cell"),
    ("figures/02_train_label_monthly_prevalence.svg", "training label prevalence by month"),
    ("figures/03_train_daily_precipitation_distribution.svg", "training daily precipitation histogram"),
    ("figures/04_train_precipitation_monthly_climatology.svg", "training monthly precipitation climatology"),
    ("figures/05_train_wet_day_fraction_by_cell.svg", "training wet-day fraction by target cell"),
    ("figures/06_train_mlp_lag_distribution.svg", "raw seven-day MLP lag distribution"),
    ("input_register.csv", "input artifact register"),
]

TOOLING_OUTPUTS = [
    ("scripts/build_task_12_eda.py", "EDA build and physical prefix-reader implementation"),
    ("scripts/validate_task_12_eda.py", "output and isolation validator"),
    ("scripts/finalize_task_12_eda.py", "output register, execution audit, and checksum finalizer"),
    ("tests/test_task_12_eda.py", "prefix-reader and output-consistency tests"),
]

FINALIZATION_OUTPUTS = [
    ("execution_audit.json", "execution, environment, and immutability audit"),
    ("output_register.csv", "output artifact register"),
    ("checksums.sha256", "SHA-256 checksum manifest"),
]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def run_command(name: str, args: list[str]) -> tuple[dict[str, Any], str, str]:
    command = [sys.executable, *args]
    result = subprocess.run(command, cwd=build.PROJECT_ROOT, capture_output=True, text=True, timeout=300)
    if result.returncode != 0:
        print(result.stdout)
        print(result.stderr, file=sys.stderr)
        raise SystemExit(f"{name} failed with exit code {result.returncode}")
    record = {
        "name": name,
        "command": " ".join(command),
        "returncode": result.returncode,
        "status": "PASS",
    }
    return record, result.stdout, result.stderr


def verify_existing_checksums() -> dict[str, Any]:
    manifests = sorted(build.PROJECT_ROOT.glob("reports/task_10*/checksums.sha256"))
    entries = 0
    failures: list[str] = []
    for manifest in manifests:
        for line in manifest.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            digest, relative = line.split("  ", 1)
            relative = relative.strip()
            path = build.PROJECT_ROOT / relative
            entries += 1
            if not path.is_file():
                failures.append(f"missing: {relative}")
            elif sha256_file(path) != digest:
                failures.append(f"hash mismatch: {relative}")
    return {
        "status": "PASS" if not failures else "FAIL",
        "manifests": [build.relative_path(path) for path in manifests],
        "entries_verified": entries,
        "failures": failures,
    }


def build_output_rows() -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for relative, role in CORE_OUTPUTS + TOOLING_OUTPUTS:
        path = build.OUTPUT_DIR / relative
        rows.append(
            {
                "path": relative,
                "role": role,
                "bytes": path.stat().st_size,
                "sha256": sha256_file(path),
                "note": "",
            }
        )
    return rows


def main() -> int:
    checksums_path = build.OUTPUT_DIR / "checksums.sha256"
    for finalization_name in ("checksums.sha256", "output_register.csv", "execution_audit.json"):
        finalization_path = build.OUTPUT_DIR / finalization_name
        if finalization_path.exists():
            finalization_path.unlink()

    build_record, build_stdout, _ = run_command("build", [str(build.OUTPUT_DIR / "scripts" / "build_task_12_eda.py")])
    build_summary = json.loads(build_stdout)
    build_record["summary"] = build_summary

    validation_record, validation_stdout, _ = run_command(
        "validate",
        [str(build.OUTPUT_DIR / "scripts" / "validate_task_12_eda.py")],
    )
    validation_summary = json.loads(validation_stdout)
    validation_record["summary"] = validation_summary

    test_record, test_stdout, test_stderr = run_command(
        "tests",
        ["-m", "unittest", "discover", "-s", str(build.OUTPUT_DIR / "tests"), "-v"],
    )
    test_match = re.search(r"Ran (\d+) tests?", test_stdout + "\n" + test_stderr)
    test_record["summary"] = {
        "tests_run": int(test_match.group(1)) if test_match else None,
        "ok": "OK" in (test_stdout + "\n" + test_stderr),
    }
    if not test_record["summary"]["tests_run"] or not test_record["summary"]["ok"]:
        raise SystemExit("test discovery ran no tests or did not finish with OK")

    audit = json.loads((build.OUTPUT_DIR / "train_read_isolation_audit.json").read_text(encoding="utf-8"))
    inventory = json.loads((build.OUTPUT_DIR / "train_data_inventory.json").read_text(encoding="utf-8"))
    input_rows: list[dict[str, Any]] = []
    with (build.OUTPUT_DIR / "input_register.csv").open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            input_rows.append(
                {
                    "path": row["path"],
                    "sha256": row["sha256"],
                    "bytes": int(row["bytes"]),
                    "split_scope": row["split_scope"],
                    "read_mode": row["read_mode"],
                }
            )

    existing_checksums = verify_existing_checksums()
    if existing_checksums["status"] != "PASS":
        raise SystemExit("existing Task10 artifact checksum verification failed")

    output_rows = build_output_rows()
    audit_payload = {
        "task": "12",
        "status": "PASS",
        "scope": "training-only EDA with strict physical NPZ read isolation",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "numpy": np.__version__,
            "working_directory": str(build.PROJECT_ROOT),
        },
        "commands": [build_record, validation_record, test_record],
        "physical_isolation": audit["summary"],
        "prefix_validation": inventory["prefix_validation"],
        "inputs": input_rows,
        "artifacts": {row["path"]: row["sha256"] for row in output_rows},
        "existing_task10_checksum_verification": existing_checksums,
        "finalization": {
            "output_register": "output_register.csv",
            "checksum_manifest": "checksums.sha256",
            "checksum_algorithm": "SHA-256",
            "checksum_manifest_self_excluded": True,
            "validation_run_before_checksum_manifest_creation": True,
        },
        "limitations": [
            "Descriptive training-only EDA; no model training, benchmarking, or selection.",
            "Validation and test features, labels, precipitation values, and metrics were not inspected.",
            "No validation/test payload bytes were decompressed.",
        ],
    }
    audit_path = build.OUTPUT_DIR / "execution_audit.json"
    audit_path.write_text(json.dumps(audit_payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    output_rows.append(
        {
            "path": "execution_audit.json",
            "role": "execution, environment, and immutability audit",
            "bytes": audit_path.stat().st_size,
            "sha256": sha256_file(audit_path),
            "note": "",
        }
    )
    for relative, role, note in (
        ("output_register.csv", "output artifact register", "self-referential hash omitted; checksum recorded in checksums.sha256"),
        ("checksums.sha256", "SHA-256 checksum manifest", "checksum manifest self-excluded"),
    ):
        output_rows.append(
            {
                "path": relative,
                "role": role,
                "bytes": (build.OUTPUT_DIR / relative).stat().st_size if (build.OUTPUT_DIR / relative).exists() else "",
                "sha256": "",
                "note": note,
            }
        )

    register_path = build.OUTPUT_DIR / "output_register.csv"
    with register_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["path", "role", "bytes", "sha256", "note"], lineterminator="\n")
        writer.writeheader()
        writer.writerows(output_rows)

    checksum_targets = [row["path"] for row in output_rows if row["path"] != "checksums.sha256"]
    checksum_lines = [f"{sha256_file(build.OUTPUT_DIR / relative)}  {relative}" for relative in checksum_targets]
    checksums_path.write_text("\n".join(checksum_lines) + "\n", encoding="utf-8")

    print(
        json.dumps(
            {
                "status": "PASS",
                "checksum_entries": len(checksum_lines),
                "output_register_rows": len(output_rows),
                "existing_checksums_verified": existing_checksums["entries_verified"],
                "validation_checks": validation_summary["checks"],
                "tests_run": test_record["summary"]["tests_run"],
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
