from __future__ import annotations

import hashlib
import json
import zipfile
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]
REPORT_DIR = PROJECT_ROOT / "reports" / "task_10e"
ZIP_PATH = PROJECT_ROOT / "reports" / "task_10e_spatial_design_evidence.zip"
VERIFY_PATH = PROJECT_ROOT / "reports" / "task_10e_spatial_design_evidence_zip_verification.json"
SIDECAR_PATH = PROJECT_ROOT / "reports" / "task_10e_spatial_design_evidence.zip.sha256"
MANIFEST_PATH = REPORT_DIR / "evidence_manifest.json"

FORBIDDEN_NAMES = {
    "imerg_v07_manabi_timeseries.npz",
    "imerg_v07_manabi_labels.npz",
    "imerg_v07_manabi_thresholds.npz",
    "mlp_train.npz",
    "mlp_validation.npz",
    "mlp_test.npz",
    "spatial_fit_context_mask.npz",
}
FORBIDDEN_SUFFIXES = {".pt", ".pth", ".h5", ".keras", ".pkl", ".joblib", ".onnx", ".ckpt", ".npz"}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def relative_path(path: Path) -> str:
    return str(path.resolve().relative_to(PROJECT_ROOT.resolve())).replace("\\", "/")


def evidence_files() -> list[Path]:
    files = []
    for path in REPORT_DIR.rglob("*"):
        if not path.is_file():
            continue
        if "__pycache__" in path.parts or path.suffix.lower() == ".pyc":
            continue
        if path.name == "evidence_manifest.json":
            continue
        files.append(path)
    return sorted(set(files), key=relative_path)


def main() -> None:
    files = evidence_files()
    for path in files:
        if path.name in FORBIDDEN_NAMES or path.suffix.lower() in FORBIDDEN_SUFFIXES:
            raise RuntimeError(f"forbidden large artifact selected: {path}")
    manifest = {
        "task": "10E",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "zip_path": relative_path(ZIP_PATH),
        "scope": "spatial design audit only; no training; no datasets created",
        "excluded_large_artifacts": sorted(FORBIDDEN_NAMES),
        "files": [
            {
                "path": relative_path(path),
                "sha256": sha256_file(path),
                "bytes": path.stat().st_size,
            }
            for path in files
        ],
    }
    MANIFEST_PATH.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    archive_files = files + [MANIFEST_PATH]
    with zipfile.ZipFile(ZIP_PATH, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as archive:
        for path in archive_files:
            archive.write(path, arcname=relative_path(path))
    with zipfile.ZipFile(ZIP_PATH, "r") as archive:
        names = archive.namelist()
        duplicates = sorted({name for name in names if names.count(name) > 1})
        testzip = archive.testzip()
        forbidden = sorted(
            name
            for name in names
            if Path(name).name in FORBIDDEN_NAMES or Path(name).suffix.lower() in FORBIDDEN_SUFFIXES
        )
        member_hashes_match = all(
            hashlib.sha256(archive.read(name)).hexdigest() == sha256_file(PROJECT_ROOT / name)
            for name in names
        )
    zip_sha = sha256_file(ZIP_PATH)
    zip_size = ZIP_PATH.stat().st_size
    expected_names = sorted(relative_path(path) for path in archive_files)
    checks = {
        "testzip": testzip is None,
        "member_hashes_match_local_files": member_hashes_match,
        "no_duplicates": not duplicates,
        "no_forbidden_large_artifacts": not forbidden,
        "expected_files_present": sorted(names) == expected_names,
        "checksums_present": relative_path(REPORT_DIR / "checksums.sha256") in names,
        "report_present": relative_path(REPORT_DIR / "TASK_10E_REPORT.md") in names,
        "audit_summary_present": relative_path(REPORT_DIR / "audit_summary.json") in names,
        "decision_file_present": relative_path(REPORT_DIR / "design_decision_required.json") in names,
        "test_results_present": relative_path(REPORT_DIR / "test_results.json") in names,
        "figures_present": all(
            relative_path(REPORT_DIR / name) in names
            for name in (
                "spatial_blocks_4.svg",
                "spatial_blocks_5.svg",
                "protocol_comparison.svg",
            )
        ),
        "scripts_present": relative_path(REPORT_DIR / "scripts" / "spatial_design_audit.py") in names
        and relative_path(REPORT_DIR / "scripts" / "finalize_task_10e.py") in names
        and relative_path(REPORT_DIR / "scripts" / "package_evidence.py") in names,
        "tests_present": relative_path(REPORT_DIR / "tests" / "test_spatial_design.py") in names,
    }
    passed = all(checks.values())
    verification = {
        "status": "PASS" if passed else "FAIL",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "zip_path": str(ZIP_PATH),
        "zip_relative_path": relative_path(ZIP_PATH),
        "bytes": zip_size,
        "file_count": len(names),
        "sha256": zip_sha,
        "testzip": testzip,
        "duplicates": duplicates,
        "forbidden": forbidden,
        "checks": checks,
        "files": names,
    }
    VERIFY_PATH.write_text(
        json.dumps(verification, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    SIDECAR_PATH.write_text(f"{zip_sha}  {relative_path(ZIP_PATH)}\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "status": verification["status"],
                "zip_path": str(ZIP_PATH),
                "bytes": zip_size,
                "file_count": len(names),
                "sha256": zip_sha,
            },
            ensure_ascii=False,
        )
    )
    if not passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
