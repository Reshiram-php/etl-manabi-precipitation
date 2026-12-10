from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent
STEP_FILES = {
    "1": REPO_ROOT / "src" / "01_acquire.py",
    "2": REPO_ROOT / "src" / "02_consolidate.py",
    "3": REPO_ROOT / "src" / "03_thresholds.py",
    "4": REPO_ROOT / "src" / "04_labels.py",
    "5": REPO_ROOT / "src" / "05_windows.py",
    "6": REPO_ROOT / "src" / "06_split_scale.py",
}


def parse_steps(value: str) -> list[str]:
    steps = [part.strip() for part in value.split(",") if part.strip()]
    unknown = [step for step in steps if step not in STEP_FILES]
    if unknown:
        raise SystemExit(f"unknown steps: {', '.join(unknown)}")
    return steps


def main() -> int:
    parser = argparse.ArgumentParser(description="Run the Manabi precipitation ETL.")
    parser.add_argument("--steps", default="1,2,3,4,5,6")
    parser.add_argument("--data-root", type=Path, default=REPO_ROOT / "data")
    parser.add_argument("--geo-root", type=Path, default=REPO_ROOT / "geo")
    parser.add_argument("--metadata-root", type=Path, default=REPO_ROOT / "metadata")
    parser.add_argument("--report-root", type=Path, default=None)
    parser.add_argument("--skip-audit", action="store_true")
    parser.add_argument("--skip-correction", action="store_true")
    parser.add_argument(
        "--acquire-args",
        nargs=argparse.REMAINDER,
        default=[],
        help="Arguments passed to src/01_acquire.py after --.",
    )
    args = parser.parse_args()

    data_root = args.data_root.resolve()
    report_root = (args.report_root or data_root / "qa_reports").resolve()
    env = os.environ.copy()
    env["MANABI_DATA_ROOT"] = str(data_root)
    env["MANABI_GEO_ROOT"] = str(args.geo_root.resolve())
    env["MANABI_METADATA_ROOT"] = str(args.metadata_root.resolve())
    env["MANABI_REPORT_ROOT"] = str(report_root)

    for step in parse_steps(args.steps):
        command = [sys.executable, str(STEP_FILES[step])]
        if step == "1" and args.acquire_args:
            passthrough = list(args.acquire_args)
            if passthrough and passthrough[0] == "--":
                passthrough = passthrough[1:]
            command.extend(passthrough)
        if step == "2":
            if args.skip_audit:
                command.append("--skip-audit")
            if args.skip_correction:
                command.append("--skip-correction")
        print(f"\n=== ETL step {step} ===", flush=True)
        completed = subprocess.run(command, cwd=REPO_ROOT, env=env, check=False)
        if completed.returncode:
            return completed.returncode
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
