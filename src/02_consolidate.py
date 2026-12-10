from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Audit/correct yearly IMERG arrays and consolidate the daily series."
    )
    parser.add_argument(
        "--skip-audit",
        action="store_true",
        help="Reuse an existing task_08b1_audit/audit_results.json.",
    )
    parser.add_argument(
        "--skip-correction",
        action="store_true",
        help="Reuse an existing task_08b1_corrected directory.",
    )
    args = parser.parse_args()

    status = 0
    if not args.skip_audit:
        from src.lib import correction_audit

        status = correction_audit.main()
        if status:
            return status

    if not args.skip_correction:
        from src.lib import correction

        status = correction.main()
        if status:
            return status

    from src.lib import consolidate

    return consolidate.main()


if __name__ == "__main__":
    raise SystemExit(main())
