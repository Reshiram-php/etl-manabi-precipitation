from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def main() -> int:
    parser = argparse.ArgumentParser(description="Acquire the IMERG V07 daily record.")
    parser.add_argument(
        "--mode",
        choices=("manifest", "download", "all"),
        default="download",
        help="manifest: rebuild the CMR manifest; download: run acquisition; all: both.",
    )
    parser.add_argument("acquire_args", nargs=argparse.REMAINDER)
    args = parser.parse_args()

    if args.mode in ("manifest", "all"):
        from src.lib import preflight

        preflight.main()

    if args.mode in ("download", "all"):
        from src.lib import acquire

        passthrough = list(args.acquire_args)
        if passthrough and passthrough[0] == "--":
            passthrough = passthrough[1:]
        sys.argv = [str(Path(__file__)), *passthrough]
        return acquire.main()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
