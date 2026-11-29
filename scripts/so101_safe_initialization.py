"""Offline-only entry point. No option can select a real motor bus."""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from so101_residual.safe_initialization import SafeInitialization


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("offline",), default="offline")
    parser.add_argument(
        "--report", type=Path, help="Write an offline JSON result to this file"
    )
    machine = SafeInitialization()
    try:
        # Only argparse's help exit is successful. A SystemExit(0) from run(),
        # serialization, or output is still a failed initialization command.
        try:
            args = parser.parse_args(argv)
        except SystemExit as exc:
            if exc.code == 0:
                return 0
            raise
        result = machine.run()
        report = json.dumps(
            result.to_dict(), indent=2, ensure_ascii=False, allow_nan=False
        )
        if args.report is not None:
            # Avoid silently replacing a previous safety report or any user file.
            with args.report.open("x", encoding="utf-8") as stream:
                stream.write(report + "\n")
        print(report, flush=True)
        return 0 if result.offline_success else 1
    except BaseException as exc:  # noqa: BLE001
        result = machine.stop(exc)
    try:
        print(
            json.dumps(result.to_dict(), indent=2, ensure_ascii=False, allow_nan=False),
            flush=True,
        )
    except BaseException:  # noqa: BLE001
        # The state is already STOP. A broken output channel must not turn the
        # command into success or prevent the caller receiving a failure code.
        return 1
    return 1


if __name__ == "__main__":
    sys.exit(main())
