#!/usr/bin/env python3
"""Run Northflank validation pipeline from the terminal (no GUI).

Requires: northflank CLI logged in (northflank login).

Usage:
    # Full pipeline: optional upload → 4 shards → merge → download params.json
    python scripts/run_northflank_ops.py

    # Shards + merge only (parquet already on volume)
    python scripts/run_northflank_ops.py --skip-upload

    # Download params.json only (after merge finished)
    python scripts/run_northflank_ops.py --download-only

    # Upload parquet only (upload-help must accept uploads while Running)
    python scripts/run_northflank_ops.py --upload-only
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def main() -> None:
    from quanthack.ops.northflank_cli import (
        download_params,
        northflank_available,
        run_full_northflank_pipeline,
        run_merge,
        run_shard,
        upload_history,
        start_job,
        wait_for_job,
        job_id,
    )

    parser = argparse.ArgumentParser(description="Northflank validation ops via CLI")
    parser.add_argument("--skip-upload", action="store_true", help="Skip upload-help step")
    parser.add_argument("--no-download", action="store_true", help="Do not download params.json")
    parser.add_argument("--upload-only", action="store_true", help="Start upload-help and upload parquet")
    parser.add_argument("--download-only", action="store_true", help="Download params.json only")
    parser.add_argument("--sequential", action="store_true", help="Run shard jobs one-at-a-time (default: parallel)")
    parser.add_argument("--shard", choices=("ema_forex", "ema_crypto", "vg_forex", "vg_crypto", "merge"))
    args = parser.parse_args()

    if not northflank_available():
        print("Install Northflank CLI: https://northflank.com/docs/v1/api/introduction")
        print("Then: northflank login")
        sys.exit(127)

    def on_line(line: str) -> None:
        print(line)

    if args.download_only:
        sys.exit(download_params(on_line=on_line))

    if args.upload_only:
        upload_job = job_id("upload")
        if start_job(upload_job, on_line=on_line) != 0:
            sys.exit(1)
        if wait_for_job(upload_job, on_line=on_line, timeout_seconds=180.0, until_running=True) != 0:
            sys.exit(1)
        sys.exit(upload_history(on_line=on_line))

    if args.shard:
        if args.shard == "merge":
            code = run_merge(on_line=on_line)
            if code == 0 and not args.no_download:
                code = download_params(on_line=on_line)
            sys.exit(code)
        sys.exit(run_shard(args.shard, on_line=on_line))

    code = run_full_northflank_pipeline(
        on_line=on_line,
        skip_upload=args.skip_upload,
        download=not args.no_download,
        sequential_shards=args.sequential,
    )
    sys.exit(code)


if __name__ == "__main__":
    main()
