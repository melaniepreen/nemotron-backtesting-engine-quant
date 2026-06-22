#!/usr/bin/env python3
"""Extract FX training data from the pricer zip."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from quanthack.config import Settings
from quanthack.data.loader import build_bars_cache, extract_all_symbols


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract FX parquet from training zip")
    parser.add_argument("--overwrite", action="store_true", help="Re-extract parquet files")
    parser.add_argument("--build-cache", action="store_true", help="Build 15m OHLCV CSV cache")
    args = parser.parse_args()

    settings = Settings.load()
    if not settings.data_zip.exists():
        print(f"ERROR: Zip not found: {settings.data_zip}")
        sys.exit(1)

    print(f"Extracting {len(settings.fx_pairs)} symbols from {settings.data_zip.name}...")
    results = extract_all_symbols(
        settings.data_zip,
        settings.fx_pairs,
        settings.data_dir,
        overwrite=args.overwrite,
    )
    for sym, files in results.items():
        print(f"  {sym}: {len(files)} files")

    if args.build_cache:
        cache_dir = settings.root_dir / "data" / "cache"
        print("Building 15m bar cache...")
        bars = build_bars_cache(
            settings.data_dir,
            settings.fx_pairs,
            cache_dir,
            interval_minutes=settings.defaults.get("bar_interval_minutes", 15),
            defaults=settings.defaults,
        )
        for sym, df in bars.items():
            print(f"  {sym}: {len(df)} bars")

    print("Done.")


if __name__ == "__main__":
    main()
