#!/usr/bin/env python3
"""Merge parallel Northflank validation shards into config/params.json.

Each shard job runs with --no-write and its own --output JSON. This script
horse-races EMA vs VG per symbol (higher walk-forward PF wins) and writes the
combined ``validated`` manifest for live trading.

Usage:
    python scripts/merge_validation_shards.py
    python scripts/merge_validation_shards.py --shard-dir data/backtests/shards --dry-run
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

DEFAULT_SHARDS = (
    "shard_ema_forex.json",
    "shard_ema_crypto.json",
    "shard_vg_forex.json",
    "shard_vg_crypto.json",
)


def _horse_race_score(entry: dict) -> tuple[float, float]:
    return (float(entry.get("wf_pf", 0)), float(entry.get("cpcv_prob_positive", 0)))


def _pick_winner(existing: dict, incoming: dict) -> dict:
    if _horse_race_score(incoming) > _horse_race_score(existing):
        winner = dict(incoming)
        winner["horse_race_winner"] = incoming.get("method", "unknown")
        return winner
    out = dict(existing)
    out["horse_race_winner"] = existing.get("method", "unknown")
    return out


def merge_validated(reports: list[dict]) -> dict[str, dict]:
    merged: dict[str, dict] = {}
    for report in reports:
        for sym, entry in (report.get("validated") or {}).items():
            if sym in merged:
                merged[sym] = _pick_winner(merged[sym], entry)
            else:
                merged[sym] = dict(entry)
    return merged


def main() -> None:
    parser = argparse.ArgumentParser(description="Merge validation shard JSONs into params.json")
    parser.add_argument(
        "--shard-dir",
        type=Path,
        default=ROOT / "data" / "backtests" / "shards",
        help="Directory containing shard_*.json files",
    )
    parser.add_argument(
        "--params",
        type=Path,
        default=ROOT / "config" / "params.json",
        help="params.json to update",
    )
    parser.add_argument("--dry-run", action="store_true", help="Print merge result; do not write")
    args = parser.parse_args()

    shard_paths = [args.shard_dir / name for name in DEFAULT_SHARDS]
    missing = [p for p in shard_paths if not p.is_file()]
    if missing:
        print("Missing shard(s) — run all four validation jobs first:", file=sys.stderr)
        for p in missing:
            print(f"  {p}", file=sys.stderr)
        if args.shard_dir.is_dir():
            found = sorted(args.shard_dir.glob("shard_*.json"))
            if found:
                print(f"  (found in {args.shard_dir}: {[f.name for f in found]})", file=sys.stderr)
            else:
                print(f"  (no shard_*.json in {args.shard_dir})", file=sys.stderr)
        sys.exit(1)

    reports: list[dict] = []
    for path in shard_paths:
        with path.open(encoding="utf-8") as f:
            reports.append(json.load(f))
        n = len((reports[-1].get("validated") or {}))
        print(f"  loaded {path.name}: {n} validated symbol(s)")

    merged = merge_validated(reports)
    print(f"\nMerged validated: {len(merged)} symbol(s)")
    for sym in sorted(merged):
        v = merged[sym]
        method = v.get("method", "?")
        wf = v.get("wf_pf", 0)
        winner = v.get("horse_race_winner", method)
        tag = f" [horse-race -> {winner}]" if winner != method else ""
        print(f"  {sym:8s} {method:22s} WF pf={wf:.2f}{tag}")

    if args.dry_run:
        print("\n(dry-run: params.json not modified)")
        return

    params: dict = {}
    if args.params.is_file():
        with args.params.open(encoding="utf-8") as f:
            params = json.load(f)
    params["validated"] = merged
    with args.params.open("w", encoding="utf-8") as f:
        json.dump(params, f, indent=2)
    print(f"\nWrote {len(merged)} symbol(s) to {args.params}")


if __name__ == "__main__":
    main()
