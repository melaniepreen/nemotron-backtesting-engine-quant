#!/usr/bin/env python3
"""Import HistData.com free forex M1 data and aggregate to M15 history.

The major FX pairs go back to 2000-2002 on HistData (the dates shown next to
each pair on the site are the *start* of history, not the end), so 3-5 years is
easily covered. Files are delivered per pair/year (current year per-month).

This importer auto-detects HistData's two 1-minute formats:

  * Generic ASCII  (DAT_ASCII_EURUSD_M1_2023.csv) — semicolon-separated:
        20230102 170000;1.066600;1.066700;1.066500;1.066600;0
  * MetaTrader     (DAT_MT_EURUSD_M1_2023.csv)    — comma-separated, date/time split:
        2023.01.02,17:00,1.066600,1.066700,1.066500,1.066600,0

Timestamps are US Eastern Standard Time (EST, no DST) — we convert to UTC,
resample to M15 OHLCV, and write one parquet per symbol to data/history/,
where the validator picks them up.

Two ways to get the CSVs:

  A) Automatic (default, uses httpx — already a project dep): scrapes the
     HistData download form token and fetches the ASCII M1 zips over HTTP:
         python scripts/import_histdata.py --download --start 2021 --end 2026

  B) Manual: download the yearly/monthly "1-Minute Bar" zips for each pair from
     https://www.histdata.com/download-free-forex-data/ (either the ASCII or
     MetaTrader page works), drop them in one folder, then:
         python scripts/import_histdata.py --input-dir C:\\path\\to\\histdata_zips

Only the competition's FX pairs (config/instruments.yaml) are imported.
"""

from __future__ import annotations

import argparse
import logging
import re
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from quanthack.config import Settings
from quanthack.data.loader import aggregate_ohlc_to_m15, write_m15_history

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("import_histdata")

HISTORY_DIR = ROOT / "data" / "history"
# Filenames: DAT_ASCII_EURUSD_M1_2023.csv, DAT_MT_EURUSD_M1_202301.csv, etc.
_PAIR_RE = re.compile(r"DAT_(?:ASCII|MT)_([A-Z]{6})_M1_\d{4,6}", re.IGNORECASE)


def _to_utc(naive: pd.Series) -> pd.Series:
    """HistData M1 timestamps are EST (UTC-5, no DST). Convert to UTC."""
    return naive.dt.tz_localize("Etc/GMT+5").dt.tz_convert("UTC")


def parse_histdata_csv(path: Path) -> pd.DataFrame:
    """Read one HistData M1 CSV (Generic ASCII *or* MetaTrader) -> OHLCV in UTC."""
    # Sniff the first non-empty line to pick the format.
    with open(path, "r", encoding="utf-8", errors="ignore") as fh:
        first = next((ln for ln in fh if ln.strip()), "")

    if ";" in first:
        # Generic ASCII: "YYYYMMDD HHMMSS;O;H;L;C;V"
        df = pd.read_csv(
            path, sep=";", header=None,
            names=["dt", "open", "high", "low", "close", "volume"],
            dtype={"dt": str},
        )
        naive = pd.to_datetime(df["dt"], format="%Y%m%d %H%M%S")
    else:
        # MetaTrader: "YYYY.MM.DD,HH:MM,O,H,L,C,V" (date and time are separate cols)
        df = pd.read_csv(
            path, sep=",", header=None,
            names=["date", "tm", "open", "high", "low", "close", "volume"],
            dtype={"date": str, "tm": str},
        )
        naive = pd.to_datetime(df["date"] + " " + df["tm"], format="%Y.%m.%d %H:%M")

    df["time"] = _to_utc(naive)
    return df[["time", "open", "high", "low", "close", "volume"]]


def symbol_from_filename(path: Path) -> str | None:
    m = _PAIR_RE.search(path.name)
    return m.group(1).upper() if m else None


def _extract_zips(input_dir: Path) -> None:
    """Unzip any HistData .zip archives in place (histdatacom leaves zips)."""
    import zipfile

    for zf in sorted(input_dir.rglob("*.zip")):
        try:
            with zipfile.ZipFile(zf) as z:
                z.extractall(zf.parent)
            logger.debug("Extracted %s", zf.name)
        except Exception as exc:
            logger.warning("Could not extract %s: %s", zf.name, exc)


def import_from_dir(input_dir: Path, symbols: list[str]) -> dict[str, int]:
    """Aggregate every matching CSV in `input_dir` into per-symbol M15 parquet."""
    _extract_zips(input_dir)
    files = sorted(input_dir.rglob("*.csv"))
    if not files:
        logger.warning("No .csv files found under %s", input_dir)
        return {}

    by_symbol: dict[str, list[pd.DataFrame]] = {}
    for f in files:
        sym = symbol_from_filename(f)
        if sym is None:
            logger.debug("Skipping unrecognised file: %s", f.name)
            continue
        if symbols and sym not in symbols:
            continue
        try:
            by_symbol.setdefault(sym, []).append(parse_histdata_csv(f))
            logger.info("Parsed %s (%s)", f.name, sym)
        except Exception as exc:
            logger.warning("Failed to parse %s: %s", f.name, exc)

    written: dict[str, int] = {}
    for sym, frames in by_symbol.items():
        m1 = pd.concat(frames, ignore_index=True)
        m15 = aggregate_ohlc_to_m15(m1, interval_minutes=15)
        path = write_m15_history(HISTORY_DIR, sym, m15)
        written[sym] = len(m15)
        logger.info("%s: %d M15 bars -> %s", sym, len(m15), path)
    return written


_BASE = "https://www.histdata.com"
_PAGE = _BASE + "/download-free-forex-historical-data/?/ascii/1-minute-bar-quotes"
_GET = _BASE + "/get.php"
_UA = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0 Safari/537.36"
_HIDDEN_RE = re.compile(r'<input[^>]*id="(tk|date|datemonth|platform|timeframe|fxpair)"[^>]*value="([^"]*)"', re.I)


def _download_one(client, pair: str, year: int, month: int | None, work_dir: Path) -> bool:
    """Scrape the HistData form token for one pair/year(/month) and fetch the zip."""
    sub = f"/{pair}/{year}" + (f"/{month}" if month else "")
    page_url = _PAGE + sub
    r = client.get(page_url, headers={"User-Agent": _UA})
    r.raise_for_status()
    fields = {k.lower(): v for k, v in _HIDDEN_RE.findall(r.text)}
    if "tk" not in fields:
        logger.warning("  %s %s%s: no download token on page (data may not exist)",
                       pair, year, f"-{month:02d}" if month else "")
        return False

    resp = client.post(
        _GET,
        data=fields,
        headers={"User-Agent": _UA, "Referer": page_url,
                 "Content-Type": "application/x-www-form-urlencoded"},
    )
    resp.raise_for_status()
    if not resp.content or resp.content[:2] != b"PK":  # PK = zip magic
        logger.warning("  %s %s%s: response was not a zip (%d bytes)",
                       pair, year, f"-{month:02d}" if month else "", len(resp.content))
        return False

    name = f"DAT_ASCII_{pair}_M1_{year}{f'{month:02d}' if month else ''}.zip"
    out = work_dir / name
    out.write_bytes(resp.content)
    logger.info("  downloaded %s (%d KB)", name, len(resp.content) // 1024)
    return True


def download_direct(symbols: list[str], start: int, end: int, work_dir: Path) -> Path:
    """Download HistData ASCII M1 zips directly over HTTP (no histdatacom).

    Past years come as one zip per year; the current year is split per month.
    """
    try:
        import httpx
    except ImportError:
        raise SystemExit("httpx required for --download. Run: pip install httpx")

    from datetime import datetime

    work_dir.mkdir(parents=True, exist_ok=True)
    now = datetime.utcnow()
    got = 0
    with httpx.Client(timeout=60.0, follow_redirects=True) as client:
        for pair in (s.upper() for s in symbols):
            logger.info("Downloading %s (%d-%d)...", pair, start, end)
            for year in range(start, end + 1):
                if year < now.year:
                    got += _download_one(client, pair, year, None, work_dir)
                elif year == now.year:
                    for month in range(1, now.month + 1):
                        got += _download_one(client, pair, year, month, work_dir)
                # future years: skip
    if got == 0:
        raise SystemExit("No archives downloaded — HistData may have changed; "
                         "try the manual --input-dir path.")
    logger.info("Downloaded %d archive(s) to %s", got, work_dir)
    return work_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="Import HistData.com forex M1 -> M15 history")
    parser.add_argument("--input-dir", type=Path, default=None, help="Folder of unzipped HistData CSVs")
    parser.add_argument("--download", action="store_true", help="Auto-download zips over HTTP first")
    parser.add_argument("--start", type=int, default=2021, help="Start year (download mode)")
    parser.add_argument("--end", type=int, default=2026, help="End year (download mode)")
    parser.add_argument("--symbol", type=str, default=None, help="Import one symbol only")
    args = parser.parse_args()

    settings = Settings.load()
    symbols = [args.symbol] if args.symbol else list(settings.fx_pairs)
    logger.info("Target FX symbols: %s", symbols)

    if args.download:
        work_dir = ROOT / "data" / "histdata_raw"
        input_dir = download_direct(symbols, args.start, args.end, work_dir)
    else:
        if not args.input_dir:
            raise SystemExit(
                "Provide --input-dir <folder of HistData CSVs>, or --download to fetch over HTTP."
            )
        input_dir = args.input_dir

    if not input_dir.exists():
        raise SystemExit(f"Input dir does not exist: {input_dir}")

    written = import_from_dir(input_dir, symbols)
    print("\n" + "=" * 60)
    print("  HISTDATA IMPORT SUMMARY")
    print("=" * 60)
    if written:
        for sym, n in sorted(written.items()):
            years = n / (96 * 252)  # ~96 M15 bars/day, ~252 trading days/yr
            print(f"  {sym:8s} {n:>8,d} M15 bars  (~{years:.1f} yr)")
    else:
        print("  Nothing imported — check filenames look like DAT_ASCII_EURUSD_M1_2023.csv")
    print(f"\n  Written to: {HISTORY_DIR}")
    print("  Next: python scripts/run_validation.py --forex-only")


if __name__ == "__main__":
    main()
