"""Load and aggregate pricer parquet data to 15-minute OHLCV bars."""

from __future__ import annotations

import re
import zipfile
from pathlib import Path

import pandas as pd

from quanthack.data.features import add_features


def mid_price(df: pd.DataFrame) -> pd.Series:
    return (df["bid"] + df["ask"]) / 2.0


def aggregate_to_ohlcv(ticks: pd.DataFrame, interval_minutes: int = 15) -> pd.DataFrame:
    """Aggregate tick/ladder data to OHLCV bars using mid-price."""
    df = ticks.copy()
    df["time"] = pd.to_datetime(df["time"], utc=True)
    df["mid"] = mid_price(df)
    df = df.set_index("time").sort_index()

    rule = f"{interval_minutes}min"
    ohlcv = df["mid"].resample(rule).ohlc()
    ohlcv.columns = ["open", "high", "low", "close"]
    ohlcv["volume"] = df["mid"].resample(rule).count()
    ohlcv = ohlcv.dropna(subset=["close"])
    ohlcv["symbol"] = df["sym"].iloc[0] if "sym" in df.columns and len(df) else ""
    return ohlcv.reset_index()


def read_parquet_file(path: Path) -> pd.DataFrame:
    return pd.read_parquet(path)


def list_zip_parquet_files(zip_path: Path, symbol: str) -> list[str]:
    pattern = re.compile(rf"^{re.escape(symbol)}_\d{{4}}_\d{{2}}_\d{{2}}\.parquet$")
    with zipfile.ZipFile(zip_path, "r") as zf:
        return sorted(name for name in zf.namelist() if pattern.match(Path(name).name))


def extract_symbol_from_zip(
    zip_path: Path,
    symbol: str,
    output_dir: Path,
    overwrite: bool = False,
) -> list[Path]:
    """Extract daily parquet files for one symbol from the training zip."""
    output_dir.mkdir(parents=True, exist_ok=True)
    extracted: list[Path] = []
    with zipfile.ZipFile(zip_path, "r") as zf:
        for name in list_zip_parquet_files(zip_path, symbol):
            dest = output_dir / Path(name).name
            if dest.exists() and not overwrite:
                extracted.append(dest)
                continue
            with zf.open(name) as src, dest.open("wb") as dst:
                dst.write(src.read())
            extracted.append(dest)
    return extracted


def aggregate_ohlc_to_m15(bars: pd.DataFrame, interval_minutes: int = 15) -> pd.DataFrame:
    """Resample finer OHLCV bars (e.g. M1) up to `interval_minutes` OHLCV bars.

    Expects columns: time (datetime), open, high, low, close, volume.
    """
    df = bars.copy()
    df["time"] = pd.to_datetime(df["time"], utc=True)
    df = df.set_index("time").sort_index()
    rule = f"{interval_minutes}min"
    out = pd.DataFrame(
        {
            "open": df["open"].resample(rule).first(),
            "high": df["high"].resample(rule).max(),
            "low": df["low"].resample(rule).min(),
            "close": df["close"].resample(rule).last(),
            "volume": df.get("volume", pd.Series(0, index=df.index)).resample(rule).sum(),
        }
    ).dropna(subset=["close"])
    return out.reset_index()


def m15_history_path(history_dir: Path, symbol: str) -> Path:
    return history_dir / f"{symbol}_m15.parquet"


def write_m15_history(history_dir: Path, symbol: str, bars: pd.DataFrame) -> Path:
    """Persist M15 OHLCV bars (cols: time, open, high, low, close, volume)."""
    history_dir.mkdir(parents=True, exist_ok=True)
    cols = ["time", "open", "high", "low", "close", "volume"]
    out = bars[[c for c in cols if c in bars.columns]].copy()
    out["time"] = pd.to_datetime(out["time"], utc=True)
    out = out.dropna(subset=["close"]).drop_duplicates(subset=["time"]).sort_values("time")
    path = m15_history_path(history_dir, symbol)
    out.to_parquet(path, index=False)
    return path


def load_m15_history(
    history_dir: Path,
    symbol: str,
    with_features: bool = True,
    defaults: dict | None = None,
) -> pd.DataFrame:
    """Load a pre-aggregated M15 OHLCV parquet written by the import scripts."""
    path = m15_history_path(history_dir, symbol)
    if not path.exists():
        raise FileNotFoundError(f"No M15 history for {symbol} at {path}")
    bars = pd.read_parquet(path)
    bars["time"] = pd.to_datetime(bars["time"], utc=True)
    bars = bars.sort_values("time").reset_index(drop=True)
    bars["symbol"] = symbol
    if with_features:
        cfg = defaults or {}
        bars = add_features(
            bars,
            vol_window=cfg.get("vol_window", 20),
            atr_period=cfg.get("atr_period", 14),
            ema_short=cfg.get("ema_short", 12),
            ema_long=cfg.get("ema_long", 26),
        )
    return bars


def load_symbol_bars(
    data_dir: Path,
    symbol: str,
    interval_minutes: int = 15,
    with_features: bool = True,
    defaults: dict | None = None,
) -> pd.DataFrame:
    """Load all daily parquet files for a symbol and return featured OHLCV bars."""
    pattern = f"{symbol}_*.parquet"
    files = sorted(data_dir.glob(pattern))
    if not files:
        raise FileNotFoundError(f"No parquet files for {symbol} in {data_dir}")

    frames = [read_parquet_file(f) for f in files]
    ticks = pd.concat(frames, ignore_index=True)
    bars = aggregate_to_ohlcv(ticks, interval_minutes=interval_minutes)
    bars["symbol"] = symbol

    if with_features:
        cfg = defaults or {}
        bars = add_features(
            bars,
            vol_window=cfg.get("vol_window", 20),
            atr_period=cfg.get("atr_period", 14),
            ema_short=cfg.get("ema_short", 12),
            ema_long=cfg.get("ema_long", 26),
        )
    return bars


def extract_all_symbols(
    zip_path: Path,
    symbols: list[str],
    output_dir: Path,
    overwrite: bool = False,
) -> dict[str, list[Path]]:
    results: dict[str, list[Path]] = {}
    for symbol in symbols:
        results[symbol] = extract_symbol_from_zip(zip_path, symbol, output_dir, overwrite=overwrite)
    return results


def build_bars_cache(
    data_dir: Path,
    symbols: list[str],
    cache_dir: Path,
    interval_minutes: int = 15,
    defaults: dict | None = None,
) -> dict[str, pd.DataFrame]:
    """Build and cache 15m bar CSVs per symbol."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    result: dict[str, pd.DataFrame] = {}
    for symbol in symbols:
        bars = load_symbol_bars(data_dir, symbol, interval_minutes, True, defaults)
        cache_path = cache_dir / f"{symbol}_15m.csv"
        bars.to_csv(cache_path, index=False)
        result[symbol] = bars
    return result
