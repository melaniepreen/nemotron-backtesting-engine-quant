"""Application configuration loaded from environment and YAML files."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv

ROOT_DIR = Path(__file__).resolve().parents[2]
CONFIG_DIR = ROOT_DIR / "config"


def _env_bool(name: str, default: bool = False) -> bool:
    val = os.getenv(name, str(default)).lower()
    return val in ("1", "true", "yes", "on")


def _env_float(name: str, default: float) -> float:
    return float(os.getenv(name, str(default)))


def _env_int(name: str, default: int) -> int:
    return int(os.getenv(name, str(default)))


@dataclass
class Settings:
    root_dir: Path = ROOT_DIR
    mt5_path: str = "C:/Program Files/MetaTrader 5/terminal64.exe"
    mt5_login: int | None = None
    mt5_password: str | None = None
    mt5_server: str | None = None
    logfire_token: str | None = None
    anthropic_api_key: str | None = None
    nemotron_model: str = "nvidia/nemotron-3-ultra-550b-a55b"
    nemotron_base_url: str | None = None
    nemotron_api_key: str | None = None
    starting_equity: float = 1_000_000.0
    max_drawdown_usd: float = 100_000.0
    default_lot: float = 0.01
    max_leverage: int = 30
    live_trading: bool = False
    competition_round: int = 1
    atr_sl_multiplier: float = 1.5
    max_sl_pct: float = 0.005
    min_sl_pips: float = 10.0
    use_take_profit: bool = True
    rr_ratio: float = 2.0
    data_zip: Path = ROOT_DIR / "pricer-output-2026-05-11_2026-06-10.zip"
    data_dir: Path = ROOT_DIR / "data" / "training"
    fx_pairs: list[str] = field(default_factory=list)
    metals: list[str] = field(default_factory=list)
    crypto: list[str] = field(default_factory=list)
    fallback_symbol: str = "EURUSD"
    defaults: dict[str, Any] = field(default_factory=dict)
    params: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def load(cls, env_file: Path | None = None) -> Settings:
        if env_file is None:
            env_file = ROOT_DIR / ".env"
        load_dotenv(env_file)

        instruments_path = CONFIG_DIR / "instruments.yaml"
        defaults_path = CONFIG_DIR / "defaults.yaml"
        params_path = CONFIG_DIR / "params.json"

        with instruments_path.open(encoding="utf-8") as f:
            instruments = yaml.safe_load(f) or {}
        with defaults_path.open(encoding="utf-8") as f:
            defaults = yaml.safe_load(f) or {}

        params: dict[str, Any] = {}
        if params_path.exists():
            with params_path.open(encoding="utf-8") as f:
                params = json.load(f)

        login_raw = os.getenv("MT5_LOGIN")
        return cls(
            mt5_path=os.getenv("MT5_PATH", "C:/Program Files/MetaTrader 5/terminal64.exe"),
            mt5_login=int(login_raw) if login_raw else None,
            mt5_password=os.getenv("MT5_PASSWORD"),
            mt5_server=os.getenv("MT5_SERVER"),
            logfire_token=os.getenv("LOGFIRE_TOKEN") or None,
            anthropic_api_key=os.getenv("ANTHROPIC_API_KEY") or None,
            nemotron_model=os.getenv("NEMOTRON_MODEL", "nvidia/nemotron-3-ultra-550b-a55b"),
            nemotron_base_url=os.getenv("NEMOTRON_BASE_URL") or None,
            nemotron_api_key=os.getenv("NEMOTRON_API_KEY") or None,
            starting_equity=_env_float("STARTING_EQUITY", 1_000_000),
            max_drawdown_usd=_env_float("MAX_DRAWDOWN_USD", 100_000),
            default_lot=_env_float("DEFAULT_LOT", 0.01),
            max_leverage=_env_int("MAX_LEVERAGE", 30),
            live_trading=_env_bool("LIVE_TRADING", False),
            competition_round=_env_int("COMPETITION_ROUND", 1),
            atr_sl_multiplier=_env_float("ATR_SL_MULTIPLIER", 1.5),
            max_sl_pct=_env_float("MAX_SL_PCT", 0.005),
            min_sl_pips=_env_float("MIN_SL_PIPS", 10),
            use_take_profit=_env_bool("USE_TAKE_PROFIT", True),
            rr_ratio=_env_float("RR_RATIO", 2.0),
            data_zip=ROOT_DIR / os.getenv("DATA_ZIP", "pricer-output-2026-05-11_2026-06-10.zip"),
            data_dir=ROOT_DIR / os.getenv("DATA_DIR", "data/training"),
            fx_pairs=instruments.get("fx_pairs", []),
            metals=instruments.get("metals", []),
            crypto=instruments.get("crypto", []),
            fallback_symbol=instruments.get("fallback_symbol", "EURUSD"),
            defaults=defaults,
            params=params,
        )


def configure_logfire(settings: Settings) -> None:
    """Configure Logfire if token is available."""
    try:
        import logfire
    except ImportError:
        return

    if settings.logfire_token:
        logfire.configure(token=settings.logfire_token)
    else:
        logfire.configure(send_to_logfire=False)
    logfire.instrument_pydantic()
