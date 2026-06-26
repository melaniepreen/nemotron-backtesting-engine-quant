#!/usr/bin/env python3
"""Smoke test — run before scripts/run_live.py to verify every layer works.

No Anthropic API calls are made (saves tokens). MT5 is checked but failure is
non-fatal (warns instead of errors). Each section is independent.

Usage (PowerShell):
    $env:PYTHONUTF8=1; python scripts/smoke_test.py
    $env:PYTHONUTF8=1; python scripts/smoke_test.py --section mcpt
"""

from __future__ import annotations

import argparse
import sys
import traceback
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import os
os.environ.setdefault("LOGFIRE_IGNORE_NO_CONFIG", "1")

PASS = "[PASS]"
FAIL = "[FAIL]"
WARN = "[WARN]"


def _bar(n: int = 60) -> str:
    return "-" * n


results: list[tuple[str, str, str]] = []


def run_section(name: str, fn) -> bool:
    print(f"\n{_bar()}")
    print(f"  {name}")
    print(_bar())
    try:
        fn()
        results.append((name, "PASS", ""))
        print(f"\n{PASS}  PASS")
        return True
    except AssertionError as exc:
        results.append((name, "FAIL", str(exc)))
        print(f"\n{FAIL}  FAIL: {exc}")
        return False
    except Exception as exc:
        results.append((name, "ERROR", str(exc)))
        print(f"\n{FAIL}  ERROR: {exc}")
        print(traceback.format_exc())
        return False


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_bars(n: int = 60, start: float = 1.1000, drift: float = 0.0001):
    import numpy as np
    import pandas as pd

    rng = np.random.default_rng(42)
    closes = start + drift * np.arange(n) + rng.normal(0, 0.0005, n).cumsum()
    closes = np.maximum(closes, 0.0001)
    highs = closes + rng.uniform(0, 0.001, n)
    lows = closes - rng.uniform(0, 0.001, n)
    opens = closes + rng.normal(0, 0.0002, n)
    vol = rng.integers(100, 1000, n).astype(float)
    times = pd.date_range("2026-06-01", periods=n, freq="15min", tz="UTC")
    return pd.DataFrame(
        {"time": times, "open": opens, "high": highs, "low": lows, "close": closes, "tick_volume": vol}
    )


def _load_settings():
    from quanthack.config import Settings
    return Settings.load()


# ---------------------------------------------------------------------------
# Section 1 — Config & instruments
# ---------------------------------------------------------------------------

def test_config():
    s = _load_settings()
    assert s.fx_pairs, "fx_pairs is empty — check config/instruments.yaml"
    assert s.rr_ratio > 0
    assert s.max_leverage > 0
    assert s.default_lot > 0
    print(f"  FX:     {s.fx_pairs}")
    print(f"  Metals: {s.metals}")
    print(f"  Crypto: {s.crypto}")
    print(f"  default_lot={s.default_lot}  rr_ratio={s.rr_ratio}  live={s.live_trading}")
    print(f"  validated symbols: {list(s.params.get('validated', {}).keys()) or 'NONE (run run_validation.py)'}")


# ---------------------------------------------------------------------------
# Section 2 — Feature engineering
# ---------------------------------------------------------------------------

def test_features():
    from quanthack.data.features import add_features, vol_percentile_threshold

    df = _make_bars(60)
    out = add_features(df)
    for col in ("rolling_vol", "trend_slope", "atr"):
        assert col in out.columns, f"Missing feature column: {col}"
    last = out.iloc[-1]
    assert last["rolling_vol"] > 0
    assert last["atr"] > 0
    print(f"  rolling_vol={last['rolling_vol']:.6f}  atr={last['atr']:.6f}")


# ---------------------------------------------------------------------------
# Section 3 — EMA expert
# ---------------------------------------------------------------------------

def test_ema_expert():
    from quanthack.agents.stable_expert import EMAExpert, ema_forecast
    from quanthack.data.features import add_features

    prices = [1.1 + i * 0.0001 for i in range(30)]
    assert ema_forecast(prices, 0.2) is not None
    assert ema_forecast([1.0], 0.2) is None

    s = _load_settings()
    expert = EMAExpert(s)
    df = add_features(_make_bars(60))
    result = expert.decide("EURUSD", df, round_num=2, size=s.default_lot)
    assert result is not None, "EMA expert should produce a signal with 60 bars"
    assert result.side in ("buy", "sell")
    assert result.size > 0
    assert result.stop_loss > 0
    print(f"  EURUSD → {result.side} size={result.size} model={result.model_used}")


# ---------------------------------------------------------------------------
# Section 4 — MCPT validation engine
# ---------------------------------------------------------------------------

def test_mcpt():
    import numpy as np
    from quanthack.backtest import mcpt

    # Trending series: EMA rule should behave consistently; engine must run.
    rng = np.random.default_rng(0)
    close = 100 + np.cumsum(rng.normal(0, 0.5, 600)) + np.linspace(0, 20, 600)

    # Primitives
    e = mcpt.ema(close, 0.1)
    assert len(e) == len(close)
    rets = mcpt.strategy_returns(close, 0.1, cost=0.0)
    assert len(rets) == len(close) - 1
    pf = mcpt.profit_factor(rets)
    assert pf >= 0

    # Permutation preserves length + first price, changes ordering
    perm = mcpt.permute_close(close, rng)
    assert len(perm) == len(close)
    assert abs(perm[0] - close[0]) < 1e-9

    # Optimisation returns a lambda from the grid
    lam, best_pf = mcpt.optimise(close)
    assert lam in mcpt.LAM_GRID

    # Small in-sample MCPT (few perms to keep it fast)
    res = mcpt.insample_mcpt(close, n_perm=30)
    assert 0.0 < res.p_value <= 1.0
    print(f"  IS optimise: lam={lam} pf={best_pf:.3f}")
    print(f"  IS MCPT (30 perms): real_pf={res.real_pf:.3f} p={res.p_value:.3f}")

    # Walk-forward on a longer series
    close2 = 100 + np.cumsum(rng.normal(0, 0.5, 1200))
    wf = mcpt.walk_forward(close2, train=400, step=100)
    assert wf.num_steps > 0
    print(f"  Walk-forward: steps={wf.num_steps} pf={wf.profit_factor:.3f} sharpe={wf.sharpe:.3f}")

    # Full validate_symbol path (insufficient-data branch is acceptable)
    report = mcpt.validate_symbol(close2, "TEST", train=400, step=100, insample_perm=20, wf_perm=10)
    assert isinstance(report.passed, bool)
    print(f"  validate_symbol: passed={report.passed} reason='{report.reason}'")


# ---------------------------------------------------------------------------
# Section 5 — Fixed-fraction sizer
# ---------------------------------------------------------------------------

def test_sizing():
    from quanthack.risk.sizing import FixedFractionSizer, SizingInputs
    from quanthack.schemas import OrderIntent

    s = _load_settings()
    sizer = FixedFractionSizer(s)

    def make_order(entry=1.1000, sl=1.0960):
        return OrderIntent(
            symbol="EURUSD", side="buy", size=s.default_lot,
            stop_loss=sl, take_profit=1.1080, regime="stable",
            model_used="test", round=2, entry_price=entry,
        )

    # Normal trade
    inp = SizingInputs(symbol="EURUSD", rolling_vol=0.0005, entry=1.1000,
                       sl_distance=0.0044, equity=1_000_000, round_high_water=1_000_000)
    d = sizer.decide(make_order(), inp)
    assert d.action == "trade", f"Expected trade, got {d.reason}"
    assert d.size > 0
    print(f"  normal      → {d.action} size={d.size} diag={d.diagnostics}")

    # Tighter stop -> larger size than a wider stop
    tight = sizer.decide(make_order(), SizingInputs("EURUSD", 0.0005, 1.1000, 0.0020, 1_000_000, 1_000_000))
    wide = sizer.decide(make_order(), SizingInputs("EURUSD", 0.0005, 1.1000, 0.0080, 1_000_000, 1_000_000))
    assert tight.size >= wide.size, "Tighter stop should size up vs wider stop"
    print(f"  tight stop size={tight.size}  wide stop size={wide.size}")

    # Storm vol -> stand aside
    storm = sizer.decide(make_order(), SizingInputs("EURUSD", 0.5, 1.1000, 0.0044, 1_000_000, 1_000_000))
    assert storm.action == "heave_to", "Should stand aside in a storm"
    print(f"  storm       → {storm.action} ({storm.reason})")

    # Drawdown budget blown -> stand aside
    dd = sizer.decide(make_order(), SizingInputs("EURUSD", 0.0005, 1.1000, 0.0044, 958_000, 1_000_000))
    assert dd.action == "heave_to", "Should stand aside after blowing DD budget"
    print(f"  DD blown    → {dd.action} ({dd.reason})")


# ---------------------------------------------------------------------------
# Section 6 — Stops & circuit breaker
# ---------------------------------------------------------------------------

def test_risk():
    from quanthack.risk.stops import compute_stop_levels, validate_stop_margin, build_order_intent
    from quanthack.risk.circuit_breaker import CircuitBreaker

    s = _load_settings()
    levels = compute_stop_levels("buy", 1.1000, 0.0010, "EURUSD", s)
    assert levels.stop_loss < 1.1000
    assert levels.sl_distance > 0
    print(f"  SL: entry=1.1000 → sl={levels.stop_loss:.5f} tp={levels.take_profit:.5f} dist={levels.sl_distance:.5f}")

    assert validate_stop_margin(1.1000, 1.0950, 30, 0.30)
    assert not validate_stop_margin(1.0000, 0.9000, 30, 0.30)

    order = build_order_intent("EURUSD", "sell", s.default_lot, 1.1000, 0.0010, "stable", "test", 2, s)
    assert order.stop_loss > 1.1000
    print(f"  sell order: sl={order.stop_loss:.5f} tp={order.take_profit:.5f}")

    cb = CircuitBreaker(s)
    assert not cb.is_active()
    cb.check(s.starting_equity * 0.85)
    assert cb.is_active()
    print(f"  circuit breaker triggers below {cb.min_equity:.0f} — OK")


# ---------------------------------------------------------------------------
# Section 7 — Fallback agent
# ---------------------------------------------------------------------------

def test_fallback():
    from quanthack.agents.fallback import FallbackAgent

    agent = FallbackAgent(symbol="EURCHF", k=20)
    assert agent.decide([1.0] * 5) is None
    order = agent.decide([0.9240 + i * 0.00005 for i in range(25)])
    assert order is not None and order.side in ("buy", "sell")
    print(f"  fallback: EURCHF → {order.side} size={order.size} SL={order.stop_loss:.5f}")


# ---------------------------------------------------------------------------
# Section 8 — Round-end summary (no API call)
# ---------------------------------------------------------------------------

def test_round_end():
    from quanthack.feedback.round_end import _local_summary, _win_loss

    trades = [
        {"symbol": "EURUSD", "success": True, "profit": 15.0},
        {"symbol": "EURUSD", "success": True, "profit": -8.0},
        {"symbol": "BTCUSD", "success": True, "profit": 80.0},
    ]
    wins, losses, net = _win_loss(trades)
    assert wins == 2 and losses == 1
    assert abs(net - 87.0) < 1e-9
    summary = _local_summary(trades, round_num=2)
    assert summary["round"] == 2 and summary["net_profit"] == 87.0
    print(f"  local summary: {summary}")


def test_daily_report_fallback():
    from quanthack.feedback.daily_report import _fallback_daily_report, build_daily_report_kpis

    settings = _load_settings()
    kpis = build_daily_report_kpis(settings, trades=[{"symbol": "BTCUSD", "profit": 10.0}])
    report = _fallback_daily_report(kpis)
    assert report.report_date
    assert report.executive_summary
    assert report.historical_trade_roundup
    assert report.trader_name
    assert len(report.trader_reflections) >= 1
    assert len(report.next_day_actions) >= 1
    assert len(report.crypto_events_watchlist) >= 1
    print(
        f"  daily report fallback: {report.report_date} trader={report.trader_name} "
        f"reflections={len(report.trader_reflections)}"
    )


# ---------------------------------------------------------------------------
# Section 9 — API key presence (warns only)
# ---------------------------------------------------------------------------

def test_api_keys():
    s = _load_settings()
    for name, val in [("ANTHROPIC_API_KEY", s.anthropic_api_key), ("LOGFIRE_TOKEN", s.logfire_token)]:
        print(f"  {PASS if val else WARN} {name}: {'set' if val else 'NOT SET (optional)'}")


# ---------------------------------------------------------------------------
# Section 10 — MT5 connectivity (best-effort)
# ---------------------------------------------------------------------------

def test_mt5():
    try:
        import MetaTrader5 as mt5
    except ImportError:
        print(f"  {WARN} MetaTrader5 package not installed")
        return

    s = _load_settings()
    if not mt5.initialize(path=s.mt5_path):
        code, msg = mt5.last_error()
        print(f"  {WARN} MT5 initialize failed: {code} {msg} — is MT5 running and logged in?")
        return
    info = mt5.account_info()
    if info is None:
        print(f"  {WARN} MT5 connected but account_info() is None")
        mt5.shutdown()
        return
    print(f"  {PASS} MT5: login={info.login} server={info.server} equity={info.equity:.2f}")
    all_symbols = {x.name for x in (mt5.symbols_get() or [])}
    for sym in s.fx_pairs + s.metals + s.crypto:
        found = sym in all_symbols or any(n.startswith(sym) for n in all_symbols)
        print(f"  {PASS if found else WARN} {sym}: {'found' if found else 'NOT FOUND in Market Watch'}")
    mt5.shutdown()


SECTIONS = {
    "config":   ("1. Config & instruments",        test_config),
    "features": ("2. Feature engineering",         test_features),
    "ema":      ("3. EMA expert",                  test_ema_expert),
    "mcpt":     ("4. MCPT validation engine",      test_mcpt),
    "sizing":   ("5. Fixed-fraction sizer",        test_sizing),
    "risk":     ("6. Stops & circuit breaker",     test_risk),
    "fallback": ("7. Fallback agent",              test_fallback),
    "roundend": ("8. Round-end summary",           test_round_end),
    "daily":    ("8b. Daily report fallback",      test_daily_report_fallback),
    "apikeys":  ("9. API key presence",            test_api_keys),
    "mt5":      ("10. MT5 connectivity",           test_mt5),
}


def main() -> None:
    parser = argparse.ArgumentParser(description="Smoke test the trading pipeline")
    parser.add_argument("--section", choices=list(SECTIONS.keys()), help="Run one section only")
    args = parser.parse_args()

    if args.section:
        label, fn = SECTIONS[args.section]
        run_section(label, fn)
    else:
        for _, (label, fn) in SECTIONS.items():
            run_section(label, fn)

    print(f"\n{'=' * 60}")
    print("  SUMMARY")
    print("=" * 60)
    passed = sum(1 for _, st, _ in results if st == "PASS")
    failed = sum(1 for _, st, _ in results if st in ("FAIL", "ERROR"))
    for name, status, detail in results:
        print(f"  {PASS if status == 'PASS' else FAIL}  {name}")
        if detail and status != "PASS":
            print(f"       {detail[:120]}")

    print(f"\n  {passed}/{len(results)} sections passed")
    if failed:
        print(f"\n  {FAIL} {failed} section(s) failed — fix before running run_live.py")
        sys.exit(1)
    print(f"\n  {PASS} All clear — safe to run: python scripts/run_live.py")


if __name__ == "__main__":
    main()
