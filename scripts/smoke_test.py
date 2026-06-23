#!/usr/bin/env python3
"""Smoke test — run before scripts/run_live.py to verify every layer works.

No Nemotron API or Anthropic API calls are made (saves tokens).
MT5 is checked but failure is non-fatal (warns instead of errors).
Each section is independent; failures show exactly which layer broke.

Usage (PowerShell):
    $env:PYTHONUTF8=1; python scripts/smoke_test.py
    $env:PYTHONUTF8=1; python scripts/smoke_test.py --section sizing

Usage (CMD / bash):
    set PYTHONUTF8=1 && python scripts/smoke_test.py
"""

from __future__ import annotations

import argparse
import sys
import traceback
from pathlib import Path

# Force UTF-8 on Windows PowerShell terminals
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
SKIP = "[SKIP]"


def _bar(n: int = 60) -> str:
    return "-" * n


results: list[tuple[str, str, str]] = []  # (section, status, detail)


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
        detail = str(exc)
        results.append((name, "FAIL", detail))
        print(f"\n{FAIL}  FAIL: {detail}")
        return False
    except Exception as exc:
        detail = traceback.format_exc()
        results.append((name, "ERROR", str(exc)))
        print(f"\n{FAIL}  ERROR: {exc}")
        print(detail)
        return False


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_bars(n: int = 60, start: float = 1.1000, drift: float = 0.0001) -> "pd.DataFrame":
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
# Section 1 — Config & environment
# ---------------------------------------------------------------------------

def test_config():
    from quanthack.config import Settings

    s = Settings.load()
    assert s.fx_pairs, "fx_pairs is empty — check config/instruments.yaml"
    assert s.metals, "metals list is empty"
    assert s.crypto, "crypto list is empty"
    assert len(s.fx_pairs) == 8, f"Expected 8 FX pairs, got {len(s.fx_pairs)}: {s.fx_pairs}"
    assert len(s.metals) == 2, f"Expected 2 metals, got {len(s.metals)}: {s.metals}"
    assert len(s.crypto) == 5, f"Expected 5 crypto, got {len(s.crypto)}: {s.crypto}"
    assert s.params, "params.json is empty — has run_backtest.py been run?"
    assert "vol_thresholds" in s.params, "vol_thresholds missing from params.json"
    assert s.rr_ratio > 0
    assert s.max_leverage > 0
    assert s.default_lot > 0
    print(f"  FX:     {s.fx_pairs}")
    print(f"  Metals: {s.metals}")
    print(f"  Crypto: {s.crypto}")
    print(f"  default_lot={s.default_lot}  rr_ratio={s.rr_ratio}  live={s.live_trading}")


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
    assert last["rolling_vol"] > 0, "rolling_vol should be positive"
    assert last["atr"] > 0, "atr should be positive"
    threshold = vol_percentile_threshold(out["rolling_vol"], 70)
    assert threshold >= 0, "vol threshold must be non-negative"
    print(f"  rolling_vol={last['rolling_vol']:.6f}  atr={last['atr']:.6f}  threshold_70={threshold:.6f}")


# ---------------------------------------------------------------------------
# Section 3 — Stage 0 — Regime classifier (percentile, no Nemotron API)
# ---------------------------------------------------------------------------

def test_regime_percentile():
    from quanthack.agents.regime import PercentileRegimeClassifier
    from quanthack.schemas import RegimeFeatures

    s = _load_settings()
    clf = PercentileRegimeClassifier(s)

    feats_stable = RegimeFeatures(instrument="EURUSD", rolling_vol=0.0001, trend_slope=0.0001, atr=0.0005)
    feats_volatile = RegimeFeatures(instrument="EURUSD", rolling_vol=0.005, trend_slope=0.001, atr=0.003)
    dec_stable = clf.classify(feats_stable)
    dec_volatile = clf.classify(feats_volatile)

    assert dec_stable.regime == "stable", f"Expected stable, got {dec_stable.regime}"
    assert dec_volatile.regime == "volatile", f"Expected volatile, got {dec_volatile.regime}"
    assert 0 <= dec_stable.confidence <= 1
    assert 0 <= dec_volatile.confidence <= 1
    print(f"  stable  → {dec_stable.regime} (conf={dec_stable.confidence:.2f})")
    print(f"  volatile→ {dec_volatile.regime} (conf={dec_volatile.confidence:.2f})")


def test_regime_nemotron_config():
    """Check Nemotron settings are present; skip actual API call (costs tokens)."""
    s = _load_settings()
    has_url = bool(s.nemotron_base_url)
    has_key = bool(s.nemotron_api_key)
    has_model = bool(s.nemotron_model)
    if not has_url:
        print(f"  {WARN}  NEMOTRON_BASE_URL not set — will use percentile fallback")
    if not has_key:
        print(f"  {WARN}  NEMOTRON_API_KEY not set — will use percentile fallback")
    assert has_model, "NEMOTRON_MODEL is empty"
    print(f"  model={s.nemotron_model}  url={'set' if has_url else 'MISSING'}  key={'set' if has_key else 'MISSING'}")


# ---------------------------------------------------------------------------
# Section 4 — Stage 1 — Volatile Expert
# ---------------------------------------------------------------------------

def test_volatile_expert():
    from quanthack.agents.volatile_expert import VolatileExpert

    s = _load_settings()
    expert = VolatileExpert(s)
    df = _make_bars(60)

    from quanthack.data.features import add_features
    df = add_features(df)

    result = expert.decide("BTCUSD", df, round_num=1, size=s.default_lot)
    # Majority of synthetic bars are trending; signal should fire
    if result is None:
        print("  no signal on synthetic data (signal below threshold) — not a failure")
    else:
        assert result.side in ("buy", "sell")
        assert result.size > 0
        assert result.stop_loss > 0
        window = expert.window_for("BTCUSD")
        print(f"  BTCUSD → {result.side} size={result.size} model={result.model_used} window={window}")


# ---------------------------------------------------------------------------
# Section 5 — Stage 2 — Stable Expert
# ---------------------------------------------------------------------------

def test_stable_expert():
    from quanthack.agents.stable_expert import StableExpert, sma_forecast, wma_forecast, ema_forecast

    prices = [1.1 + i * 0.0001 for i in range(30)]
    assert sma_forecast(prices, 10) is not None
    assert wma_forecast(prices, 10) is not None
    assert ema_forecast(prices, 0.2) is not None

    s = _load_settings()
    expert = StableExpert(s)
    df = _make_bars(60)

    from quanthack.data.features import add_features
    df = add_features(df)

    result = expert.decide("EURUSD", df, round_num=1, size=s.default_lot)
    assert result is not None, "StableExpert should always produce a signal with 60 bars"
    assert result.side in ("buy", "sell")
    assert result.size > 0
    print(f"  SMA/WMA/EMA funcs: OK")
    print(f"  EURUSD → {result.side} size={result.size} model={result.model_used}")


# ---------------------------------------------------------------------------
# Section 6 — Stage 1.5 — Sizing/Risk Node (Kelly + reefing + heave-to)
# ---------------------------------------------------------------------------

def test_sizing_node():
    from quanthack.risk.sizing import SizingRiskNode, SizingInputs
    from quanthack.schemas import OrderIntent

    s = _load_settings()
    node = SizingRiskNode(s)

    def make_order(regime="stable", entry=1.1000, sl=1.0950, tp=1.1100):
        return OrderIntent(
            symbol="EURUSD", side="buy", size=s.default_lot,
            stop_loss=sl, take_profit=tp, regime=regime,
            model_used="test", round=2, entry_price=entry,
        )

    # Normal stable signal — should produce a trade
    inp_normal = SizingInputs(
        symbol="EURUSD", regime="stable", confidence=0.75,
        rolling_vol=0.0005, entry=1.1000, sl_distance=0.0050,
        equity=1_000_000, round_high_water=1_000_000,
    )
    d = node.decide(make_order(), inp_normal)
    assert d.action == "trade", f"Expected trade, got heave_to: {d.reason}"
    assert d.size > 0
    print(f"  normal stable  → {d.action} size={d.size} kelly={d.kelly_fraction:.4f} diag={d.diagnostics}")

    # Storm: vol 10× the stable target — should heave-to
    inp_storm = SizingInputs(
        symbol="BTCUSD", regime="volatile", confidence=0.9,
        rolling_vol=0.05, entry=60000, sl_distance=500,
        equity=1_000_000, round_high_water=1_000_000,
    )
    d_storm = node.decide(make_order("volatile", 60000, 59500, 61000), inp_storm)
    assert d_storm.action == "heave_to", f"Should heave-to on storm vol, got {d_storm.action}"
    print(f"  storm volatile → {d_storm.action} reason='{d_storm.reason}'")

    # Low confidence — boundary whipsaw protection
    inp_low_conf = SizingInputs(
        symbol="EURUSD", regime="stable", confidence=0.50,
        rolling_vol=0.0004, entry=1.1000, sl_distance=0.0040,
        equity=1_000_000, round_high_water=1_000_000,
    )
    d_low = node.decide(make_order(), inp_low_conf)
    assert d_low.action == "heave_to", f"Should heave-to on low confidence, got {d_low.action}"
    print(f"  low confidence → {d_low.action} reason='{d_low.reason}'")

    # Per-round drawdown budget exhausted
    inp_dd = SizingInputs(
        symbol="EURUSD", regime="stable", confidence=0.8,
        rolling_vol=0.0005, entry=1.1000, sl_distance=0.0040,
        equity=958_000, round_high_water=1_000_000,  # 4.2% drawdown > 4% budget
    )
    d_dd = node.decide(make_order(), inp_dd)
    assert d_dd.action == "heave_to", f"Should heave-to on blown DD budget, got {d_dd.action}"
    print(f"  round DD blown → {d_dd.action} reason='{d_dd.reason}'")


# ---------------------------------------------------------------------------
# Section 7 — Risk: stops, margin checks, circuit breaker
# ---------------------------------------------------------------------------

def test_risk():
    from quanthack.risk.stops import compute_stop_levels, validate_stop_margin, build_order_intent
    from quanthack.risk.circuit_breaker import CircuitBreaker

    s = _load_settings()

    # Stop levels
    levels = compute_stop_levels("buy", 1.1000, 0.0010, "EURUSD", s)
    assert levels.stop_loss < 1.1000, "Buy SL must be below entry"
    assert levels.sl_distance > 0
    print(f"  SL: entry=1.1000 → sl={levels.stop_loss:.5f}  tp={levels.take_profit:.5f}  dist={levels.sl_distance:.5f}")

    # Margin check
    assert validate_stop_margin(1.1000, 1.0950, 30, 0.30), "Sane SL should pass margin check"
    assert not validate_stop_margin(1.0000, 0.9000, 30, 0.30), "Wide SL should fail margin check"
    print(f"  margin check: sane=OK  wide=REJECTED")

    # Build full order
    order = build_order_intent("EURUSD", "sell", s.default_lot, 1.1000, 0.0010, "stable", "test", 2, s)
    assert order.stop_loss > 1.1000, "Sell SL must be above entry"
    print(f"  sell order: sl={order.stop_loss:.5f}  tp={order.take_profit:.5f}")

    # Circuit breaker
    cb = CircuitBreaker(s)
    assert not cb.is_active()
    cb.check(s.starting_equity * 0.85)  # below threshold
    assert cb.is_active(), "Circuit breaker should trigger at >10% drawdown"
    print(f"  circuit breaker: triggers at equity below {cb.min_equity:.0f} — OK")


# ---------------------------------------------------------------------------
# Section 8 — Round-end feedback: edge stats and edge ranking
# ---------------------------------------------------------------------------

def test_round_end():
    from quanthack.feedback.round_end import compute_edge_stats, find_edge, _local_summary

    trades = [
        {"symbol": "EURUSD", "profit": 15.0, "order_intent": {"regime": "stable"}},
        {"symbol": "EURUSD", "profit": -8.0, "order_intent": {"regime": "stable"}},
        {"symbol": "EURUSD", "profit": 20.0, "order_intent": {"regime": "stable"}},
        {"symbol": "BTCUSD", "profit": 80.0, "order_intent": {"regime": "volatile"}},
        {"symbol": "BTCUSD", "profit": -30.0, "order_intent": {"regime": "volatile"}},
        {"symbol": "XRPUSD", "profit": -5.0, "order_intent": {"regime": "volatile"}},
    ]

    edge_stats = compute_edge_stats(trades)
    assert "EURUSD" in edge_stats
    assert "BTCUSD" in edge_stats
    eu_stable = edge_stats["EURUSD"]["stable"]
    assert eu_stable["samples"] == 3
    assert eu_stable["wins"] == 2
    p_shrunk = eu_stable["win_prob_shrunk"]
    assert 0 < p_shrunk < 1, "Shrunk win prob must be in (0,1)"
    assert p_shrunk < 2/3, "Shrinkage should pull win prob toward 0.5"
    print(f"  EURUSD/stable: wins={eu_stable['wins']} losses={eu_stable['losses']} p_shrunk={p_shrunk:.4f}")

    ranked = find_edge(edge_stats, payoff_ratio=2.0)
    assert len(ranked) > 0
    assert ranked[0]["kelly_edge"] >= ranked[-1]["kelly_edge"], "Should be sorted descending"
    ranking_str = ["{}/{} k={:.3f}".format(r["symbol"], r["regime"], r["kelly_edge"]) for r in ranked]
    print(f"  Edge ranking: {ranking_str}")

    # Local summary fallback (no API key needed)
    summary = _local_summary(trades, round_num=2)
    assert summary["round"] == 2
    print(f"  local_summary: round={summary['round']} wins={summary['win_loss_by_regime']}")


# ---------------------------------------------------------------------------
# Section 9 — Fallback Agent
# ---------------------------------------------------------------------------

def test_fallback():
    from quanthack.agents.fallback import FallbackAgent

    agent = FallbackAgent(symbol="EURCHF", k=20)
    prices_short = [1.0] * 5  # not enough bars
    assert agent.decide(prices_short) is None, "Should return None with < k prices"

    prices = [0.9240 + i * 0.00005 for i in range(25)]
    order = agent.decide(prices)
    assert order is not None
    assert order.symbol == "EURCHF"
    assert order.size == 0.01
    assert order.side in ("buy", "sell")
    print(f"  fallback: EURCHF → {order.side} size={order.size} SL={order.stop_loss:.5f}")


# ---------------------------------------------------------------------------
# Section 10 — Config: API key presence (warns only, doesn't fail)
# ---------------------------------------------------------------------------

def test_api_keys():
    s = _load_settings()

    checks = [
        ("ANTHROPIC_API_KEY", s.anthropic_api_key),
        ("NEMOTRON_BASE_URL", s.nemotron_base_url),
        ("NEMOTRON_API_KEY", s.nemotron_api_key),
        ("LOGFIRE_TOKEN", s.logfire_token),
    ]
    missing = []
    for name, val in checks:
        if val:
            print(f"  {PASS} {name}: set")
        else:
            print(f"  {WARN} {name}: NOT SET (optional feature degraded)")
            missing.append(name)

    if missing:
        print(f"\n  Missing (non-fatal): {missing}")
        print("  These degrade: round-end Claude report, Nemotron regime, Logfire traces.")
    # Not an assertion failure — all optional, system has fallbacks


# ---------------------------------------------------------------------------
# Section 11 — MT5 connectivity check (best-effort)
# ---------------------------------------------------------------------------

def test_mt5():
    try:
        import MetaTrader5 as mt5
    except ImportError:
        print(f"  {WARN} MetaTrader5 package not installed (pip install MetaTrader5)")
        return

    s = _load_settings()
    ok = mt5.initialize(path=s.mt5_path)
    if not ok:
        code, msg = mt5.last_error()
        print(f"  {WARN} MT5 initialize failed: {code} {msg}")
        print("  Is MetaTrader 5 running and logged in?")
        return

    info = mt5.account_info()
    if info is None:
        print(f"  {WARN} MT5 connected but account_info() returned None — is the account logged in?")
        mt5.shutdown()
        return

    print(f"  {PASS} MT5 connected: login={info.login} server={info.server}")
    print(f"  equity={info.equity:.2f}  balance={info.balance:.2f}")

    # Check each in-scope symbol is available
    all_symbols = {s_.name for s_ in (mt5.symbols_get() or [])}
    for sym in s.fx_pairs + s.metals + s.crypto:
        found = sym in all_symbols or any(n.startswith(sym) for n in all_symbols)
        status = PASS if found else WARN
        if not found:
            print(f"  {status} {sym}: NOT FOUND in Market Watch — add it before trading")
        else:
            print(f"  {PASS} {sym}: found")

    mt5.shutdown()


# ---------------------------------------------------------------------------
# Main runner
# ---------------------------------------------------------------------------

SECTIONS = {
    "config":    ("1. Config & instruments",          test_config),
    "features":  ("2. Feature engineering",           test_features),
    "regime":    ("3. Stage 0 — Regime (percentile)", test_regime_percentile),
    "nemotron":  ("3b. Nemotron config check",        test_regime_nemotron_config),
    "volatile":  ("4. Stage 1 — Volatile Expert",     test_volatile_expert),
    "stable":    ("5. Stage 2 — Stable Expert",       test_stable_expert),
    "sizing":    ("6. Stage 1.5 — Sizing/Risk Node",  test_sizing_node),
    "risk":      ("7. Stops & Circuit Breaker",       test_risk),
    "roundend":  ("8. Round-end edge stats",          test_round_end),
    "fallback":  ("9. Fallback Agent",                test_fallback),
    "apikeys":   ("10. API key presence",             test_api_keys),
    "mt5":       ("11. MT5 connectivity (best-effort)",test_mt5),
}


def main() -> None:
    parser = argparse.ArgumentParser(description="Smoke test the trading pipeline")
    parser.add_argument("--section", choices=list(SECTIONS.keys()), help="Run one section only")
    args = parser.parse_args()

    if args.section:
        label, fn = SECTIONS[args.section]
        run_section(label, fn)
    else:
        for key, (label, fn) in SECTIONS.items():
            run_section(label, fn)

    print(f"\n{'=' * 60}")
    print("  SUMMARY")
    print("=" * 60)
    passed = sum(1 for _, s, _ in results if s == "PASS")
    failed = sum(1 for _, s, _ in results if s in ("FAIL", "ERROR"))
    for name, status, detail in results:
        icon = PASS if status == "PASS" else FAIL
        print(f"  {icon}  {name}")
        if detail and status not in ("PASS",):
            print(f"       {detail[:120]}")

    print(f"\n  {passed}/{len(results)} sections passed")
    if failed:
        print(f"\n  {FAIL} {failed} section(s) failed — fix before running run_live.py")
        sys.exit(1)
    else:
        print(f"\n  {PASS} All clear — safe to run: python scripts/run_live.py")


if __name__ == "__main__":
    main()
