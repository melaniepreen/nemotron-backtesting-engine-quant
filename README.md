# Quanthack Trading System

**Competition:** Quanthack AI Trading Competition — 4-day horizon, 15-min cycles, 15 instruments (8 FX, 2 metals, 5 crypto), $1 M demo equity on MetaTrader 5.

**Scoring:** `Final Score = 70% × Return Rank + 15% × Drawdown Rank + 10% × Sharpe Rank + 5% × Risk Discipline`

---

## 1. Architecture Overview

```
MT5 historical bars (250 × 15-min per symbol)
                │
                ▼
     ┌──────────────────────┐
     │  Validated-Edge Gate │  ◄── config/params.json → "validated" key
     │  skip if not proven  │      (written by run_pnl_backtest.py)
     └──────────┬───────────┘
                │ proven symbols only
                ▼
     ┌──────────────────────────────────┐
     │  Deterministic Expert Routing    │
     │  (no Nemotron/regime call for    │
     │   validated symbols — rule is    │
     │   fixed by the backtest result)  │
     │                                  │
     │  volatile rule ──► VolatileExpert│  momentum / visibility-graph
     │  stable rule   ──► StableExpert  │  EMA / SMA / WMA
     └──────────────────┬───────────────┘
                        │ directional signal + ATR stops
                        ▼
          ┌─────────────────────────────┐
          │  Stage 1.5 — Sizing/Risk    │
          │  • Kelly (measured edge)    │
          │  • Reefing (vol scaling)    │
          │  • Lee shore (margin check) │
          │  • Heave-to ────────────────┼──► stand aside
          └─────────────┬───────────────┘
                        │ survivable lot size
                        ▼
               OrderIntent (Pydantic)
                        │
                        ▼
           MT5Client.submit_order()
           (filling-mode auto-retry:
            FOK → IOC → RETURN)
                        │
                        ▼
         Logfire trace + trade_log.json
                        │
                 (at round-end / Ctrl+C)
                        ▼
          run_round_end_feedback()
          • Claude claude-sonnet-4-5 report
          • edge_stats (realized win-rate)
          • find_edge() top Kelly combos
          • gnn_window re-tune
                        │
                        ▼
          params.json updated for next round
```

**Key design shift (Jun 2026):** The system no longer routes every symbol through a Nemotron regime classifier every 15 minutes. Validated symbols are routed directly to their proven rule. Unvalidated symbols are skipped entirely. This change came after discovering the original system was losing money because the signal was never validated for profitability — only for forecast accuracy.

---

## 2. How the Validated-Edge Gate Works

Before any live trading, run:

```powershell
$env:PYTHONUTF8=1; python scripts/run_pnl_backtest.py
```

This script:
1. Pulls 6,000 M15 bars per symbol from MT5.
2. Estimates round-trip cost from the live spread (`symbol_info.spread × point`) plus a commission buffer.
3. Grid-searches SMA/WMA/EMA/momentum rules on the **train split (70%)**, selects the best by in-sample Sharpe.
4. Reports **out-of-sample (30%)** metrics: return, win rate, profit factor, Sharpe, max drawdown.
5. Marks a combo as **validated** only if OOS Sharpe > 0 AND profit factor > 1 after costs.
6. Writes the survivors to `config/params.json` under `"validated"`.

**Current validated set (Jun 24 2026 backtest on ~6000 M15 bars):**

| Symbol | Rule | Win rate | Payoff | OOS Sharpe | OOS PF |
|--------|------|---------|--------|-----------|--------|
| USDCAD | momentum w=40 | 48% | 1.30 | 0.37 | 1.19 |
| BTCUSD | EMA λ=0.05 | 38% | 1.72 | 0.16 | 1.06 |

Everything else — EURUSD, GBPUSD, USDJPY, USDCHF, AUDUSD, EURGBP, XAUUSD, XAGUSD, ETHUSD, SOLUSD, XRPUSD, BARUSD — was rejected. That is the honest result: most signals have no edge after costs.

**Caveat:** Both validated edges are thin (Sharpe 0.16–0.37 on 23–34 OOS trades). They could be noise. Re-run the backtest periodically as MT5 history grows.

---

## 3. Stage 0 — Regime Classification (Legacy / Optional)

The original Nemotron-based regime classifier is still present but only fires in the **legacy path** (when no `validated` set exists in `params.json`). It classifies each symbol as `volatile` or `stable` using:

- Rolling volatility (20-bar std-dev of returns)
- Trend slope (short EMA − long EMA)
- ATR

With the validated-edge gate active, the regime classifier is bypassed for proven symbols — the backtest already determined which expert to use per symbol.

To run with Nemotron explicitly:
```powershell
python scripts/run_live.py --nemotron
```
This adds ~$0.50–$2/day in NVIDIA API costs and is no longer needed for validated symbols.

---

## 4. Stage 1 — Volatile Expert

`src/quanthack/agents/volatile_expert.py`

Uses a visibility-graph momentum signal:
1. Compute the **natural visibility graph** (`ts2vg.NaturalVG`) over the last `window` closes.
2. Graph density (edge count / max edges) as a momentum amplifier.
3. `signal = window_return × (0.5 + density)` — combines graph connectivity with short momentum.
4. `signal > 0 → buy`, `signal < 0 → sell`.

Window size is per-symbol from `params.json["gnn_window"]`, retuned by round-end feedback (clamped to 10–60).

**When it fires:** validated symbols where `"expert": "volatile"` in the validated set (currently USDCAD uses momentum w=40).

---

## 5. Stage 2 — Stable Expert

`src/quanthack/agents/stable_expert.py`

Hyndman one-sided moving averages (forecasting only — no centred/two-sided MAs):

| Method | Formula |
|--------|---------|
| SMA | `ŷ = mean(y[t-k : t])` |
| WMA | `ŷ = Σ aⱼ y[t-j]`, linearly front-loaded weights |
| EMA | `ŷ = λ·yₜ + (1-λ)·ŷ_{t-1}` |

Direction: `forecast > current → buy`, else `sell`. Round-based method selection (SMA/WMA/EMA for rounds 1/2/3) is overridden when a validated rule is specified per symbol.

**λ grid per symbol (from P&L backtest):**
- Calmer pairs (EURCHF, USDCHF): bias toward low λ (0.05–0.10)
- Higher-beta pairs (BTCUSD): may tolerate higher λ (0.25–0.35)
- Currently validated: BTCUSD uses λ=0.05

---

## 6. Stage 1.5 — Sizing/Risk Node

`src/quanthack/risk/sizing.py`

Sits between the directional signal and order submission. Translates direction into a survivable size, or returns `heave_to` (no trade).

### Kelly sizing (now using measured edge)

```
full_kelly  = p − q/b
fractional  = max(0, full_kelly) × kelly_fraction   # half-Kelly by default
size        = default_lot × min(kelly_multiple, max_lot_multiple)
```

Where:
- `p` = shrunk win probability from **validated OOS stats** (not regime confidence — that was the old bug)
- `b` = measured payoff ratio from validated OOS stats
- Shrinkage: `p_shrunk = (wins + prior_strength × 0.5) / (samples + prior_strength)` — Bayesian prior pull toward 0.5 prevents small samples driving large bets

### Heave-to gates (no trade)

| Gate | Condition |
|------|-----------|
| No edge | `full_kelly ≤ 0` |
| Low confidence | `confidence < min_confidence (0.55)` — anti-whipsaw band |
| Storm | `rolling_vol > storm_vol_multiple (4×) × regime target` |
| Round drawdown exhausted | intra-round drawdown ≥ 4% of round high-water |

### Reefing (volatility scaling)

`reef_factor = min(1, target_vol / rolling_vol)`, floored at 0.2. Cut sail when the sea gets rough.

### Lee shore (margin headroom)

`lee_factor = min(1, stop_out_pct / (sl_pct × leverage))`. Shrinks size so the stop-loss fires before a broker margin liquidation.

### Current sizing config

```yaml
# config/defaults.yaml
sizing:
  kelly_fraction: 0.5
  baseline_risk_fraction: 0.01
  max_lot_multiple: 2.0          # hard cap at 2× default_lot
  min_samples: 10
  prior_win_prob: 0.5
  prior_strength: 20
  reef_floor: 0.2
  storm_vol_multiple: 4.0
  per_round_drawdown_fraction: 0.04
  stop_out_pct: 0.30
  target_vol:
    stable: 0.0008
    volatile: 0.004
```

```
# .env
DEFAULT_LOT=0.02
MAX_LEVERAGE=30
```

Typical result for a validated symbol with thin edge (p≈0.48, b≈1.3): size ≈ 0.04 lots.

---

## 7. Execution Layer

`src/quanthack/execution/mt5_client.py`

### Order submission

- Builds MT5 `TRADE_ACTION_DEAL` request with ATR-based SL/TP.
- **Filling-mode auto-retry:** tries FOK (0) → IOC (1) → RETURN (2) in order, stops at the first one the broker accepts, and caches the working mode per symbol. Fixes `retcode=10030` (Unsupported filling mode) on metals/crypto.
- Per-symbol filling mode cache (`_filling_cache`) — after the first successful fill, subsequent cycles go direct.

### No position stacking

`has_open_position(symbol)` checks whether this magic number already holds an open position. If yes, the order is skipped. Exits are handled by each position's TP/SL.

### Volume clamping

`_clamp_volume` rounds lot size to the broker's `volume_step`, caps at `volume_max`, floors at `volume_min`.

---

## 8. Round-End Feedback Loop

Triggered automatically at Ctrl+C, or at 10PM daily (competition round rollover):

```
trade_log.json
      │
      ├──► Claude claude-sonnet-4-5 → structured round summary
      │
      ├──► _enrich_with_pnl() → MT5 closed-deal P&L merged in
      │
      ├──► compute_edge_stats() → per-(symbol, regime) win-rate (with shrinkage)
      │
      ├──► find_edge() → top Kelly-edge combos ("where am I winning?")
      │
      └──► params.json updated:
            - edge_stats (→ Kelly sizing next round)
            - last_round_summary
            - gnn_window (retuned, clamped 10–60)
```

`edge_stats` is distinct from `validated` — it accumulates from real closed trades. `validated` comes from the offline P&L backtest. Both feed into `_win_prob` in the sizing node (validated OOS stats take priority if samples ≥ `min_samples`).

---

## 9. Competition Configuration

| Parameter | Value | Location |
|-----------|-------|---------|
| `DEFAULT_LOT` | 0.02 | `.env` |
| `MAX_LEVERAGE` | 30 | `.env` |
| `LIVE_TRADING` | true | `.env` |
| `COMPETITION_ROUND` | 2 | `.env` |
| `RR_RATIO` | 2.0 | `.env` |
| `ATR_SL_MULTIPLIER` | 1.5 | `.env` |
| `max_lot_multiple` | 2.0 | `config/defaults.yaml` |
| `per_round_drawdown_fraction` | 4% | `config/defaults.yaml` |
| Loop interval | 15 min | `scripts/run_live.py` |
| Round reset time | 22:00 daily | `scripts/run_live.py` |

---

## 10. How to Run

### Smoke test (before every live session)
```powershell
$env:PYTHONUTF8=1; python scripts/smoke_test.py
```

### Re-run the P&L backtest (after accumulating more MT5 history)
```powershell
$env:PYTHONUTF8=1; python scripts/run_pnl_backtest.py
# Options: --forex-only  --bars 8000  --no-write  --min-sharpe 0.2
```

### Live trading (real orders, validated symbols only)
```powershell
python scripts/run_live.py
```

### Live trading with Nemotron (legacy path for non-validated symbols)
```powershell
python scripts/run_live.py --nemotron
```

### Demo / dry-run (no real orders)
```powershell
python scripts/run_live.py --demo
```

### Single cycle and exit
```powershell
python scripts/run_live.py --once --demo
```

### Forex only
```powershell
python scripts/run_live.py --forex-only
```

Stop at any time with Ctrl+C — trade log is saved and the round-end report runs automatically before MT5 disconnects.

---

## 11. Circuit Breaker

`src/quanthack/risk/circuit_breaker.py`

Triggers if equity drops below `STARTING_EQUITY - MAX_DRAWDOWN_USD` (default: $1M − $100K = $900K). When active:

- All expert routing is bypassed.
- `FallbackAgent` (EURCHF, SMA k=20, fixed 0.01 lots) takes over.
- No API calls, no Nemotron, no scaling — capital preservation only.
- Logs `circuit_breaker_triggered` to Logfire.

---

## 12. Instruments in Scope

```
FX (8):     EURUSD  GBPUSD  USDJPY  USDCHF  AUDUSD  USDCAD  EURCHF  EURGBP
Metals (2): XAUUSD  XAGUSD
Crypto (5): BTCUSD  ETHUSD  SOLUSD  XRPUSD  BARUSD
```

Defined in `config/instruments.yaml`. MetaTrader 5 symbol names are mapped in `MT5Client._build_symbol_map`.

---

## 13. Project Structure

```
quant-hack-mp/
├── config/
│   ├── defaults.yaml         # Strategy knobs (sizing, ATR, EMA grids)
│   ├── instruments.yaml      # In-scope symbols
│   └── params.json           # Runtime: vol thresholds, validated edge, edge_stats
├── data/
│   ├── backtests/            # P&L backtest reports (JSON, timestamped)
│   └── trade_logs/           # Per-session trade logs (JSON, timestamped)
├── scripts/
│   ├── run_live.py           # Main live/demo runner
│   ├── run_pnl_backtest.py   # Real P&L backtest + edge selection
│   ├── run_backtest.py       # Legacy MAE-based param search (kept for comparison)
│   ├── smoke_test.py         # Pre-flight architecture verification (12 sections)
│   └── extract_data.py       # Build parquet cache from training zip
└── src/quanthack/
    ├── agents/
    │   ├── regime.py          # Percentile + Nemotron regime classifiers
    │   ├── stable_expert.py   # SMA / WMA / EMA signal
    │   ├── volatile_expert.py # Visibility-graph momentum signal
    │   └── fallback.py        # Circuit-breaker fallback (EURCHF SMA)
    ├── backtest/
    │   ├── pnl_backtest.py    # Real P&L simulation (NEW: replaces MAE objective)
    │   └── stage2_grid.py     # Legacy MAE grid (kept for regime threshold tuning)
    ├── data/
    │   ├── features.py        # rolling_vol, ATR, trend_slope, EMA
    │   └── loader.py          # Parquet → 15-min OHLCV bars
    ├── execution/
    │   └── mt5_client.py      # MT5 connect/submit/close (filling-mode retry)
    ├── feedback/
    │   └── round_end.py       # Claude report, edge_stats, find_edge
    ├── risk/
    │   ├── circuit_breaker.py
    │   ├── sizing.py          # Kelly + reefing + lee shore + heave-to
    │   └── stops.py           # ATR-based SL/TP construction
    ├── config.py              # Settings dataclass (loads .env + YAML)
    ├── pipeline.py            # Orchestrates one 15-min cycle
    └── schemas.py             # Pydantic: OrderIntent, TradeResult, EdgeStats, etc.
```

---

## 14. Honest Caveats

- **Validated edge is thin.** OOS Sharpe 0.16–0.37 on 23–34 trades is weak and may be noise. The system trades only these symbols because trading everything else was provably net-negative after costs — not because these are proven winners.
- **15-min bars were not validated in source papers.** Both the TG(TCN) paper and Kelly criterion literature used daily bars. All parameters are adapted, not confirmed.
- **No crypto training data was available.** BTCUSD validated via MT5 live history only (~6000 bars of recent data). More history = better confidence.
- **Kelly is only as good as the edge estimate.** Win probability and payoff come from the P&L backtest OOS stats, shrunk toward 0.5 with a Bayesian prior. Chopra–Ziemba: errors in means dominate Kelly error ~20:1. Sizing will remain conservative until many more real trades accumulate in `edge_stats`.
- **The options-paper Kelly mechanism is not implemented.** Lillo–Mazzarisi–Tsaknaki (2025) use a European option overlay for estimation-risk robustness. We cannot do that on MT5 spot instruments. The adaptation used here (shrinkage + fractional Kelly) is the practical equivalent of the principle, not a literal port.
- **Re-run the backtest regularly.** Run `run_pnl_backtest.py` after each round to incorporate the new MT5 history. The validated set may expand or contract as more data accumulates.
