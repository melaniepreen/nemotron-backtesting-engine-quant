# Quanthack Trading System

**Competition:** Quanthack AI Trading Competition — 4-day horizon, 15-min cycles, 15 instruments (8 FX, 2 metals, 5 crypto), $1 M demo equity on MetaTrader 5.

**Scoring:** `Final Score = 70% × Return Rank + 15% × Drawdown Rank + 10% × Sharpe Rank + 5% × Risk Discipline`

**Design philosophy:** Keep it simple and only trade what is *statistically proven* to beat random chance. One strategy (EMA), one sizing rule (fixed fraction), and a rigorous validation gate. No black boxes, no Kelly, **no LLM in the trading loop**.

**LLMs (offline reports only — never place orders):**

| Model | Where | Purpose | Required? |
|-------|--------|---------|-----------|
| **None** | `pipeline.py` / `run_live.py` | Live signals = EMA + ATR stops only | — |
| **Claude** (`ANTHROPIC_API_KEY`) | `feedback/round_end.py` | Short round summary → `params.json["last_round_summary"]` | Optional (local fallback) |
| **Nemotron 3 Ultra** | `feedback/strategy_report.py`, `feedback/validation_report.py` | Typed post-round / pre-live reports → `last_round_report`, `data/backtests/pre_live_briefing_*` | Optional (local fallback) |

Nemotron is reached via **Pydantic AI** — default route is the **Doubleword gateway** (`PYDANTIC_AI_GATEWAY_API_KEY` + `REPORT_MODEL=doubleword:nvidia/nemotron-3-ultra-550b-a55b`) or direct NVIDIA (`NEMOTRON_API_KEY`). See `docs/SPONSOR_SETUP.md`.

---

## 1. Architecture Overview

```
                    OFFLINE — run before trading
   ┌──────────────────────────────────────────────────────────┐
   │  scripts/run_validation.py   (4-stage MCPT methodology)    │
   │                                                            │
   │   1. In-sample optimisation     grid-search EMA lambda     │
   │   2. In-sample MCPT             p-value vs permuted data    │
   │   3. Walk-forward test          rolling re-optimise + OOS   │
   │   4. Walk-forward MCPT          p-value on unseen data      │
   │                                                            │
   │   PASS only if both p <= 0.05 AND walk-forward PF > 1       │
   └─────────────────────────────┬──────────────────────────────┘
                                 │ writes survivors
                                 ▼
                  config/params.json  "validated": { SYMBOL: {lambda} }
                                 │
   ════════════════════════════ │ ════════════════════════════
                    LIVE — scripts/run_live.py
                                 ▼
              ┌──────────────────────────────┐
              │  Validated-only gate         │  skip any symbol not proven
              └───────────────┬──────────────┘
                              ▼
              ┌──────────────────────────────┐
              │  EMA Expert                  │  buy if EMA > price, else sell
              │  (lambda from validation)    │  (one-sided EMA, mean reversion)
              └───────────────┬──────────────┘
                              ▼ direction + ATR stops
              ┌──────────────────────────────┐
              │  Fixed-Fraction Sizer        │  risk a flat % of equity;
              │  • size off stop distance    │  scale 0.5x–2x default_lot
              │  • stand aside in a storm    │
              │  • stand aside if round DD   ├──► stand aside
              │    budget (4%) is blown      │
              └───────────────┬──────────────┘
                              ▼
                    OrderIntent (Pydantic)
                             ▼
              MT5Client.submit_order  (FOK→IOC→RETURN retry,
                                       no position stacking,
                                       volume clamped to broker step)
                              ▼
                  Logfire trace + trade_log.json
                              │
                       (round-end / Ctrl+C)
                              ▼
              Claude round summary + optional Nemotron StrategyReport
              (offline only — params.json last_round_summary / last_round_report)
                              ▼
              Circuit breaker: if equity < $900K → halt,
              fall back to a tiny safe SMA on EURCHF
```

**What changed and why.** The earlier system routed every symbol through a Nemotron regime classifier, a visibility-graph "volatile expert", and Kelly sizing. It lost money because the signal was never validated for *profitability* — only for forecast accuracy — and Kelly amplified the estimation error of a non-existent edge. The system is now stripped to a single EMA rule that must survive a Monte Carlo permutation test before it is allowed to trade, sized with a flat, predictable fraction of equity.

---

## 2. Getting Backtest Data (do this first)

The MT5 demo feed only holds ~2 weeks of M15 history per symbol — far too little to validate anything. So we import **3–5 years of deep history** from free sources into `data/history/{SYMBOL}_m15.parquet`, which the validator reads first (priority: imported history → MT5 live feed → competition training parquet).

### Forex — HistData.com (free 1-minute data)

HistData only serves **M1 / tick** data, as CSV zips organised by pair/year.

**Manual (no extra dependency):**
1. Go to https://www.histdata.com/download-free-forex-data/, pick **ASCII → 1-Minute Bar**, and download each FX pair for the years you want (2021–2026).
2. Unzip them all into one folder (filenames look like `DAT_ASCII_EURUSD_M1_2023.csv`).
3. Aggregate to M15 parquet:

```powershell
.\.venv\Scripts\python.exe scripts/import_histdata.py --input-dir "C:\path\to\histdata_csvs"
```

**Automatic (optional `histdatacom` package):**

```powershell
.\.venv\Scripts\python.exe -m pip install histdatacom
.\.venv\Scripts\python.exe scripts/import_histdata.py --download --start 2021 --end 2026
```

HistData M1 timestamps are US Eastern (EST, no DST); the importer converts them to UTC.

### Crypto — ccxt (live exchange history)

`ccxt` pulls 15-minute candles straight from an exchange (Binance by default; USDT pairs ≈ USD):

```powershell
.\.venv\Scripts\python.exe scripts/import_crypto_ccxt.py --years 4
# one symbol:  --symbol BTCUSD      different venue:  --exchange kraken
```

This pages back through `fetch_ohlcv` and writes `data/history/{SYMBOL}_m15.parquet`. No API key needed. Tickers not listed on the exchange (e.g. `BARUSD`) are skipped with a warning.

### Then validate against the deep history

```powershell
# --days 0 skips the shallow MT5 download and uses the imported cache
.\.venv\Scripts\python.exe scripts/run_validation.py --days 0 --train 2000 --step 250
```

---

## 3. The Validation Engine (the most important part)

`src/quanthack/backtest/mcpt.py` + `scripts/run_validation.py`

A strategy is only trusted if it survives **all four** stages, in order:

| Stage | What it answers | Method |
|------|------------------|--------|
| 1. In-sample optimisation | What is the best EMA λ on history? | Grid-search λ ∈ {0.02 … 0.30}, pick highest profit factor |
| 2. In-sample MCPT | Is that edge real, or curve-fit to noise? | Re-optimise on N shuffled copies of the data; p = fraction of shuffles that beat the real edge |
| 3. Walk-forward test | Does it work on *unseen* data? | Re-optimise on a rolling window, trade the next window, repeat; measure OOS profit factor |
| 4. Walk-forward MCPT | Is the OOS result significant? | Permute the unseen region, re-run the whole walk-forward N times, compute a p-value |

**Pass criteria:** in-sample p ≤ 0.05 **AND** walk-forward p ≤ 0.05 **AND** walk-forward profit factor > 1.

### Why permutation testing?

Shuffling the bar-to-bar returns destroys serial structure while keeping the return distribution identical. A strategy with a genuine edge relies on that serial structure, so it should perform far worse on the shuffles. If the real edge isn't better than ~95% of random shuffles, it is noise and we refuse to trade it.

### The strategy being tested

A single one-sided EMA. Position is **long when the EMA sits above price, short when below** (mean reversion). The live `EMAExpert` uses exactly this rule, so the backtest and the live signal are identical — no drift between what was validated and what trades.

### Running it

```powershell
$env:PYTHONUTF8=1; .\.venv\Scripts\python.exe scripts/run_validation.py
# Useful flags:
#   --forex-only            FX pairs only
#   --bars 20000            how many M15 bars to pull from MT5
#   --train 2000 --step 250 walk-forward window sizes
#   --insample-perm 200 --wf-perm 100   permutation counts
#   --symbol EURUSD         one symbol
#   --no-write              report only, don't touch params.json
```

Survivors (with their chosen λ) are written to `config/params.json` under `"validated"`. The live pipeline trades nothing else.

---

## 4. The EMA Expert

`src/quanthack/agents/stable_expert.py` (`EMAExpert`)

```
forecast = EMA(close, lambda)          # one-sided, uses only past + current bars
side     = "buy" if forecast > price else "sell"
```

λ per symbol comes from the validation result in `params.json`. If a symbol has no validated λ (and you bypass the gate), it falls back to `ema_lambda_default` (0.10 in `config/defaults.yaml`).

Only one-sided EMAs are used — never centred / two-sided MAs, which need future bars and are invalid for live forecasting (Hyndman).

---

## 5. Position Sizing — Fixed Fractional

`src/quanthack/risk/sizing.py` (`FixedFractionSizer`)

Kelly was removed. With only a thin, hard-won edge, the Kelly fraction is dominated by noise in the win-rate estimate (Chopra & Ziemba 1993: errors in the mean dominate ~20:1). For a 4-day competition that rewards a steady return and a shallow drawdown, a flat, predictable bet is both safer and easier to reason about.

```
sl_pct = stop_distance / entry
scale  = clamp(reference_sl_pct / sl_pct, 0.5, 2.0)
lots   = round(default_lot * scale, 2)
```

A tighter stop trades slightly more, a wider stop slightly less, so the dollar risk per trade stays roughly constant. Two stand-aside guards remain:

- **Per-round drawdown budget** — stop opening new risk once intra-round drawdown ≥ 4% (competition metrics reset daily at 10 PM).
- **Storm guard** — stand aside when rolling volatility blows past `storm_vol`.

```yaml
# config/defaults.yaml
sizing:
  risk_fraction: 0.01
  reference_sl_pct: 0.004
  max_lot_multiple: 2.0
  min_lot_multiple: 0.5
  per_round_drawdown_fraction: 0.04
  storm_vol: 0.02
```

```
# .env
DEFAULT_LOT=0.02
MAX_LEVERAGE=30
```

---

## 6. Execution Layer

`src/quanthack/execution/mt5_client.py`

- **Order submission** — `TRADE_ACTION_DEAL` with ATR-based SL/TP.
- **Filling-mode auto-retry** — tries FOK → IOC → RETURN, caches the first one the broker accepts per symbol (fixes `retcode=10030` on metals/crypto).
- **No position stacking** — `has_open_position(symbol)` skips a new order if this bot already holds one for that symbol; exits are handled by each position's TP/SL.
- **Volume clamping** — rounds lot size to the broker's `volume_step`, caps at `volume_max`, floors at `volume_min`.

---

## 7. Round-End Feedback (reports only — no parameter tuning)

Triggered at Ctrl+C or at the 10 PM daily round rollover:

```
trade_log.json  ──►  MT5 closed-deal P&L merged in
                ──►  Claude (optional)     ──►  params.json "last_round_summary"
                ──►  Nemotron (optional)   ──►  params.json "last_round_report"
                ──►  traced to Logfire
```

Neither LLM changes λ, sizing, or which symbols trade. Strategy parameters come **only** from `run_validation.py`. Nemotron/Claude keys are optional — each path falls back to a deterministic local report if the API is missing or times out.

After validation, `run_validation.py` can also emit an optional **pre-live briefing** (`data/backtests/pre_live_briefing_*.json`) narrated by Nemotron over the gate KPIs.

---

## 8. Circuit Breaker

`src/quanthack/risk/circuit_breaker.py`

If equity drops below `STARTING_EQUITY - MAX_DRAWDOWN_USD` ($1 M − $100 K = $900 K), all routing is bypassed and `FallbackAgent` (EURCHF, SMA k=20, fixed 0.01 lots) takes over — capital preservation only, no API calls.

---

## 9. How to Run

```powershell
# 0. Pre-flight (no API/token cost; verifies every layer)
$env:PYTHONUTF8=1; .\.venv\Scripts\python.exe scripts/smoke_test.py

# 1a. Import deep history (see section 2): crypto via ccxt, forex via HistData
.\.venv\Scripts\python.exe scripts/import_crypto_ccxt.py --years 4
.\.venv\Scripts\python.exe scripts/import_histdata.py --input-dir "C:\path\to\histdata_csvs"

# 1b. Validate strategies against that history (writes survivors to params.json)
$env:PYTHONUTF8=1; .\.venv\Scripts\python.exe scripts/run_validation.py --days 0 --train 2000 --step 250

# 2. Dry-run live (no real orders)
.\.venv\Scripts\python.exe scripts/run_live.py --demo

# 3. Single cycle, then exit
.\.venv\Scripts\python.exe scripts/run_live.py --once --demo

# 4. Live trading (real orders, validated symbols only)
.\.venv\Scripts\python.exe scripts/run_live.py

# 5. Close all bot positions (preview first)
.\.venv\Scripts\python.exe scripts/close_all.py --demo
.\.venv\Scripts\python.exe scripts/close_all.py
```

Other `run_live.py` flags: `--symbol X`, `--force` (bypass validated gate; uses EMA + default λ), `--forex-only`, `--crypto-only`, `--interval 15`, `--no-round-end`. Stop with Ctrl+C — the trade log is saved and the round-end report runs automatically before MT5 disconnects.

Set `LIVE_TRADING=true` in `.env` for real orders; use `--demo` to force dry-run regardless.

---

## 10. Instruments in Scope

```
FX (7):     EURUSD  GBPUSD  USDJPY  USDCHF  AUDUSD  USDCAD  EURGBP
            (EURCHF excluded in instruments.yaml — persistent downtrend)
Metals (2): XAUUSD  XAGUSD   (commented out in instruments.yaml by default)
Crypto (5): BTCUSD  ETHUSD  SOLUSD  XRPUSD  BARUSD
```

Defined in `config/instruments.yaml`; MT5 names mapped in `MT5Client._build_symbol_map`.

---

## 11. Project Structure

```
quant-hack-mp/
├── config/
│   ├── defaults.yaml         # EMA default, sizing, circuit breaker
│   ├── instruments.yaml      # In-scope symbols
│   └── params.json           # Runtime: validated EMA params, last round summary
├── data/
│   ├── history/              # Imported deep M15 OHLCV ({SYMBOL}_m15.parquet)
│   ├── backtests/            # Validation reports (JSON, timestamped)
│   └── trade_logs/           # Per-session trade logs (JSON, timestamped)
├── scripts/
│   ├── run_live.py           # Main live/demo runner
│   ├── run_validation.py     # 4-stage MCPT validation + edge selection
│   ├── import_crypto_ccxt.py # Pull 3–5y of 15m crypto candles via ccxt
│   ├── import_histdata.py    # HistData.com forex M1 → M15 history
│   ├── smoke_test.py         # Pre-flight architecture check (10 sections)
│   ├── close_all.py          # Emergency close-all positions
│   ├── extract_data.py       # Build parquet cache from training zip
│   └── test_mt5_connection.py
└── src/quanthack/
    ├── agents/
    │   ├── stable_expert.py   # EMAExpert — the one validated rule
    │   └── fallback.py        # Circuit-breaker fallback (EURCHF SMA)
    ├── backtest/
    │   └── mcpt.py            # 4-stage Monte Carlo Permutation Test engine
    ├── data/
    │   ├── features.py        # rolling_vol, ATR, trend_slope, EMA
    │   └── loader.py          # Parquet → 15-min OHLCV bars
    ├── execution/
    │   └── mt5_client.py      # MT5 connect/submit/close
    ├── feedback/
    │   ├── round_end.py       # Claude round summary (report only)
    │   ├── strategy_report.py # Nemotron post-round StrategyReport (optional)
    │   ├── validation_report.py # Nemotron pre-live briefing (optional)
    │   └── llm_routing.py     # Doubleword / NVIDIA Nemotron routing
    ├── risk/
    │   ├── circuit_breaker.py
    │   ├── sizing.py          # FixedFractionSizer
    │   └── stops.py           # ATR-based SL/TP construction
    ├── config.py              # Settings (loads .env + YAML)
    ├── pipeline.py            # Orchestrates one cycle per symbol
    └── schemas.py             # Pydantic: OrderIntent, TradeResult, SizingDecision
```

---

## 11b. FINALS profile (24h, cumulative-compounding scoring)

The finals score is `70% ReturnRank + 15% DrawdownRank + 10% Sharpe(15-min-equity)Rank
+ 5% RiskDiscipline`, compounding on a fixed $1M base where a stop-out is
unrecoverable. The finals build layers four things on top of the EMA + MCPT core
(`config/defaults.yaml` → `profile: finals_24h`):

- **Offline statistical guards** (`src/quanthack/backtest/`, validation only — never in the live loop):
  - `cpcv.py` — Combinatorial Purged CV with purge+embargo → `P(positive OOS return)` (gate `>= 0.80`) and **PBO** (gate `< 0.10`).
  - `deflated_sharpe.py` — **Deflated Sharpe Ratio**, discounting the in-sample Sharpe for the number of λ trials and non-normality (gate `> 0.5`).
  - `mcpt.benjamini_hochberg` — **Benjamini–Hochberg FDR** across all symbols, so 15 simultaneous MCPT tests don't manufacture false survivors.
  - Full gate (default, `run_validation.py --finals-gate`): net PF > 1 **AND** MCPT significant after FDR **AND** CPCV P(+) ≥ 0.80 **AND** PBO < 0.10 **AND** DSR > 0.5.
- **Live 15-min-equity vol-targeter** (`risk/sizing.py::vol_target_scale`): scales exposure to keep the *std of 15-min equity returns* near `vol_target_15m_equity`. Because the scored Sharpe is `mean/std` of 15-min equity returns, a smoother equity curve directly lifts the Sharpe (10%) and Drawdown (15%) ranks. Fed by `pipeline.equity_returns_15m`.
- **Protective sizing defaults**: `per_trade_risk_fraction 0.012`, target effective leverage ~3× (hard cap 5×, never near the 30× / 30%-margin stop-out), `per_round_drawdown_cap_pct 0.07`, de-risk at 250% margin level.
- **Offline Nemotron post-round report** (`feedback/report_schemas.py` + `feedback/strategy_report.py`): a typed Pydantic `StrategyReport` (guaranteed-valid JSON) keyed to the four scored metrics, routed to Nemotron via the Pydantic AI Gateway when configured, traced in Logfire, written to `params.json["last_round_report"]`. **Optional** — no Nemotron key is needed to trade; without one it falls back to a deterministic local report.

```powershell
# Finals validation (deep history, all guards on by default):
$env:PYTHONUTF8=1; .\.venv\Scripts\python.exe scripts/run_validation.py --days 0 --train 2000 --step 250
# Legacy 4-stage gate only (no CPCV/DSR/PBO/FDR):
$env:PYTHONUTF8=1; .\.venv\Scripts\python.exe scripts/run_validation.py --no-finals-gate
```

**Data:** validate on the **deep multi-year history** in `data/history/*.parquet`
(FX 2021→2026, crypto 2022→2026; ~130k M15 bars/symbol). CPCV needs many bars to
produce many backtest paths, so the 1-month competition zip
(`pricer-output-…zip`, ≈2,880 bars) is far too small to validate on — use it only
as a final recent-regime sanity check, not as the gate's training set.

## 12. Honest Caveats

- **Most symbols will not validate, and that is the point.** The system is designed to refuse to trade noise. If nothing passes, the honest answer is to stand aside, not to lower the bar.
- **Validation needs enough history.** The walk-forward needs `train + 2 × step` bars (default 2,500). If MT5 only returns a few hundred bars for a symbol, lower `--train`/`--step` or download more history first (see below).
- **15-min bars were not validated in any source paper.** The EMA rule and permutation methodology are adapted to this timeframe, not confirmed by literature.
- **No LLM in the trading loop.** Orders come only from the validated EMA rule. Claude and Nemotron are **offline reporters** (round summary + typed strategy/pre-live briefings). They do not pick symbols, λ, or lot size.
- **Re-run validation as history grows.** A symbol that fails on two weeks of data may pass on six months. Re-run `run_validation.py` regularly.
