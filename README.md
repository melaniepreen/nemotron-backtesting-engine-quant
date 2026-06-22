# Quanthack MT5 Trading System

Regime-routed multi-agent trading system for the Quanthack competition. Executes FX trades via MetaTrader 5 with mandatory stop-losses, circuit breaker fallback, and Logfire tracing.

## Quick start (Windows + MT5)

### 0. Install Python 3.11+ (required once)

If `python --version` says *"Python was not found"* or `py` is not recognized, install Python first:

```powershell
winget install Python.Python.3.11
```

Or download from https://www.python.org/downloads/ and check **"Add python.exe to PATH"**.

Close and reopen PowerShell, then verify:

```powershell
python --version
```

If that still says *Microsoft Store*, Python is installed but your terminal has a stale PATH. Use any of these:

```powershell
py --version
powershell -ExecutionPolicy Bypass -File scripts/check_env.ps1
```

Or disable Store aliases: **Settings → Apps → Advanced app settings → App execution aliases** → turn **OFF** `python.exe` and `python3.exe`.

Run the environment checker:

```powershell
powershell -ExecutionPolicy Bypass -File scripts/check_env.ps1
```

### 1. Python environment

```powershell
cd C:\Users\melan\OneDrive\Documents\quant-hack-mp
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip install -e .
```

**Do not use `Activate.ps1` unless you need it** — on many Windows machines PowerShell blocks it. Prefer the direct venv python path above.

If you want activation anyway (current terminal only):

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
pip install -e .
```

If `py` fails, use the full path instead:

```powershell
& "$env:LOCALAPPDATA\Programs\Python\Python311\python.exe" -m venv .venv
```

### 2. Configure environment

```powershell
copy .env.example .env
```

Edit `.env`:
- `MT5_PATH` — path to your MT5 terminal (default is fine if standard install)
- `LIVE_TRADING=false` until you are ready for real orders
- Optional: `LOGFIRE_TOKEN`, `ANTHROPIC_API_KEY`, `NEMOTRON_BASE_URL`

Keep MT5 **open and logged in** with **Algo Trading enabled** (green button).

### 3. Extract training data and backtest

Place the training zip in the project root (default name: `pricer-output-2026-05-11_2026-06-10.zip`).

```powershell
.\.venv\Scripts\python.exe scripts/extract_data.py --build-cache
.\.venv\Scripts\python.exe scripts/run_backtest.py
```

This writes tuned parameters to `config/params.json`.

### 4. Test MT5 connection

```powershell
python scripts/test_mt5_connection.py
```

### 5. Dry-run one cycle (no real order)

```powershell
python scripts/run_live.py --once --demo --symbol EURUSD
```

### 6. First live micro trade

1. Set in `.env`: `LIVE_TRADING=true`, `DEFAULT_LOT=0.01`
2. Run:

```powershell
python scripts/run_live.py --once --symbol EURUSD
```

3. Confirm in MT5 **Terminal → Trade** that the position has a **stop-loss** attached.

### 7. Continuous 15-minute loop

```powershell
python scripts/run_live.py
```

## Architecture

| Stage | Component | Purpose |
|-------|-----------|---------|
| 0 | Regime agent (percentile / Nemotron) | Route volatile vs stable |
| 1 | Volatile expert (TG + visibility graph) | Crypto-leaning signals |
| 2 | Stable expert (SMA/WMA/EMA) | FX-leaning signals |
| 3 | Feedback loop (Claude → params) | Round-end re-tuning |

## Risk controls

- **ATR-based stop-loss** on every order (1.5× ATR, capped at 0.5% of price)
- **Pre-trade validation** via Pydantic `OrderIntent`
- **Circuit breaker** at $100k drawdown → EURCHF fallback SMA agent
- **Demo mode** via `--demo` or `LIVE_TRADING=false`

## Scripts

| Script | Purpose |
|--------|---------|
| `scripts/extract_data.py` | Extract FX parquet from zip, build 15m bars |
| `scripts/run_backtest.py` | Grid search SMA/WMA/EMA, calibrate vol thresholds |
| `scripts/test_mt5_connection.py` | Verify MT5 login and symbols |
| `scripts/run_live.py` | Live trading loop |

## Nemotron (Stage 0)

Local test:
```powershell
# Requires GPU for reasonable speed
python scripts/run_live.py --once --demo --nemotron
```

Production (Northflank): set `NEMOTRON_BASE_URL` in `.env` to your hosted inference endpoint.

## Round-end feedback

```python
from quanthack.feedback.round_end import run_round_end_feedback
run_round_end_feedback(pipeline.trade_log, round_num=1, settings=settings)
```

Requires `ANTHROPIC_API_KEY` for Claude summarization.
