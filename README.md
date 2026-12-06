# Quanthack backtesting engine

Regime-routed trading system for the Quanthack AI Trading Competition: validate strategies offline, then (and only then) run them live through MetaTrader 5.

The design is conservative by intent. Offline validation — walk-forward plus Monte Carlo permutation tests (MCPT) — has to show that a strategy beats random chance before it is allowed to trade. Large language models write post-trade reports. They do not place orders.

## What it does

- Loads 15-minute history for 15 instruments (8 FX, 2 metals, 5 crypto).
- Routes each symbol through a regime agent, then a **stable** expert (EMA-style rules, mostly FX) or a **volatile** expert (visibility-graph / time-geometric rules, mostly crypto).
- Sizes positions with a single fixed-fraction rule and ATR-based stops. No Kelly criterion in the live loop.
- Gates candidates with MCPT and a finals walk-forward. Strategies that fail stay out.
- Optionally talks to NVIDIA Nemotron (via Doubleword or a direct API) and Claude for offline PDF / round reports only.
- Provides a Windows-only Tkinter ops console on the same machine as MT5, plus Northflank jobs for cloud validation.

Competition framing in the repo: 4-day horizon, 15-minute cycles, $1M demo equity. Scoring is weighted toward return, with drawdown, Sharpe, and risk discipline as smaller components.

## Tech stack

| Area | Tools (from the repo) |
|------|------------------------|
| Language | Python 3.11+ |
| Schemas & config | Pydantic, PyYAML, python-dotenv |
| Data | pandas, PyArrow, NumPy |
| Observability | Pydantic Logfire |
| Validation compute | Northflank (Linux); local scripts |
| Live execution | MetaTrader 5 (Windows) |
| Optional reports | Pydantic AI, NVIDIA Nemotron 3 Ultra, Anthropic Claude, fpdf2 |
| UI | Tkinter ops console (`scripts/run_ops_agent.py`) |

Package layout lives under `src/quanthack/` (`backtest/`, `agents/`, `execution/`, `risk/`, `feedback/`, `ops/`, `data/`).

## How to run

Clone the repo, create a virtualenv, and install the environment that matches your machine.

```bash
python3 -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
```

- Linux / Northflank validation (no MT5 wheel): `pip install -r requirements.txt` or `requirements-northflank.txt`
- Windows + live MT5: `pip install -r requirements-windows.txt`

Copy `.env.example` to `.env` and fill in the keys described in `docs/SPONSOR_SETUP.md` and `docs/metatrader5-integration.md`. Do not commit `.env`.

Import history, then validate before anything live:

```bash
# examples — see scripts/ for the full set
python scripts/import_histdata.py
python scripts/import_crypto_ccxt.py
python scripts/run_validation.py
```

Ops console (Windows, local only, same PC as MT5):

```powershell
pip install pydantic-ai fpdf2   # once
$env:PYTHONUTF8=1; .\.venv\Scripts\python.exe scripts/run_ops_agent.py
```

Smoke checks: `scripts/smoke_test.py`, `scripts/test_mt5_connection.py`.

## Screenshots

<!-- Add a capture of the Tkinter ops console and a validation report PDF here. -->
_Add screenshots: ops console, a validation run, and a daily report._

## Honest caveats

- Most symbols will not validate, and that is the point. If nothing passes, the system stands aside.
- Validation needs enough history. Defaults assume multi-year M15 data; `insufficient_data` means import more, or lower train/step windows.
- 15-minute bars were not the horizon in the source time-geometric paper; EMA and VG-regime rules are adapted to M15 and gated by MCPT profitability, not forecast R².
- No LLM in the trading loop. Orders come only from validated parameters in `params.json`.
- Re-run validation as history grows.

## License

No license file is present in this repository. Add one if you want others to use the code.
