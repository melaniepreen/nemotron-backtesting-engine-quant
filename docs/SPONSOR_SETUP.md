# Sponsor stack — what you configure vs what the code does

This repo uses **Pydantic** for typed data everywhere. **Nemotron** and **Doubleword** are
optional offline narrators. **Northflank** is where you deploy; there are no Northflank API
calls inside the trading loop today.

---

## Where Pydantic lives (4 layers)

| Layer | Files | Role |
|-------|-------|------|
| **Live trading API** | `src/quanthack/schemas.py` | `OrderIntent`, `SizingDecision`, `TradeResult` — every MT5 order is validated before send |
| **Report inputs** | `src/quanthack/feedback/report_schemas.py` | `ValidationGateKPIs`, `RoundKPIs`, `DailyReportKPIs` — typed numbers fed to Nemotron |
| **Report outputs** | same file | `PreLiveValidationReport`, `StrategyReport`, `DailyRoundReport` — guaranteed JSON shape |
| **Pydantic AI** (optional) | `validation_report.py`, `strategy_report.py`, `daily_report.py` | `Agent(..., output_type=...)` — Nemotron must return valid JSON or retries |

**Logfire** (`logfire` package + `LOGFIRE_TOKEN`) traces validation spans, sizing, orders, and
LLM calls. Configured in `config.py::configure_logfire`.

There is **no** separate “Pydantic server” — it is the schema + validation library your code
and reports use.

---

## Nemotron 3 Ultra — what YOU need to set up

Nemotron is **offline only** (pre-live briefing + round-end report + daily PDF). It does **not** trade.

### Option A — Doubleword Inference API (recommended for reports)

1. Get a **Doubleword** API key from [docs.doubleword.ai](https://docs.doubleword.ai/inference-api/creating-an-api-key).
2. In `.env`:

```env
LOGFIRE_TOKEN=...                    # Pydantic Logfire — traces LLM calls + validation
DOUBLEWORD_API_KEY=...               # Doubleword Inference API (OpenAI-compatible)
REPORT_MODEL=doubleword:nvidia/nemotron-3-ultra-550b-a55b
```

Legacy alias `gateway/doubleword:...` is still accepted but routes through
`https://api.doubleword.ai/v1`, not the Pydantic AI Gateway.

If you only have `NEMOTRON_API_KEY` (NVIDIA direct), reports fall back automatically.

3. Install optional deps:

```powershell
.\.venv\Scripts\python.exe -m pip install pydantic-ai fpdf2
```

4. Run validation — briefing auto-generated at end:

```powershell
$env:PYTHONUTF8=1; .\.venv\Scripts\python.exe scripts/run_validation.py --days 0 --symbol EURGBP
```

Outputs: `data/backtests/pre_live_briefing_*.json` (+ PDF if fpdf2 installed).

### Option B — Direct NVIDIA API

```env
NEMOTRON_API_KEY=...
NEMOTRON_BASE_URL=https://integrate.api.nvidia.com/v1
NEMOTRON_MODEL=nvidia/nemotron-3-ultra-550b-a55b
REPORT_MODEL=nvidia-direct   # or leave unset and code uses OpenAI-compatible path
```

Ultra is **550B** — use hosted API/NIM, not a local L4 GPU.

### Without any Nemotron key

Works fine. Local deterministic **sailing-ship fallback** produces the same JSON schema.

---

## Northflank — what YOU need to set up

The code does **not** call Northflank APIs. You use Northflank as **infrastructure**:

| Job | Type | Runs | Command |
|-----|------|------|---------|
| **Validation** | Scheduled GPU/CPU job | Before each finals window | `python scripts/run_validation.py --days 0` |
| **Live trading** | Long-running CPU service | During finals | `python scripts/run_live.py` |

### Northflank checklist

1. **Two services** (or one job + one service):
   - `quanthack-validate` — cron e.g. daily 20:00 UTC, exits when done
   - `quanthack-live` — always on, 15-min loop
2. **Secrets** (Northflank secret group → env vars):
   - `MT5_LOGIN`, `MT5_PASSWORD`, `MT5_SERVER` — only on **live** service if MT5 runs there*
   - `LOGFIRE_TOKEN`, `PYDANTIC_AI_GATEWAY_API_KEY` — validation + live (observability)
   - `LIVE_TRADING=true` on live service only
3. **Volumes**:
   - Mount `data/history/` (parquet cache) into validation job
   - Mount `config/params.json` writable from validation → read-only on live (or sync via object storage)
4. **Windows note**: MT5 Python API requires **Windows + desktop terminal**. If live runs on
   Northflank Linux, MT5 must stay on your Windows machine and Northflank runs **validation only**.
   Typical hackathon setup: validate on Northflank Linux; live on local Windows with MT5.

*No Northflank API keys in repo — configure via their UI/CLI when creating services.*

---

## Anthropic Claude (optional)

Round-end short summary only (`feedback/round_end.py`):

```env
ANTHROPIC_API_KEY=...
```

Uses `claude-sonnet-4-5`. Separate from Nemotron typed reports.

---

## Daily report — Pydantic AI + Logfire (Ctrl+C PDF)

At **Ctrl+C** or 10 PM rollover, `feedback/daily_report.py` runs a typed **Pydantic AI Agent**
(`output_type=DailyRoundReport`) inside a Logfire span `daily_report_agent`. It rolls up **every**
file in `data/trade_logs/`, merges validation KPIs from `params.json`, and channels a mock trader
persona for reflective coaching notes.

### Env vars

```env
LOGFIRE_TOKEN=...                              # traces daily_report_agent span + LLM calls
DOUBLEWORD_API_KEY=...                         # or NEMOTRON_API_KEY / gateway key
REPORT_MODEL=doubleword:nvidia/nemotron-3-ultra-550b-a55b
DAILY_REPORT_TRADER_NAME=Morgan Chen           # optional mock trader persona (default: Morgan Chen)
```

### Manual run

```powershell
pip install pydantic-ai fpdf2
$env:PYTHONUTF8=1; .\.venv\Scripts\python.exe scripts/run_daily_report.py
```

Outputs on Desktop: `daily_report_YYYY-MM-DD_*.pdf` (+ JSON). Also persisted to
`params.json["last_daily_report"]`. Check Logfire for span `daily_report_agent`.

Without any report LLM key, a deterministic local fallback produces the same `DailyRoundReport` schema.

### Ops popup console (Nemotron 3 Ultra)

Interactive Tkinter launcher — chat with Nemotron and confirm each job with Y/N:

```powershell
pip install pydantic-ai fpdf2
$env:DAILY_REPORT_TRADER_NAME="Morgan Chen"
$env:PYTHONUTF8=1; .\.venv\Scripts\python.exe scripts/run_ops_agent.py
```

Workflow prompts (also available as buttons):

1. **Validation** — runs all four shard jobs + merge (`scripts/run_all_validation.py`)
2. **Live** — states the report model and validated symbols, then runs `run_live.py`
3. **Close positions** — `close_all.py` with **ARE YOU SURE?** double confirm
4. **Daily report** — `run_daily_report.py` → Desktop PDF

Non-interactive validation only:

```powershell
$env:PYTHONUTF8=1; .\.venv\Scripts\python.exe scripts/run_all_validation.py
```

---

## End-to-end flow (your two strategies)

```
data/history/*.parquet
        │
        ▼
run_validation.py  (--method both  →  EMA + Visibility-Geometric horse-race)
        │
        ├── algorithmic gate (MCPT, CPCV, DSR, PBO, FDR)
        ├── config/params.json  "validated": { SYMBOL: { method, params... } }
        └── pre_live_briefing_*.json/pdf  (Nemotron explains — optional)
        │
        ▼
run_live.py  → reads params.json → EMAExpert OR VisibilityExpert per symbol → MT5
        │
        ├── round-end StrategyReport (Nemotron — optional)
        └── daily PDF on Desktop (Pydantic AI Agent — optional)
              • ALL historical trades from data/trade_logs/
              • mock trader reflections (DAILY_REPORT_TRADER_NAME)
              • Logfire span: daily_report_agent
```

---

## Quick verify — sponsor smoke test

Run this **before** validation or live to confirm Pydantic, Logfire, Nemotron, and
Northflank are wired correctly:

```powershell
# Core checks (schemas + Logfire + validation telemetry)
$env:PYTHONUTF8=1; .\.venv\Scripts\python.exe scripts/smoke_sponsors.py --skip-llm --skip-northflank

# Full check including Nemotron round-trip (uses Doubleword gateway by default)
$env:PYTHONUTF8=1; .\.venv\Scripts\python.exe scripts/smoke_sponsors.py

# One section only
$env:PYTHONUTF8=1; .\.venv\Scripts\python.exe scripts/smoke_sponsors.py --section nemotron
```

| Section | What it checks | Required? |
|---------|----------------|-----------|
| **Pydantic** | `OrderIntent`, `ValidationGateKPIs`, `PreLiveValidationReport`, `DailyReportKPIs` round-trip | Yes |
| **Logfire** | `configure_logfire()` + `sponsor_smoke_ping` span | Yes |
| **Validation telemetry** | Same `validation_results_summary` span as `run_validation.py` | Yes |
| **Nemotron** | Pydantic AI `Agent` returns `message='sponsor-smoke-ok'` | Optional (needs gateway key) |
| **Northflank** | `GET /v1/projects` with API token, or `NF_*` env on platform | Optional |

**Northflank API token** (optional, for local verify):

```env
NORTHFLANK_API_TOKEN=...    # Team Settings → API → Tokens
```

When validation finishes, the printed summary table is also exported to Logfire as
`validation_gate_results` with typed `ValidationGateKPIs` JSON — check the Logfire
dashboard for span `validation_results_summary`.

### Trading pipeline smoke test (separate)

```powershell
# Imports + MCPT + sizing (no sponsor API calls)
$env:PYTHONUTF8=1; .\.venv\Scripts\python.exe scripts/smoke_test.py

# Full validation one symbol (slow — visibility graph is O(window^2) per bar)
$env:PYTHONUTF8=1; .\.venv\Scripts\python.exe scripts/run_validation.py --days 0 --symbol EURGBP --insample-perm 30 --wf-perm 15 --no-write
```
