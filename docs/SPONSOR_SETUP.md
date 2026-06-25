# Sponsor stack — what you configure vs what the code does

This repo uses **Pydantic** for typed data everywhere. **Nemotron** and **Doubleword** are
optional offline narrators. **Northflank** is where you deploy; there are no Northflank API
calls inside the trading loop today.

---

## Where Pydantic lives (4 layers)

| Layer | Files | Role |
|-------|-------|------|
| **Live trading API** | `src/quanthack/schemas.py` | `OrderIntent`, `SizingDecision`, `TradeResult` — every MT5 order is validated before send |
| **Report inputs** | `src/quanthack/feedback/report_schemas.py` | `ValidationGateKPIs`, `RoundKPIs` — typed numbers fed to Nemotron |
| **Report outputs** | same file | `PreLiveValidationReport`, `StrategyReport` — guaranteed JSON shape |
| **Pydantic AI** (optional) | `validation_report.py`, `strategy_report.py` | `Agent(..., output_type=PreLiveValidationReport)` — Nemotron must return valid JSON or retries |

**Logfire** (`logfire` package + `LOGFIRE_TOKEN`) traces validation spans, sizing, orders, and
LLM calls. Configured in `config.py::configure_logfire`.

There is **no** separate “Pydantic server” — it is the schema + validation library your code
and reports use.

---

## Nemotron 3 Ultra — what YOU need to set up

Nemotron is **offline only** (pre-live briefing + round-end report). It does **not** trade.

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

Uses `claude-sonnet-4-5`. Separate from Nemotron pre-live briefing.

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
        └── round-end StrategyReport (Nemotron — optional)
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
| **Pydantic** | `OrderIntent`, `ValidationGateKPIs`, `PreLiveValidationReport` round-trip | Yes |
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
