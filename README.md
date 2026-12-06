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

---

## Full technical write-up

## Quanthack Trading System

**Sponsors used:** [Pydantic](https://docs.pydantic.dev/) (typed schemas + validation) · [Pydantic Logfire](https://logfire.pydantic.dev/) (observability) · [NVIDIA Nemotron 3 Ultra](https://build.nvidia.com/) via [Doubleword](https://docs.doubleword.ai/) or direct API (offline reports) · [Anthropic Claude](https://www.anthropic.com/) (optional round summary) · [Northflank](https://northflank.com/) (cloud validation jobs) · MetaTrader 5 (live execution on Windows). Keys and setup: `docs/SPONSOR_SETUP.md`.

**Ops UI — where to run it:** The Nemotron **popup ops console** runs **locally on Windows only** (same PC as MT5 live trading — **not** on Northflank). From the repo root in PowerShell, with `.env` loaded (`LOGFIRE_TOKEN`, `DOUBLEWORD_API_KEY` or `NEMOTRON_API_KEY`, optional `DAILY_REPORT_TRADER_NAME`):

```powershell
pip install pydantic-ai fpdf2   # once
$env:PYTHONUTF8=1; .\.venv\Scripts\python.exe scripts/run_ops_agent.py
```

Opens a **Tkinter** window (`src/quanthack/ops/ui.py`): chat with Nemotron, or use Y/N prompts to launch validation (local or **Northflank via CLI**), live trading (`run_live.py`), close-all (`close_all.py`), or daily PDF (`run_daily_report.py`). Northflank: buttons **1b. Northflank** / **DL params.json**, or `scripts/run_northflank_ops.py`.

**Competition:** Quanthack AI Trading Competition — 4-day horizon, 15-min cycles, 15 instruments (8 FX, 2 metals, 5 crypto), $1 M demo equity on MetaTrader 5.

**Scoring:** `Final Score = 70% × Return Rank + 15% × Drawdown Rank + 10% × Sharpe Rank + 5% × Risk Discipline`

**Design philosophy:** Keep it simple and only trade what is *statistically proven* to beat random chance. Offline validation — nicknamed **the Hunger Games** — runs **strategy buckets** (A/B today; **C** for future plug-ins) through the same MCPT + finals gate; only survivors are horse-raced per symbol and admitted to live. One sizing rule (fixed fraction). No Kelly, **no LLM in the trading loop**, **no GNN at runtime** (Bucket B uses graph *geometry* only).

**LLMs (offline reports only — never place orders):**

| Model | Where | Purpose | Required? |
|-------|--------|---------|-----------|
| **None** | `pipeline.py` / `run_live.py` | Live signals = validated bucket expert (A/B/C…) + ATR stops | — |
| **Claude** (`ANTHROPIC_API_KEY`) | `feedback/round_end.py` | Round summary → `last_round_summary` | Optional (local fallback) |
| **Nemotron 3 Ultra** | `feedback/strategy_report.py`, `feedback/validation_report.py`, `feedback/daily_report.py` | Typed post-round / pre-live / daily PDF reports | Optional (local fallback) |

Nemotron is reached via **Pydantic AI** — default route is the **Doubleword gateway** (`PYDANTIC_AI_GATEWAY_API_KEY` + `REPORT_MODEL=doubleword:nvidia/nemotron-3-ultra-550b-a55b`) or direct NVIDIA (`NEMOTRON_API_KEY`). See `docs/SPONSOR_SETUP.md`.

---

### 1. Architecture Overview

```
  LOCAL (Windows) — import history once
  ┌─────────────────────────────────────────────────────────────┐
  │  import_histdata.py / import_crypto_ccxt.py                 │
  │       → data/history/{SYMBOL}_m15.parquet on disk           │
  └────────────────────────────┬────────────────────────────────┘
                               │ northflank upload (upload-help job)
                               ▼
  NORTHFLANK (Linux) — validation only
  ┌─────────────────────────────────────────────────────────────┐
  │  Volume quanthack-data  ←  *_m15.parquet at /app/data/history │
  │                                                             │
  │  Four shard jobs (parallel, scripts/northflank/*.sh):       │
  │    validate-ema-forex   ──► shard_ema_forex.json            │
  │    validate-ema-crypto  ──► shard_ema_crypto.json           │
  │    validate-vg-forex    ──► shard_vg_forex.json             │
  │    validate-vg-crypto   ──► shard_vg_crypto.json            │
  │                                                             │
  │  Each shard: run_validation.py (4-stage MCPT + finals gate) │
  │    Bucket A — EMA (`method: ema`)         trailing 3yr      │
  │    Bucket B — VG-Regime (`visibility_geometric`)  5yr       │
  │    Bucket C — future plug-ins (`method: <your_id>`)           │
  │                                                             │
  │    1. In-sample optimiser   2. In-sample MCPT               │
  │    3. Walk-forward test     4. Walk-forward MCPT            │
  │    (+ CPCV / DSR / PBO / FDR when --finals-gate)            │
  │                                                             │
  │  validate-merge  ──► Hunger Games finale: horse-race A vs B │
  │       → config/params.json  "validated": { SYMBOL: … }    │
  └────────────────────────────┬────────────────────────────────┘
                               │ download params.json to PC
                               ▼
  ═══════════════════════════════════════════════════════════════
  LOCAL (Windows + MT5) — LIVE — scripts/run_live.py
                               ▼
              ┌──────────────────────────────┐
              │  Validated-only gate         │  symbol ∈ "validated"
              │  (bucket-agnostic)           │  any `method` id allowed
              └───────────────┬──────────────┘
                              ▼
              ┌──────────────────────────────┐
              │  Expert dispatch on `method` │  A → EMAExpert
              │  (params from validation)    │  B → VisibilityExpert
              │                              │  C → future *Expert (plug-in)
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
              Claude round summary + optional Nemotron StrategyReport + daily PDF
              (offline only — last_round_summary / last_round_report / Desktop daily_report)
                              ▼
              Circuit breaker: if equity < $900K → halt,
              fall back to a tiny safe SMA on EURCHF
```

**Environments.** **Northflank** runs offline validation only (no MT5): Git buildpack installs `requirements.txt`; parquet lives on a persistent volume; four shard jobs write JSON, merge produces `params.json`. **Windows** imports history, uploads to Northflank, runs **live** trading via MetaTrader 5 (`requirements-windows.txt` includes `MetaTrader5`). You can also validate entirely on Windows with `run_validation.py --days 0` — same gate, no shards.

**What changed and why.** The earlier system routed every symbol through a Nemotron regime classifier, an unvalidated visibility-graph expert, and Kelly sizing. It lost money because signals were tuned for *forecast accuracy*, not *profitability*. The system now uses a **bucket registry** and **the Hunger Games** validation engine: each strategy idea (EMA, VG-Regime, future Donchian / custom / neural) implements the same offline template — development history → in-sample optimiser → 4-stage MCPT → optional finals guards → write `"method"` + params to `validated`. Sharded Northflank jobs split EMA/VG and FX/crypto so heavy runs finish in parallel; merge horse-races A vs B per symbol. Live only dispatches experts for symbols that passed the gate. See [§2b](#2b-validation-on-northflank).

---

### 2. Getting Backtest Data (do this first)

The MT5 demo feed only holds ~2 weeks of M15 history per symbol — far too little to validate anything. Import deep history into `data/history/{SYMBOL}_m15.parquet` (validator reads this first). **Import at least 5 years** if you validate VG; **3 years** is enough for EMA-only runs.

#### Forex — HistData.com (free 1-minute data)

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

#### Crypto — ccxt (live exchange history)

`ccxt` pulls 15-minute candles straight from an exchange (Binance by default; USDT pairs ≈ USD):

```powershell
.\.venv\Scripts\python.exe scripts/import_crypto_ccxt.py --years 4
# one symbol:  --symbol BTCUSD      different venue:  --exchange kraken
```

This pages back through `fetch_ohlcv` and writes `data/history/{SYMBOL}_m15.parquet`. No API key needed. Tickers not listed on the exchange (e.g. `BARUSD`) are skipped with a warning.

#### Then validate against the deep history

**Local (Windows):**

```powershell
# --days 0 skips the shallow MT5 download and uses the imported cache
# Defaults: EMA on trailing 3yr, VG on trailing 5yr; walk-forward 1yr train / 3mo OOS
$env:PYTHONUTF8=1; .\.venv\Scripts\python.exe scripts/run_validation.py --days 0
```

**Northflank (cloud, recommended for full A+B runs):** see [§2b — Validation on Northflank](#2b-validation-on-northflank). Four **shard jobs** run in parallel; a **merge job** writes `config/params.json`. Live trading still runs on **Windows + MT5** locally.

Import **≥ 5 years** of parquet if you run `--method both` or `visibility_geometric` (VG needs 5yr; EMA only needs 3yr). See [§3 — Where to edit validation settings](#where-to-edit-validation-settings) for all knobs.

---

### 2b. Validation on Northflank (the Hunger Games)

Heavy validation — **the Hunger Games** (MCPT gate + per-symbol bucket horse-race) — runs on **[Northflank](https://northflank.com)** (project **PRINCESSA**). This is **not** a custom Dockerfile you maintain — validation jobs **build from Git** with the **Heroku buildpack** (`requirements.txt`, Linux-safe, no MetaTrader5). Only the **`upload-help`** job uses a **public Alpine image** so you can copy parquet onto a persistent volume.

```
  PC: import parquet → data/history/*.parquet
         │
         │  northflank upload (while upload-help is Running)
         ▼
  Volume quanthack-data  (/app/data/history)
         │
         ├─► validate-ema-forex      ──► shard_ema_forex.json
         ├─► validate-ema-crypto     ──► shard_ema_crypto.json     } parallel
         ├─► validate-vg-forex       ──► shard_vg_forex.json
         └─► validate-vg-crypto      ──► shard_vg_crypto.json
         │
         ▼
  validate-merge  ──► config/params.json  ──► download to PC → run_live.py
```

#### What runs where

| Step | Northflank job | Type | Run command |
|------|----------------|------|-------------|
| Upload parquet | **`upload-help`** | Job, **external image** `docker.io/library/alpine:3.19` | `sleep 3600` or `bash scripts/northflank/upload_help.sh` |
| EMA FX (7 pairs) | **`validate-ema-forex`** | Job, **Git** | `bash scripts/northflank/validate_ema_forex.sh` |
| EMA crypto (5) | **`validate-ema-crypto`** | Job, **Git** | `bash scripts/northflank/validate_ema_crypto.sh` |
| VG FX | **`validate-vg-forex`** | Job, **Git** | `bash scripts/northflank/validate_vg_forex.sh` |
| VG crypto | **`validate-vg-crypto`** | Job, **Git** | `bash scripts/northflank/validate_vg_crypto.sh` |
| Merge + horse-race | **`validate-merge`** | Job, **Git** | `bash scripts/northflank/merge_validation_shards.sh` |

Shard jobs use `--no-write` (JSON only). Only **merge** updates `params.json`. Scripts live under `scripts/northflank/`; merge logic in `scripts/merge_validation_shards.py`.

#### One-time setup

1. **Volume** `quanthack-data` (8 GB+). Mount on every validation job at **`/app/data/history`** (parquet + shard JSON). **`validate-merge` only:** also mount **`/app/config`** for `params.json`.
   - Parquet: `/app/data/history/*_m15.parquet`
   - Shard JSON: `/app/data/history/shards/shard_*.json` (auto-set by `scripts/northflank/_common.sh`)

2. **Git repo** on Northflank: `melaniepreen/final_quant_hack`, branch `main`.

3. **Validation jobs (Git):** buildpack stack `heroku/builder:24` — **no custom build command** (buildpack runs `pip install -r requirements.txt`). **Advanced → Buildpack runtime → Custom command** = shard script above. **Runtime variables:** `PYTHONUTF8=1`, `PYTHONPATH=src`. **Resources:** EMA shards `nf-compute-200` (2 vCPU / 4 GB); VG shards `nf-compute-400` (4 vCPU / 8 GB).

4. **Dependencies:** `requirements.txt` = Linux/Northflank. Local Windows + MT5: `pip install -r requirements-windows.txt`.

#### Upload history (PC → volume)

`upload-help` staying **Running** with quiet logs is normal — it does **not** upload by itself.

1. Start job **`upload-help`** (must be **Running**).
2. On your PC (Cursor terminal):

```powershell
northflank login
northflank upload job file `
  --projectId PRINCESSA `
  --job upload-help `
  --localPath "C:\Users\melan\OneDrive\Documents\quant-hack-mp\data\history\" `
  --remotePath "/app/data/history/"
```

3. Optional: **Shell access** on `upload-help` → `ls /app/data/history/` (expect `EURUSD_m15.parquet`, …).
4. **Terminate** `upload-help` when done (data stays on the volume).

#### Run validation

1. **Push** code: `git push final_quant_hack main` (or your remote).
2. **Rebuild** each Git job (Builds → Rebuild) so it picks up the latest commit — **Run alone reuses an old image**.
3. Run all **four shard jobs** in parallel; wait until each shows **Finished**.
4. Run **`validate-merge`**; download `config/params.json` to your PC.

#### Logs — success vs failure

| Log | Meaning |
|-----|---------|
| `(dir=…/history, N parquet file(s))` with N > 0 | History mounted correctly |
| `insufficient_data (0 bars)` | Volume empty or not mounted — re-upload |
| `python: command not found` | Rebuild after pushing latest `scripts/northflank/` (uses CNB launcher + `python3`) |
| `Finished`, exit code 0, shard path in logs | Shard job OK |
| Merge writes N symbols to `params.json` | Ready for live on Windows |

See also `scripts/run_validation_northflank.sh` (single-job preset) and `docs/SPONSOR_SETUP.md`.

---

### 3. The Validation Engine (the most important part)

`src/quanthack/backtest/mcpt.py` + `scripts/run_validation.py`

Every bucket — present or future — follows the same **Hunger Games** contract: **optimise on development data → MCPT → walk-forward → write survivors to `"validated"`**. Live trading never runs a bucket that failed the gate.

#### Strategy buckets (A / B / C)

| Bucket | `method` id | Status | Idea | Development data | Optimiser selects |
|--------|-------------|--------|------|------------------|-------------------|
| **A** | `ema` | **Live** | One-sided EMA mean-reversion | Trailing **3 yr** M15 (default), e.g. 2022–2026 | Best **λ** (`LAM_GRID`) |
| **B** | `visibility_geometric` | **Live** | VG-Regime (HVG degree → trend vs fade) | Trailing **5 yr** M15 (default) | Best **(window, threshold)** |
| **C** | *user-defined* e.g. `donchian`, `custom_*` | **Future / plug-in** | User strategy — e.g. **Donchian breakout**, patterns, **offline-trained NN** (frozen weights live) | Your import window (typ. **2022–2026**) | Best lookback / channel / pattern params / checkpoint |

**How to test any model (today vs future):**

1. Import or point at M15 parquet under `data/history/` (2022–2026 or longer).
2. Implement Bucket **C** as: `{id}_mcpt.py` (4-stage gate) + `{Id}Expert` in `agents/` + dispatch branch in `pipeline.py` on `validated[sym]["method"]`.
3. Run `run_validation.py --method <id>` (or extend `--method both` to multi-bucket horse-race).
4. Survivors merge into `params.json`; live reads `"method"` — **no bypass without `--force`**.

CLI today: `--method ema | visibility_geometric | both` (A vs B horse-race). **`donchian`** is reserved in the CLI for an early **Bucket C** example when `donchian_mcpt` is present.

**Validated-only gate (live):** If `"validated"` is non-empty, `run_live.py` / `pipeline.py` **skips every symbol not listed**. For each listed symbol, `"method"` chooses the expert (A/B/C). The gate does **not** hard-code EMA — it only admits symbols that passed offline MCPT for whatever bucket won. Empty `"validated"` ⇒ stand aside (unless `--force`, which defaults to Bucket A params).

#### Where to edit validation settings

Use this table when you want to change how much history is tested, how walk-forward rolls, or how strict the gate is.

| What you want to change | Where to edit | Default |
|-------------------------|---------------|---------|
| **Trailing history — EMA** (how far back EMA is validated) | CLI `--ema-history-years` in `scripts/run_validation.py`, or `scripts/run_validation_northflank.sh` | **3** calendar years |
| **Trailing history — VG** (how far back visibility-graph is validated) | CLI `--vg-history-years` | **5** calendar years |
| **Walk-forward train window** (re-optimise params on each fold) | CLI `--train-years` (or bar override `--train`) | **1** year |
| **Walk-forward OOS step** (unseen window per fold) | CLI `--step-years` (or bar override `--step`) | **0.25** yr (~3 months) |
| **Cap both strategies to N bars** (ignores year flags) | CLI `--max-bars` | off |
| **MCPT permutation counts** | CLI `--insample-perm`, `--wf-perm` | 200 / 100 |
| **Which buckets to run** | CLI `--method ema \| visibility_geometric \| both` (+ future ids) | `both` (A vs B horse-race) |
| **Finals gate thresholds** (CPCV P+, PBO, DSR, FDR α) | `config/defaults.yaml` → `finals.gate` | P+ ≥ 0.80, PBO < 0.10, DSR > 0.5 |
| **CPCV split geometry** (groups, test groups, embargo) | `config/defaults.yaml` → `validation` | 8 groups, 2 test, 1% embargo |
| **EMA λ search grid** | `src/quanthack/backtest/mcpt.py` → `LAM_GRID` | `{0.02 … 0.30}` |
| **VG (window, threshold) grid** | `src/quanthack/backtest/visibility_mcpt.py` → `WINDOW_GRID`, `THRESHOLD_GRID` | windows 32/48, thresholds 0.45/0.55 |
| **VG live fallbacks** (only when gate bypassed) | `config/defaults.yaml` → `visibility_geometric.default_window` / `default_threshold` | 48 / 0.50 |
| **Northflank shard scripts** | `scripts/northflank/validate_*.sh`, `merge_validation_shards.sh` | EMA 3yr / VG 5yr per shard |
| **Northflank upload job** | Job **`upload-help`** + `scripts/northflank/upload_help.sh` | Alpine image; CLI upload to volume |
| **Northflank / CI preset (single job)** | `scripts/run_validation_northflank.sh` | `--fast`, `--ema-history-years 3`, `--vg-history-years 5` |
| **CLI defaults (permanent)** | `scripts/run_validation.py` → `parser.add_argument(..., default=…)` near `main()` | see `--help` |

**Two different “training” concepts:**

1. **History window** (`--ema-history-years`, `--vg-history-years`) — total trailing M15 bars fed into validation. EMA uses 3yr; VG uses 5yr because the graph needs more regime samples.
2. **Walk-forward train window** (`--train-years`, `--step-years`) — *inside* that history, how long each in-sample re-optimisation window is and how much unseen data follows (default 1yr train → 3mo OOS, repeated).

**Typical commands:**

```powershell
# Both buckets, defaults (3yr EMA / 5yr VG, 1yr WF train, 3mo WF step):
$env:PYTHONUTF8=1; .\.venv\Scripts\python.exe scripts/run_validation.py --days 0

# Explicit overrides:
$env:PYTHONUTF8=1; .\.venv\Scripts\python.exe scripts/run_validation.py --days 0 `
  --ema-history-years 3 --vg-history-years 5 --train-years 1 --step-years 0.25

# See all flags:
$env:PYTHONUTF8=1; .\.venv\Scripts\python.exe scripts/run_validation.py --help
```

Survivors land in `config/params.json` under `"validated"` — that file is **output**, not input for training windows. Each entry includes `"method": "ema" | "visibility_geometric" | <future id>`. Horse-race picks highest walk-forward PF among buckets that passed. Live dispatches: **A** → `EMAExpert`, **B** → `VisibilityExpert`, **C** → your expert when wired. Nothing outside `"validated"` trades (unless `--force`).

A strategy is only trusted if it survives **all four** stages, in order (same template for every bucket):

| Stage | What it answers | Method |
|------|------------------|--------|
| 1. In-sample optimisation | What are the best params on history? | Grid-search bucket params (A: λ; B: window/threshold; C: your grid) |
| 2. In-sample MCPT | Is that edge real, or curve-fit to noise? | Re-optimise on N shuffled copies of the data; p = fraction of shuffles that beat the real edge |
| 3. Walk-forward test | Does it work on *unseen* data? | Re-optimise on a rolling **1-year** window, trade the next **~3 months**, repeat; measure OOS profit factor |
| 4. Walk-forward MCPT | Is the OOS result significant? | Permute the unseen region, re-run the whole walk-forward N times, compute a p-value |

**Pass criteria:** in-sample p ≤ 0.05 **AND** walk-forward p ≤ 0.05 **AND** walk-forward profit factor > 1.

#### Why permutation testing?

Shuffling the bar-to-bar returns destroys serial structure while keeping the return distribution identical. A strategy with a genuine edge relies on that serial structure, so it should perform far worse on the shuffles. If the real edge isn't better than ~95% of random shuffles, it is noise and we refuse to trade it.

#### The strategies being tested

**Bucket A (EMA):** one-sided EMA mean-reversion — long when EMA sits above price, short when below. **Bucket B (VG-Regime):** HVG degree → trend-follow or mean-revert (§4b). **Bucket C:** your rule, same MCPT shell. Live experts mirror the backtest for whichever `"method"` won validation — no drift between offline and live.

#### Running it

```powershell
$env:PYTHONUTF8=1; .\.venv\Scripts\python.exe scripts/run_validation.py --days 0
# Useful flags (full list: --help; see §3 "Where to edit validation settings"):
#   --ema-history-years 3 --vg-history-years 5   trailing history per bucket
#   --train-years 1 --step-years 0.25              walk-forward train / OOS step
#   --forex-only            FX pairs only
#   --bars 20000            how many M15 bars to pull from MT5 (when not using --days 0)
#   --insample-perm 200 --wf-perm 100   permutation counts
#   --symbol EURUSD         one symbol
#   --no-write              report only, don't touch params.json
```

---

### 4. Bucket A — EMA Expert (`method: ema`)

`src/quanthack/agents/stable_expert.py` (`EMAExpert`)

```
forecast = EMA(close, lambda)          # one-sided, uses only past + current bars
side     = "buy" if forecast > price else "sell"
```

λ per symbol comes from the validation result in `params.json`. If a symbol has no validated λ (and you bypass the gate), it falls back to `ema_lambda_default` (0.10 in `config/defaults.yaml`).

Only one-sided EMAs are used — never centred / two-sided MAs, which need future bars and are invalid for live forecasting (Hyndman).

---

### 4b. Bucket B — VG-Regime Trader (`method: visibility_geometric`)

**Concrete name:** **VG-Regime Trader (VGRT)** — the live class is `VisibilityExpert`; validation bucket id is `visibility_geometric`.

**Academic lineage:** The graph construction follows the **horizontal visibility graph (HVG)** of Lacasa et al. (2008), which maps a univariate series to a graph whose topology reflects periodic, random, or fractal structure. Gregnanin et al. (2026) propose the **Time-Geometric model** — visibility graphs fed into graph neural networks for *forecasting* — and show statistically significant gains on financial series ([arXiv:2605.21192v1](https://arxiv.org/abs/2605.21192)). **This repo does not run their GNN forecaster live.** We adapt the *geometric regime idea* into a deterministic, profitability-gated rule that survives the same 4-stage MCPT as EMA.

| Paper | Role here |
|-------|-----------|
| Lacasa, Luque, Ballesteros, Luque & Nuño (2008), *PNAS* — visibility graphs | HVG adjacency on each M15 price window (`visibility_graph.py`) |
| Gregnanin, De Smedt, Gnecco & Parton (2026), arXiv:2605.21192 — Time-Geometric model | Motivation: geometry of the series carries signal beyond pure time-lags; we use HVG degree as a lightweight regime feature instead of a GNN head |

#### Signal (live = backtest)

On each bar, take the trailing **window** of closes (validated grid: 32 or 48 bars ≈ 8–12 h on M15). Build the HVG and compute **normalised average degree** (mean node degree ÷ \((n-1)\)).

```
degree_norm = mean_adjacency_degree / (window - 1)

if degree_norm >= threshold:   # "structured seas" — periodic / trending geometry (Lacasa: regular-like graph)
    regime = trend
    side   = buy if price > price[-9] else sell    # ~2 h momentum, sail with the swell
else:                          # "choppy seas" — random-like graph
    regime = mean_revert
    side   = buy if price < mean(window) else sell # fade the stretch
```

`threshold` and `window` come from validation (`params.json` → `"window"`, `"threshold"`), not from an LLM or online learner.

#### Validation (`visibility_mcpt.py`)

Same four stages as EMA, different parameter grid:

| Stage | VG-Regime |
|-------|-----------|
| 1. In-sample optimise | Grid \((window, threshold)\) ∈ `{32,48} × {0.45,0.55}`, maximise profit factor |
| 2. In-sample MCPT | 200 permutations (default), same p ≤ 0.05 gate |
| 3. Walk-forward | Re-optimise \((window, threshold)\) on each train window, trade OOS |
| 4. Walk-forward MCPT | 100 permutations (default) on OOS region |

With `--method both`, symbols where **both** buckets pass the gate enter a **horse-race**; the bucket with higher walk-forward PF is written to `"validated"` with `"method": "visibility_geometric"` or `"method": "ema"`. Live `pipeline.py` dispatches on that field.

```powershell
# Validate both buckets (slow — visibility is O(window²) per bar in full adjacency mode):
$env:PYTHONUTF8=1; .\.venv\Scripts\python.exe scripts/run_validation.py --days 0 --method both

# Visibility bucket only (uses trailing 5yr by default):
$env:PYTHONUTF8=1; .\.venv\Scripts\python.exe scripts/run_validation.py --days 0 --method visibility_geometric --symbol EURUSD --no-write
```

**Honest scope note:** Gregnanin et al. evaluate **forecast accuracy** with GNNs; we evaluate **tradable P&amp;L after costs** on 15m bars with a simplified degree→regime rule. Treat VGRT as a geometry-inspired *trading* hypothesis validated by MCPT, not a reproduction of the Time-Geometric forecaster.

---

### 4c. Bucket C — Custom strategies (future / plug-in)

**Purpose:** Let anyone test a **strategy idea** on the same development pipeline (2022–2026 M15 history, optimiser, 4-stage MCPT, finals guards) without forking the live loop.

**Examples (not all implemented today):**

| Idea | Optimiser might search | Live expert |
|------|------------------------|-------------|
| Donchian breakout | Channel lookback, SMA regime filter | `DonchianExpert` (CLI: `--method donchian` when module present) |
| Pattern / rule you define | Thresholds, windows, filters | Your `CustomExpert` |
| Neural network | Train offline on 2022–2026; validate frozen weights on walk-forward P&amp;L | `NNExpert` loading checkpoint from `validated` |

**Contract for Bucket C:**

1. **Backtest module** — `src/quanthack/backtest/<id>_mcpt.py`: grid/opt → `strategy_returns` → same 4 MCPT stages as A/B.
2. **Live agent** — `src/quanthack/agents/<id>_expert.py`: identical rule to backtest (no train-at-runtime).
3. **Manifest** — `"validated"[SYMBOL] = { "method": "<id>", ...params }`.
4. **Pipeline** — branch in `run_cycle_for_symbol` on `method == "<id>"`.

Bucket C models still **must pass the validated-only gate**; the gate only checks membership in `"validated"`, not which bucket won.

---

### 5. Position Sizing — Fixed Fractional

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

### 6. Execution Layer

`src/quanthack/execution/mt5_client.py`

- **Order submission** — `TRADE_ACTION_DEAL` with ATR-based SL/TP.
- **Filling-mode auto-retry** — tries FOK → IOC → RETURN, caches the first one the broker accepts per symbol (fixes `retcode=10030` on metals/crypto).
- **No position stacking** — `has_open_position(symbol)` skips a new order if this bot already holds one for that symbol; exits are handled by each position's TP/SL.
- **Volume clamping** — rounds lot size to the broker's `volume_step`, caps at `volume_max`, floors at `volume_min`.

---

### 7. Round-End Feedback (reports only — no parameter tuning)

Triggered at Ctrl+C or at the 10 PM daily round rollover:

```
trade_log.json  ──►  MT5 closed-deal P&L merged in
                ──►  Claude (optional)     ──►  params.json "last_round_summary"
                ──►  Nemotron (optional)   ──►  params.json "last_round_report"
                ──►  Pydantic AI daily PDF ──►  Desktop daily_report_YYYY-MM-DD_*.pdf
                      (ALL data/trade_logs/ + trader persona reflections; Logfire span daily_report_agent)
                ──►  traced to Logfire
```

Neither LLM changes λ, sizing, or which symbols trade. Strategy parameters come **only** from `run_validation.py`. Nemotron/Claude keys are optional — each path falls back to a deterministic local report if the API is missing or times out.

The daily PDF uses a **Pydantic AI Agent** (`DailyRoundReport` schema) fed by typed `DailyReportKPIs` — cumulative stats over every historical trade log, plus a mock trader persona (`DAILY_REPORT_TRADER_NAME`, default `Morgan Chen`) who reflects on discipline and tomorrow's improvements.

After validation, `run_validation.py` can also emit an optional **pre-live briefing** (`data/backtests/pre_live_briefing_*.json`) narrated by Nemotron over the gate KPIs.

---

### 8. Circuit Breaker

`src/quanthack/risk/circuit_breaker.py`

If equity drops below `STARTING_EQUITY - MAX_DRAWDOWN_USD` ($1 M − $100 K = $900 K), all routing is bypassed and `FallbackAgent` (EURCHF, SMA k=20, fixed 0.01 lots) takes over — capital preservation only, no API calls.

---

### 9. How to Run

#### Ops UI (Windows — recommended entry point)

Same machine as MT5. Opens the Tkinter ops console (see top of this README):

```powershell
pip install pydantic-ai fpdf2
$env:DAILY_REPORT_TRADER_NAME="Morgan Chen"   # optional persona for daily PDF
$env:PYTHONUTF8=1; .\.venv\Scripts\python.exe scripts/run_ops_agent.py
```

Use the console for Hunger Games validation (local or Northflank shards via `run_all_validation.py`), live `--demo` / live, emergency close-all, and daily report PDF. **Do not** run `run_ops_agent.py` on Northflank — no display server and no MT5 there.

#### Local (Windows + MT5)

```powershell
# 0. Pre-flight (no API/token cost; verifies every layer)
$env:PYTHONUTF8=1; .\.venv\Scripts\python.exe scripts/smoke_test.py

# 0b. Install deps (includes MetaTrader5 — not used on Northflank)
pip install -r requirements-windows.txt

# 1a. Import deep history (see section 2): crypto via ccxt, forex via HistData
.\.venv\Scripts\python.exe scripts/import_crypto_ccxt.py --years 5
.\.venv\Scripts\python.exe scripts/import_histdata.py --input-dir "C:\path\to\histdata_csvs"

# 1b. Validate locally (optional if using Northflank §2b)
$env:PYTHONUTF8=1; .\.venv\Scripts\python.exe scripts/run_validation.py --days 0

# 2. Dry-run live (no real orders)
.\.venv\Scripts\python.exe scripts/run_live.py --demo
```

#### Northflank validation (then live locally)

1. Import history on PC (step 1a above).
2. Follow [§2b — Validation on Northflank](#2b-validation-on-northflank): `upload-help` → four shard jobs → `validate-merge`.
3. Copy merged `config/params.json` to this repo.
4. Live on Windows:

```powershell
# 4. Live trading (real orders, validated symbols only)
.\.venv\Scripts\python.exe scripts/run_live.py
```

#### Other local commands

```powershell
# 3. Single cycle, then exit
.\.venv\Scripts\python.exe scripts/run_live.py --once --demo

# 5. Close all bot positions (preview first)
.\.venv\Scripts\python.exe scripts/close_all.py --demo
.\.venv\Scripts\python.exe scripts/close_all.py

# 6. Regenerate today's daily PDF (also runs on Ctrl+C stop)
pip install pydantic-ai fpdf2   # once — Agent + PDF output
$env:DAILY_REPORT_TRADER_NAME="Morgan Chen"   # optional mock trader persona
.\.venv\Scripts\python.exe scripts/run_daily_report.py
```

Other `run_live.py` flags: `--symbol X`, `--force` (bypass validated gate; uses EMA + default λ), `--forex-only`, `--crypto-only`, `--interval 15`, `--no-round-end`. Stop with **Ctrl+C** — the trade log is saved, round-end summary runs, and a **one-day PDF** lands on your Desktop (`daily_report_YYYY-MM-DD_*.pdf`) with executive summary, validation strategy, **historical trade roundup**, log insights, validated-bucket performance, **trader reflections**, next-day actions, and crypto/macro watchlist. Span `daily_report_agent` appears in Logfire when `LOGFIRE_TOKEN` is set.

Set `LIVE_TRADING=true` in `.env` for real orders; use `--demo` to force dry-run regardless.

---

### 10. Instruments in Scope

```
FX (7):     EURUSD  GBPUSD  USDJPY  USDCHF  AUDUSD  USDCAD  EURGBP
            (EURCHF excluded in instruments.yaml — persistent downtrend)
Metals (2): XAUUSD  XAGUSD   (commented out in instruments.yaml by default)
Crypto (5): BTCUSD  ETHUSD  SOLUSD  XRPUSD  BARUSD
```

Defined in `config/instruments.yaml`; MT5 names mapped in `MT5Client._build_symbol_map`.

---

### 11. Project Structure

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
│   ├── run_ops_agent.py      # Tkinter ops console (Windows only)
│   ├── run_all_validation.py # Hunger Games: all shards + merge (local trigger)
│   ├── run_daily_report.py   # Standalone daily PDF → Desktop
│   ├── run_validation.py     # 4-stage MCPT validation + edge selection
│   ├── import_crypto_ccxt.py # Pull 3–5y of 15m crypto candles via ccxt
│   ├── import_histdata.py    # HistData.com forex M1 → M15 history
│   ├── smoke_test.py         # Pre-flight architecture check (10 sections)
│   ├── close_all.py          # Emergency close-all positions
│   ├── extract_data.py       # Build parquet cache from training zip
│   └── test_mt5_connection.py
└── src/quanthack/
    ├── agents/
    │   ├── stable_expert.py   # EMAExpert — Bucket A
    │   ├── visibility_expert.py # VisibilityExpert — VG-Regime Trader (Bucket B)
    │   └── fallback.py        # Circuit-breaker fallback (EURCHF SMA)
    ├── backtest/
    │   ├── mcpt.py            # 4-stage MCPT + EMA walk-forward
    │   ├── visibility_mcpt.py # 4-stage MCPT + VG-Regime grid
    │   ├── visibility_graph.py # HVG adjacency + regime labels (Lacasa 2008)
    ├── data/
    │   ├── features.py        # rolling_vol, ATR, trend_slope, EMA
    │   └── loader.py          # Parquet → 15-min OHLCV bars
    ├── execution/
    │   └── mt5_client.py      # MT5 connect/submit/close
    ├── feedback/
    │   ├── round_end.py       # Claude round summary (report only)
    │   ├── daily_report.py    # Pydantic AI daily PDF + historical trades + trader persona
    │   ├── strategy_report.py # Nemotron post-round StrategyReport (optional)
    │   ├── validation_report.py # Nemotron pre-live briefing (optional)
    │   └── llm_routing.py     # Doubleword / NVIDIA Nemotron routing
    ├── ops/
    │   ├── agent.py           # Nemotron ops copilot (chat context)
    │   ├── tasks.py           # Validation / live / close / report runners
    │   └── ui.py              # Tkinter popup console
    ├── risk/
    │   ├── circuit_breaker.py
    │   ├── sizing.py          # FixedFractionSizer
    │   └── stops.py           # ATR-based SL/TP construction
    ├── config.py              # Settings (loads .env + YAML)
    ├── pipeline.py            # Orchestrates one cycle per symbol
    └── schemas.py             # Pydantic: OrderIntent, TradeResult, SizingDecision
```

---

### 12. Honest Caveats

- **Most symbols will not validate, and that is the point.** The system is designed to refuse to trade noise. If nothing passes, the honest answer is to stand aside, not to lower the bar.
- **Validation needs enough history.** Walk-forward needs `train + 2 × step` bars inside the trimmed history window. Defaults: EMA on **3yr**, VG on **5yr** trailing M15 (`--ema-history-years` / `--vg-history-years`). If a symbol fails with `insufficient_data`, import more parquet or lower `--train`/`--step` (see §3).
- **15-min bars were not validated in the source Time-Geometric paper** (Gregnanin et al., 2026 used their own horizons). The EMA and VG-Regime rules are adapted to M15 and gated by MCPT profitability, not forecast R².
- **No LLM in the trading loop.** Orders come only from validated EMA or VG-Regime params in `params.json`. Claude and Nemotron are **offline reporters** (round summary + typed strategy/pre-live/daily briefings). They do not pick symbols, λ, window, or lot size.
- **Re-run validation as history grows.** A symbol that fails on two weeks of data may pass on six months. Re-run `run_validation.py` regularly.

## License

No license file is present in this repository. Add one if you want others to use the code.
