# MetaTrader 5 Integration Guide

Step-by-step guide to connect the Model to Market / AI Trading Competition agent stack to **MetaTrader 5 (MT5)** for execution and monitoring.

**Official MQL5 reference:** [MQL5 Programming for Traders](https://www.mql5.com/en/book)

---

## Overview

Three integration patterns (pick one primary, optionally combine):

| Pattern | Best for | Latency | Complexity |
|---------|----------|---------|------------|
| **A. Expert Advisor (MQL5)** | Self-contained strategy in MT5 | Lowest | Medium |
| **B. Python ↔ MT5 (`MetaTrader5` package)** | Agent loop in Python, orders via terminal API | Low | Low–Medium |
| **C. Hybrid EA + Python bridge** | Python signals + MQL5 execution | Low | Higher |

For this competition, **Pattern B or C** aligns with the Pydantic AI / Claude orchestrator. Use **Pattern A** for backup or blind-trading redundancy.

---

## Prerequisites

1. **MetaTrader 5 terminal** installed (macOS: MT5 for Mac, or Windows VM/Wine if needed)
2. **Competition demo/live account** logged in on the terminal
3. **Algo trading enabled:** Toolbar → **Algo Trading** button ON (green)
4. **Symbols visible:** Market Watch → show all whitelist symbols (EURUSD, XAUUSD, BTCUSD, etc.)
5. **Python 3.10+** (for Patterns B/C)

---

## Step 1 — Install and configure MT5

1. Download MT5 from your broker or [metatrader5.com](https://www.metatrader5.com/)
2. Log in with competition credentials
3. Open **Tools → Options → Expert Advisors**:
   - ✅ Allow algorithmic trading
   - ✅ Allow DLL imports (if using external libraries)
   - ✅ Allow WebRequest for listed URL (add your API/bridge URL if EA calls HTTP)
4. Open **Tools → Options → Charts** — set max bars if your MA/SA windows need history
5. Confirm each whitelist symbol opens a chart and shows live quotes

---

## Step 2 — Map competition symbols to MT5 names

Brokers append suffixes. Build a mapping file used by both Python and MQL5:

```python
# config/symbol_map.py
COMPETITION_SYMBOLS = [
    "AUDUSD", "EURCHF", "EURGBP", "EURUSD", "GBPUSD",
    "USDCAD", "USDCHF", "USDJPY",
    "XAGUSD", "XAUUSD",
    "BARUSD", "BTCUSD", "ETHUSD", "SOLUSD", "XRPUSD",
]

# Example — adjust after inspecting Market Watch in your terminal
MT5_SYMBOL_MAP = {
    "EURUSD": "EURUSD.a",
    "XAUUSD": "XAUUSD.a",
    "BTCUSD": "BTCUSD",
    # ...
}
```

In MT5: right-click symbol in Market Watch → **Specification** → note exact name, digits, lot step, min/max volume.

---

## Step 3 — Pattern B: Python agent → MT5 (recommended)

### 3.1 Install Python package

```bash
pip install MetaTrader5 pandas numpy
```

The `MetaTrader5` package talks to the **locally running terminal** — MT5 must be open and logged in.

### 3.2 Initialize connection

```python
import MetaTrader5 as mt5

if not mt5.initialize():
    raise RuntimeError(f"MT5 init failed: {mt5.last_error()}")

info = mt5.account_info()
if info is None:
    raise RuntimeError("Not logged in — open MT5 and log in first")

print(f"Connected: {info.login} balance={info.balance}")
```

### 3.3 Pull market data (LOB + history for MA/SA)

```python
import pandas as pd

symbol = "EURUSD.a"  # use mapped name
rates = mt5.copy_rates_from_pos(symbol, mt5.TIMEFRAME_M5, 0, 300)
df = pd.DataFrame(rates)
df["time"] = pd.to_datetime(df["time"], unit="s")

# LOB — last close / mid
lob = df["close"].iloc[-1]

# MA — EMA
df["ma_fast"] = df["close"].ewm(span=12).mean()
df["ma_slow"] = df["close"].ewm(span=26).mean()

# SA — simple average of last 20 closes
sa = df["close"].tail(20).mean()
```

Tick-level LOB:

```python
tick = mt5.symbol_info_tick(symbol)
lob = (tick.bid + tick.ask) / 2
```

### 3.4 Validate symbol and compute order volume

```python
sym_info = mt5.symbol_info(symbol)
if sym_info is None or not sym_info.visible:
    mt5.symbol_select(symbol, True)

# Risk-based sizing: 0.5% equity at stop distance
account = mt5.account_info()
risk_amount = account.equity * 0.005
# ... convert to lots respecting sym_info.volume_min, volume_step
```

### 3.5 Send order (with magic number for agent tracking)

```python
from MetaTrader5 import ORDER_TYPE_BUY, ORDER_TYPE_SELL, TRADE_ACTION_DEAL

request = {
    "action": mt5.TRADE_ACTION_DEAL,
    "symbol": symbol,
    "volume": 0.10,
    "type": ORDER_TYPE_BUY,
    "price": tick.ask,
    "sl": tick.ask - 0.0010,
    "tp": tick.ask + 0.0020,
    "deviation": 20,
    "magic": 20260621,  # unique agent ID
    "comment": "quant-agent cycle-42",
    "type_time": mt5.ORDER_TIME_GTC,
    "type_filling": mt5.ORDER_FILLING_IOC,
}

result = mt5.order_send(request)
if result.retcode != mt5.TRADE_RETCODE_DONE:
    raise RuntimeError(f"Order failed: {result.retcode} {result.comment}")
```

### 3.6 Reconcile positions each cycle

```python
positions = mt5.positions_get()
for p in positions or []:
    if p.magic == 20260621:
        print(p.symbol, p.volume, p.profit)
```

### 3.7 Shutdown

```python
mt5.shutdown()
```

---

## Step 4 — Pattern A: Expert Advisor in MQL5

Use when you want execution entirely inside MT5 (see MQL5 Book **Part 6** — automated trading).

### 4.1 Open MetaEditor

MT5 → **Tools → MetaQuotes Language Editor**

### 4.2 Create Expert Advisor

1. **File → New → Expert Advisor (template)**
2. Name: `QuantCompetitionAgent`
3. Save under: `MQL5/Experts/QuantCompetitionAgent.mq5`

### 4.3 EA skeleton with LOB / MA / SA

```cpp
//+------------------------------------------------------------------+
//| QuantCompetitionAgent.mq5                                        |
//+------------------------------------------------------------------+
#property copyright "Model to Market"
#property version   "1.00"

input double RiskPercent     = 0.5;
input int    MA_Fast         = 12;
input int    MA_Slow         = 26;
input int    SA_Period       = 20;
input double EntryThreshold  = 0.15;
input ulong  MagicNumber     = 20260621;

int OnInit()
  {
   return(INIT_SUCCEEDED);
  }

void OnTick()
  {
   // LOB
   double bid = SymbolInfoDouble(_Symbol, SYMBOL_BID);
   double ask = SymbolInfoDouble(_Symbol, SYMBOL_ASK);
   double lob = (bid + ask) / 2.0;

   // MA via built-in iMA handles (create in OnInit for efficiency)
   double ma_fast = /* iMA fast value */;
   double ma_slow = /* iMA slow value */;

   // SA — manual loop over last SA_Period closes
   double sa = 0;
   for(int i = 1; i <= SA_Period; i++)
      sa += iClose(_Symbol, PERIOD_M5, i);
   sa /= SA_Period;

   double trend = (ma_fast > ma_slow) ? 1.0 : -1.0;
   double stretch = (lob - sa) / sa;
   double signal = trend * stretch;

   if(signal > EntryThreshold)
      OpenPosition(ORDER_TYPE_BUY);
   else if(signal < -EntryThreshold)
      OpenPosition(ORDER_TYPE_SELL);
  }

// OpenPosition, risk sizing, position checks — see MQL5 Book Ch. 6
```

### 4.4 Compile and attach

1. Press **Compile** (F7) — fix errors using [MQL5 Book Part 2–4](https://www.mql5.com/en/book)
2. Drag EA onto chart of mapped symbol (e.g. EURUSD)
3. Enable **Allow Algo Trading** in EA settings
4. Confirm smiley face icon on chart (EA running)

### 4.5 Strategy Tester (optional)

**View → Strategy Tester** — backtest on M5 history before live paper trading (Book **Part 6**, tester chapter).

---

## Step 5 — Pattern C: Hybrid Python + EA bridge

When the **Claude/Pydantic agent runs in Python** but you want **MQL5 execution**:

### Architecture

```
Northflank worker (Python agent)
        │ HTTP / Redis / file drop
        ▼
Local mt5-bridge.py OR MQL5 EA with WebRequest
        ▼
MetaTrader 5 order_send
```

### Option C1 — Python writes signal file; EA reads

1. Python writes `MQL5/Files/signal.json`:
   ```json
   {"symbol":"EURUSD.a","side":"buy","confidence":0.72,"sl":1.0850,"tp":1.0920}
   ```
2. EA on timer (`OnTimer`) reads file, validates, executes, deletes file
3. Reference: MQL5 Book **Part 7** — file I/O, WebRequest

### Option C2 — REST bridge

1. Deploy small FastAPI on Northflank (`/signal`, `/health`)
2. EA uses `WebRequest()` to POST fills confirmation back
3. Add bridge URL to MT5 **Tools → Options → Expert Advisors → Allow WebRequest**

---

## Step 6 — Wire agent loop to MT5

Align with `.cursor/skills/quant-trading-competition/SKILL.md` runbook:

```
every cycle (e.g. 5 min):
  1. mt5.account_info() + positions_get()     → review
  2. optional RAG macro overlay                 → research
  3. compute LOB, MA, SA per whitelist symbol   → decide
  4. risk manager validates size/exposure       → risk-check
  5. Logfire span + agent_notes markdown        → log
  6. mt5.order_send() / position close          → execute
  7. reconcile positions vs expected state
```

---

## Step 7 — Risk and compliance in MT5

| Control | Python | MQL5 |
|---------|--------|------|
| Whitelist only | Check symbol in map before order | `#ifdef` or string compare in EA |
| Max positions | Count `positions_get()` | `PositionsTotal()` loop |
| Magic number | Filter by magic | `input ulong MagicNumber` |
| Stop loss always | Set `sl` in request | `OrderSend` with SL |
| Leverage cap | Compute notional vs equity | `AccountInfoDouble(ACCOUNT_MARGIN_FREE)` |

---

## Step 8 — Observability

1. **Logfire:** log every `order_send` result, retcode, symbol, signal JSON
2. **MT5 Journal:** Experts tab for EA prints
3. **Comments field:** embed cycle ID in order comment for audit
4. **Daily export:** `mt5.history_deals_get()` → CSV for Sharpe/drawdown tracking

---

## Step 9 — Deployment topologies

### Local development (Cursor)
MT5 + Python on same machine → `MetaTrader5.initialize()` works natively.

### Northflank worker + local MT5
Worker generates signals → webhook to home machine running `mt5-bridge.py` → MT5 executes. Use secure tunnel (Tailscale/Cloudflare) — **never expose MT5 bridge publicly without auth**.

### Cloud-only (competition API)
If API is primary, use MT5 as **mirror/backup** channel — keep signal logic identical in `src/signals/`.

---

## Step 10 — Troubleshooting

| Issue | Fix |
|-------|-----|
| `initialize()` failed | MT5 not running or not logged in |
| `symbol not found` | Run `symbol_select()`; check suffix map |
| `invalid volume` | Round to `volume_step` |
| `trade disabled` | Algo Trading off or market closed |
| `unsupported filling mode` | Query `symbol_info.filling_mode`; set IOC/FOK/RETURN |
| EA not trading | Check Experts tab; enable auto trading; verify `OnTick` fires |
| Python vs EA mismatch | Single source of truth in `src/signals/`; generate MQL5 from same params |

---

## MQL5 Book reading order (for agents)

1. **Part 1** — MetaEditor, project structure
2. **Part 4** — Built-in functions (`SymbolInfo`, `OrderSend`, indicators)
3. **Part 5** — Indicators and charts
4. **Part 6** — Expert Advisors, events (`OnTick`, `OnTimer`), Strategy Tester
5. **Part 7** — Python integration, WebRequest, files

Download: [MQL5 Algo Book PDF](https://www.mql5.com/en/book) (link on book page)

---

## Next steps in this repo

1. Add `config/symbol_map.py` after inspecting your broker's Market Watch
2. Implement `src/signals/lob_ma_sa.py` per `references/algorithm-signals.md`
3. Implement `src/execution/mt5_client.py` wrapping steps 3.2–3.7
4. Optional: `mql5/Experts/QuantCompetitionAgent.mq5` for hybrid bridge
5. Log every cycle to Logfire before enabling live paper trading

---

## Related files

- Agent mission: `.cursor/skills/quant-trading-competition/SKILL.md`
- Signal math: `.cursor/skills/quant-trading-competition/references/algorithm-signals.md`
- Competition rules: `.cursor/skills/quant-trading-competition/references/competition-rules.md`
