# Quanthack Trading System — Build Specification

**Purpose:** This document is a build-ready spec for an engineering agent (Cursor) to implement. It defines architecture, math, data contracts, and sponsor integrations for the Quanthack AI Trading Competition (4-day horizon, 15-min equity snapshots, 15 instruments: 8 FX, 2 metals, 5 crypto).

---

## 1. System Overview

A regime-routed multi-agent trading system:

```
                    ┌─────────────────────┐
                    │   Regime Agent       │
                    │   (Nemotron-3-Ultra)  │
                    │  vol classification  │
                    └─────────┬───────────┘
                  volatile ───┴─── stable
                    │                  │
          ┌─────────▼──────┐   ┌──────▼─────────┐
          │ Volatile Expert │   │ Stable Expert   │
          │ TG(TCN/Transf.) │   │ SMA→WMA→EMA     │
          │ (crypto, mostly)│   │ (FX, mostly)    │
          └─────────┬──────┘   └──────┬─────────┘
                    │ direction only   │
                    └────────┬─────────┘
                             ▼
                ┌────────────────────────────┐
                │  Stage 1.5 — Sizing/Risk    │
                │  • Fractional Kelly (edge)  │
                │  • Reefing (vol scaling)    │
                │  • Lee shore (margin head)  │
                │  • Heave-to (no trade) ─────┼──► stand aside
                └────────────┬───────────────┘
                             ▼ survivable size
                    OrderIntent (Pydantic)
                             ▼
                  Logfire (trace + validate)
                             ▼
              Claude API (round-end report + "my edge")
                             ▼
              Nemotron (re-tune regime thresholds,
                         EMA λ, GNN window size)
                             ▼
              Edge stats → next round's Kelly fraction
```

Routing is **per-instrument, per-cycle** — not a one-time assignment. An FX pair can flip to the volatile expert during a news event, and vice versa.

---

## 2. Stage 0 — Regime Agent

**Model:** Nemotron-3-Ultra (self-hosted, or via Northflank L4 GPU if local inference is required).

**Input features (per instrument, computed every cycle):**
- Realized volatility: rolling std-dev of returns over last 20 bars (NOT Sharpe ratio — Sharpe is an output metric for scoring, not a regime-detection input, since it requires returns you haven't generated yet)
- Trend slope: short EMA minus long EMA (regime hint, trending vs ranging)
- ATR (Average True Range) as secondary volatility confirmation

**Output:** `{instrument, regime: "volatile" | "stable", confidence}`

**Routing rule (default, tunable):**
- `regime = "volatile"` if rolling vol > pair-specific 70th percentile (estimated from training data, see Section 5)
- else `regime = "stable"`

**Build note for Cursor:** This is a classification call, not a generative one — keep the Nemotron prompt/schema minimal and deterministic. Log every regime decision (instrument, features, output) to Logfire.

---

## 3. Stage 1 — Volatile Expert (crypto-leaning)

**Source:** Gregnanin et al., "The Statistical Significance of the Inclusion of Graph Neural Networks in the Financial Time Series Forecasting Problem" (arXiv:2605.21192).

**Model choice — be precise, this matters:** The paper does **not** show "GNN beats baseline" universally. Statistically robust improvement (significant across RMSE/MAE/MAPE/MASE, all three horizons) only held for:
- `TG(TCN)` — Time-Geometric model with TCN backbone
- `TG(Transformer)` — Time-Geometric model with Transformer backbone

Build **both**, A/B them in backtest, ship whichever wins out-of-sample. Do not default to LSTM/GRU GNN variants — paper's own pairwise tests (Table 2) showed inconsistent/non-significant results there.

**Architecture (Section 4 of paper):**
1. **Time Component:** TCN or Transformer over feature matrix `Xt` (Close, Open, High, Low, Volume) → `X̃_TIME`
2. **Geometric Component:** Visibility graph (`ts2vg` package) over last `m` closes → adjacency matrix `At` → GCN layers → LSTM → `X̃_GRAPH`
3. **Fully Connected Component:** `X̃_TIME + X̃_GRAPH` (+ optional skip connection to raw `Xt`) → FC stack → prediction

**Critical adaptation — paper used DAILY bars, you have 15-MIN bars:**
- Use a **small `m`** (graph window) — start at m=20–40, not the paper's m=100, to control GCN compute and latency per decision cycle
- Treat the architecture as ported, not validated, at this timeframe. Backtest before trusting it live.

**Visibility graph algorithm (for Cursor to implement or import via `ts2vg`):**
Two points `(sᵢ*, i)` and `(sⱼ*, j)` are connected if every intermediate point `(sₖ*, k)` satisfies:
```
sₖ* < sⱼ* + (sⱼ* − sᵢ*) · (j−k)/(j−i)
```
Direction (undirected vs left-to-right) is a hyperparameter — paper found both used across different backbones (see Appendix C tables), so leave it tunable.

---

## 3.5 Stage 1.5 — Sizing/Risk Node (The Missing Piece)

**Source story:** *Trading in Two Waters* — "in calm water you optimize for return; in rough water you optimize for survival." The experts decide *what/which direction*; this node decides *how much*, or whether to trade at all. It is the reefing, sea-room, and heave-to half of the voyage.

**Sources for the math:** Ziemba & MacLean, *Using the Kelly Criterion for Investing* (2011); Lillo, Mazzarisi & Tsaknaki, *Tackling estimation risk in Kelly investing using options* (2025); Chopra & Ziemba (1993) on estimation error.

**Where it sits:** between each expert's directional signal and `OrderIntent`. Implemented in `src/quanthack/risk/sizing.py` as `SizingRiskNode`, wired in `pipeline.py` as the `Stage1_5_sizing` span.

### What it does

1. **Fractional Kelly sizing.** For a stop/target trade the payoff ratio `B = RR_RATIO` and the bet fraction is the Kelly log-optimal `f* = p − q/B`. We bet **half-Kelly** (`kelly_fraction: 0.5`) by default — full Kelly is "the most risky utility one should ever consider" and is growth-security dominated above `f*`.

2. **Estimation-risk handling (this is the key adaptation).** Kelly is dominated by error in the *mean/edge*, not variance (Chopra–Ziemba: errors in means matter ~20× more; ~100× for log investors). So we:
   - Shrink the win-probability `p` toward a conservative prior (`prior_win_prob: 0.5`) with a pseudo-count (`prior_strength: 20`). Low-sample edges cannot drive large bets.
   - Bet only a fraction of Kelly. This is the practical analogue of the options paper's robust "convex combination of two Kelly portfolios" — we cannot literally buy a European option on the MT5 spot instruments, so we approximate its estimation-risk robustness via shrinkage + fractional Kelly. (See honest caveat in Section 13.)

3. **Reefing (volatility scaling).** Size is multiplied by `min(1, target_vol / rolling_vol)`, floored at `reef_floor`. When the sea gets violent, cut sail.

4. **Lee shore (margin headroom).** If the stop distance × leverage approaches the `stop_out_pct` (0.30) margin stop-out, size is shrunk so the *stop* fires before a margin liquidation.

5. **Heave-to (no trade).** Returns `action="heave_to"` (no order) when: no Kelly edge (`f* ≤ 0`), regime confidence below `min_confidence` (anti-whipsaw band at the volatile/stable boundary), a storm (`rolling_vol > storm_vol_multiple × target`), or the per-round drawdown budget is exhausted.

### Per-round reset (competition rule)

Sharpe, Max Drawdown, and Risk Discipline reset at **10PM daily** at the start of each round (we are on round 2 of 5). The node tracks a **per-round high-water mark** and stops opening new risk once intra-round drawdown exceeds `per_round_drawdown_fraction` (4%). `run_live.py` detects the 10PM rollover, runs the round-end report for the finished round, and calls `pipeline.start_new_round()` to reset the high-water mark.

### Config

All knobs live under `sizing:` in `config/defaults.yaml`. Per-(symbol, regime) realized edge lives in `config/params.json` under `edge_stats`, refreshed each round-end.

---

## 4. Stage 2 — Stable Expert (FX-leaning)

**Source:** Hyndman, "Moving Averages" (2009).

**Critical constraint — read carefully before building:** Hyndman's paper covers **two-sided** centered MAs (smoothing, needs future data) and **one-sided** MAs (forecasting, uses only past data). **Only one-sided MAs are valid for live trading.** Do not implement 2×4 MA, Spencer, Henderson, or any centered/double moving average for the live signal — they require `y_{t+j}` for j > 0, which doesn't exist yet in live trading.

**Round-based escalation (per competition's 3 elimination rounds):**

| Round | Method | Formula | Purpose |
|---|---|---|---|
| Round 1 | SMA | ŷ = 1/(k+1) · Σ_{j=0}^{k} y_{t−j} | Baseline, establish noise floor |
| Round 2 | WMA | ŷ = Σ aⱼ y_{t−j}, Σaⱼ=1, front-loaded weights | Faster reaction, still smooth |
| Round 3 | EMA | aⱼ = λ(1−λ)^j | Most reactive; λ tuned from Rounds 1–2 logs |

**Before committing to this schedule:** backtest whether running EMA from Round 1 onward simply outperforms the escalation. Build both as selectable strategies; let backtest data decide, don't assume escalation has inherent value.

**λ selection:** Don't fit to a single decimal. Use a small discrete grid per pair, validated out-of-sample:
```
λ ∈ {0.05, 0.10, 0.15, 0.20}
```
Calmer pairs (EUR/CHF, USD/CHF) → bias toward low λ. Higher-beta pairs (GBP/USD) → may tolerate higher λ. Tune per-pair, not globally.

---

## 5. Backtesting Requirement (before live deployment)

You have **1 month of FX training data** (~2,000–2,900 15-min bars). Use it for:
1. **Parameter fitting** (k for SMA/WMA, λ for EMA) — split ~70/30 train/validation, grid search, pick by out-of-sample error, not in-sample fit
2. **Regime threshold calibration** — compute the 70th-percentile rolling-vol cutoff per pair from this data, this feeds Stage 0
3. **Round-schedule validation** — confirm SMA→WMA→EMA escalation actually beats flat EMA before committing
4. **Known-event check** — flag whether the training month contained major macro events (NFP, central bank decisions) that may not recur during the actual 4-day competition window; don't over-fit to one-off volatility spikes

No equivalent backtest dataset is confirmed for crypto in this conversation — if none exists, the volatile expert ships with wider/more conservative initial parameters and gets tuned live during Round 1 via the feedback loop (Section 6), explicitly treating Round 1 as a calibration period for that leg.

---

## 6. Stage 3 — Feedback Loop

```
OrderIntent + execution result
        → Pydantic validation
        → Logfire trace
        → (batch, per round-end) → Claude API summarization
        → Nemotron re-tuning of:
            - Stage 0 volatility percentile thresholds
            - Stage 2 λ per pair
            - Stage 1 GNN window size m (if latency issues observed)
        → Edge stats (NEW): per-(symbol, regime) realized win-rate with
          shrinkage → config/params.json `edge_stats` → next round's
          Stage 1.5 Kelly fraction
```

**Claude API call (per round-end report):** Summarize the round's trades, flagged anomalies, win/loss by regime, and realized Sharpe/drawdown — feed this structured summary (not raw logs) into Nemotron's next-round tuning prompt. Keep this a single, schema-constrained JSON output so Nemotron's input is deterministic.

**"Find my edge" (NEW):** `find_edge()` ranks every (symbol, regime) by its shrunk fractional-Kelly edge and surfaces the top combos as `my_edge` in the summary. This answers "where am I actually winning?" and is the input that most improves Kelly sizing next round. Realized P&L is pulled from MT5 closed-deal history (`MT5Client.closed_pnl`) at round-end; without it, edge cannot be computed (see Section 13).

---

## 7. Order Schema & Risk Discipline (both agents, shared)

```python
from pydantic import BaseModel, Field, field_validator
from typing import Literal, Optional
import logfire

logfire.configure()

class OrderIntent(BaseModel):
    symbol: str
    side: Literal["buy", "sell"]
    size: float = Field(gt=0)
    stop_loss: float = Field(gt=0)
    take_profit: Optional[float] = None
    regime: Literal["volatile", "stable"]
    model_used: str  # e.g. "TG(TCN)_m20", "EMA_lambda_0.15"
    round: int        # 1, 2, or 3 — for audit trail

    @field_validator("stop_loss")
    @classmethod
    def stop_must_protect(cls, v, info):
        # Enforce stop distance is sane vs 30x leverage cap and 30% stop-out level.
        # Reject orders where stop distance would breach margin call risk
        # before normal price action could trigger the stop.
        return v

logfire.instrument_pydantic()  # auto-trace every OrderIntent creation + validation failure
```

Every order — successful or rejected — should be traceable in Logfire. This is your strongest lever against the competition's **Risk Discipline (5%)** score component and protects against the kind of execution-layer bug that tanks Sharpe/MaxDD independent of strategy quality.

---

## 8. Sponsor Connectivity — What to Actually Wire Up

| Sponsor | What it's for | Integration point |
|---|---|---|
| **Anthropic API ($50 credit)** | Round-end report generation, regime summarization | Stage 3 — single `/v1/messages` call per round-end, JSON-schema-constrained output, model `claude-sonnet-4-6` |
| **Pydantic + Logfire ($50 credit)** | Type-safe `OrderIntent`, full execution tracing | `logfire.configure()` at startup; `logfire.instrument_pydantic()` for auto-tracing; tag spans by `regime` and `round` for round-end queries |
| **Doubleword (via Pydantic AI gateway / Logfire)** | Cheaper/faster inference for high-frequency Stage 0 regime calls | Route Stage 0 classification calls through Doubleword if Nemotron-Ultra latency is too high for 15-min cycle cadence; keep Stage 3 (low-frequency, high-stakes) on direct Claude API |
| **Northflank ($100 credit)** | 24/5 uptime for the live bot | Deploy the full pipeline (Stages 0–3) as a long-running service; a crash mid-round = frozen positions = uncontrolled drawdown, so prioritize this over local dev convenience early |
| **Dedicated L4 GPU** | Self-hosted Nemotron-3-Ultra inference | Only request if self-hosting Nemotron; not needed if using a hosted Nemotron endpoint or routing Stage 0 through Doubleword instead |
| **Cursor Ultra** | Implementation velocity | Use for backtesting script iteration and the build itself — not a strategy input |

### Logfire setup checklist for Cursor
1. `pip install logfire pydantic --break-system-packages`
2. `logfire.configure(token=<project_token>)` at process start
3. Wrap all three agent decision points (`Stage0_decision`, `Stage1_predict`, `Stage2_predict`) in `with logfire.span(...)` blocks tagged with `instrument`, `regime`, `round`
4. `logfire.instrument_pydantic()` once, globally, to auto-capture `OrderIntent` validation
5. At round-end, query Logfire for the round's spans, pass structured summary into the Claude API call (Section 6)

---

## 9. Build Order (suggested sequence for Cursor)

1. `OrderIntent` schema + Logfire wiring (Section 7) — do this first, everything else logs through it
2. Backtesting harness for Stage 2 (SMA/WMA/EMA grid search) using the 1-month FX data
3. Stage 2 live implementation (round-switchable strategy)
4. Stage 1 — implement `ts2vg` visibility graph + GCN + TCN/Transformer backbone (start with one backbone, add the second once the pipeline runs end-to-end)
5. Stage 0 regime classifier (can start as a simple percentile-threshold rule before adding Nemotron)
6. Stage 3 feedback loop (Claude API summarization → Nemotron re-tune)
7. Northflank deployment + uptime monitoring

---

## 10. Fallback Strategy — Circuit Breaker

**Trigger condition:** If any agent (A/B test variant, GNN expert, or MA expert) produces a **drawdown exceeding 100,000 USD notional** (10% of the 1,000,000 starting equity) on the live MT5 account, the system must **halt that agent immediately** and fall back to the simplest possible logic below. This is a hard circuit breaker, not a soft warning — implement it as code, not as a manual checklist.

**Fallback logic (EUR/CHF, simple buy-low/sell-high via SMA):**
- Compute a single SMA (e.g., k=20 bars, tune later — this is a fallback, not a strategy to optimize under pressure)
- `price < SMA → buy` (price is "low" relative to recent average)
- `price > SMA → sell` (price is "high" relative to recent average)
- No leverage beyond 1:5 in fallback mode regardless of competition's 30x cap — fallback's entire purpose is capital preservation, not performance
- Fixed, small position size — do not scale size based on conviction/confidence scores from the failed agent
- Stop-loss still mandatory via `OrderIntent` (Section 7) — fallback mode does not bypass risk discipline, it tightens it

**Implementation note for Cursor:** Build this as `FallbackAgent` — a separate, minimal class with no dependency on Nemotron, Claude API, or the GNN/MA experts. It must be able to run even if every other component (API keys, GPU, network calls to sponsors) fails. This is your last line of defense, so keep its dependency surface as close to zero as possible.

```python
class FallbackAgent:
    """Capital-preservation mode. No external API calls. No leverage beyond 1:5."""
    def __init__(self, symbol: str = "EURCHF", k: int = 20):
        self.symbol = symbol
        self.k = k

    def decide(self, prices: list[float]) -> OrderIntent | None:
        if len(prices) < self.k:
            return None
        sma = sum(prices[-self.k:]) / self.k
        current = prices[-1]
        side = "buy" if current < sma else "sell"
        return OrderIntent(
            symbol=self.symbol,
            side=side,
            size=0.01,  # fixed micro-lot, not scaled
            stop_loss=current * (0.995 if side == "buy" else 1.005),
            regime="stable",
            model_used="fallback_sma20",
            round=0,  # 0 reserved for fallback/circuit-breaker mode
        )
```

**Circuit breaker monitor (pseudocode, run every cycle):**
```python
if account_equity < (1_000_000 - 100_000):
    disable_agent(current_active_agent)
    activate(FallbackAgent(symbol="EURCHF"))
    logfire.warn("circuit_breaker_triggered", equity=account_equity)
```

---

## 11. MetaTrader 5 Integration

MT5's official Python API (`MetaTrader5` package) only works **on Windows**, or on Linux/Mac via Wine — confirm which environment your Northflank deployment uses before assuming this connects directly. If your trading infra is Linux-only (likely, given Northflank), you have two realistic paths:

**Path A — Direct (Windows host or Wine):**
```bash
pip install MetaTrader5 --break-system-packages
```
```python
import MetaTrader5 as mt5

mt5.initialize(
    path="C:/Program Files/MetaTrader 5/terminal64.exe",  # adjust to your install
    login=<your_account_number>,
    password=<your_password>,
    server=<broker_server_name>,  # e.g. "Quanthack-Server" or whatever the comp issues
)

# Submit an order built from your OrderIntent
def submit_order(order: OrderIntent):
    symbol_info = mt5.symbol_info(order.symbol)
    request = {
        "action": mt5.TRADE_ACTION_DEAL,
        "symbol": order.symbol,
        "volume": order.size,
        "type": mt5.ORDER_TYPE_BUY if order.side == "buy" else mt5.ORDER_TYPE_SELL,
        "sl": order.stop_loss,
        "tp": order.take_profit or 0.0,
        "deviation": 10,
        "magic": 20260621,
        "comment": order.model_used,
        "type_time": mt5.ORDER_TIME_GTC,
        "type_filling": mt5.ORDER_FILLING_IOC,
    }
    result = mt5.order_send(request)
    logfire.info("mt5_order_result", retcode=result.retcode, order=order.model_dump())
    return result
```

**Path B — Bridge service (recommended if your pipeline runs on Linux/Northflank):**
Run a thin Windows VM or Windows container with only the MT5 terminal + a small FastAPI wrapper around `MetaTrader5`, exposing `/order`, `/positions`, `/equity` endpoints. Your Linux-based agent pipeline calls this bridge over HTTP instead of importing `MetaTrader5` directly. This decouples your Nemotron/Claude/Logfire stack (which has no Windows dependency) from the one component that does.

**Credentials handling:**
- Never hardcode `login`/`password`/`server` in code that gets committed — load from environment variables or a secrets manager
- Add a `.gitignore` (see Section 13) before your first commit, not after

**Equity polling for the circuit breaker (Section 10):**
```python
account_info = mt5.account_info()
current_equity = account_info.equity
```
Poll this every cycle and feed it directly into the circuit breaker check — don't compute equity yourself from your own trade log, since slippage/swap/commission on the real MT5 account can diverge from your internal bookkeeping, and the breaker needs to react to the account's *actual* number.

---

## 12. Repo Hygiene — `.gitignore`

Add this at repo root **before the first commit**:

```gitignore
# Secrets / credentials
.env
*.env
secrets/
mt5_credentials.*

# Sponsor API keys
.anthropic_key
.logfire_token
.nemotron_key

# MT5 local files
*.ini
terminal64.exe
MQL5/

# Python
__pycache__/
*.pyc
.venv/
venv/

# Logs / local data
*.log
data/raw/
data/training/

# This README — keep placeholders only in git; put real credentials in .env
# (see .gitignore)
```

**Note:** this README currently has no real credentials — only placeholders (`<your_account_number>`, etc.). Store live secrets in `.env` (gitignored), not in this file.

---

## 13. Open Items / Honest Caveats to Carry Forward

- Neither source paper validates 15-minute-bar performance — both used daily data. Treat Round 1 live performance as calibration, not confirmation.
- No backtest dataset confirmed for crypto — volatile expert launches with conservative defaults.
- GNN model choice should remain A/B (TCN vs Transformer backbone) until backtest data picks a winner — don't hardcode one.
- SMA→WMA→EMA round escalation is a design choice, not a paper-derived recommendation — validate it beats flat EMA before relying on it.

### Honest caveats on the Stage 1.5 Kelly sizing node

- **The options paper's exact mechanism is NOT implemented, and cannot be here.** Lillo–Mazzarisi–Tsaknaki (2025) achieve estimation-risk robustness by adding a *European option* to the asset set and taking a convex combination of two Kelly portfolios. We trade FX/metals/crypto **spot** through MT5 — there is no option instrument in scope, so we cannot reproduce their construction literally. What we *did* take from the paper is its conclusion: Kelly is fragile to edge mis-estimation, so we robustify with (a) win-probability **shrinkage** toward a prior and (b) **fractional (half) Kelly**. That is a faithful adaptation of the principle, not the paper's specific option overlay. Calling it "the options method" would be dishonest; calling it "estimation-risk-robust fractional Kelly" is accurate.

- **Does Nemotron re-tuning the regime threshold help the Kelly estimation risk? Only indirectly, and it is NOT the main lever.** Kelly's dominant estimation error is in the **edge** (win probability / mean), not in the regime threshold (Chopra–Ziemba: mean errors dominate ~20:1, ~100:1 for log investors). Re-tuning the vol threshold changes *which expert fires*, which improves the *purity* of the regime the edge is estimated within — a second-order benefit. The first-order lever for Kelly is feeding **accurate realized per-(symbol, regime) win-rate and payoff** back into the edge estimate (the new `edge_stats` loop) and keeping the bet fractional. So: useful, but do not expect threshold re-tuning alone to fix Kelly sizing.

- **Edge requires realized P&L, which needs MT5 deal history.** The in-memory trade log only records order *acceptance*, not *outcome*. `closed_pnl()` reads MT5 closed-deal profit at round-end; it returns **per-symbol aggregate** P&L, so we attribute the symbol's net sign to its trades — an approximation. Per-order outcome attribution (matching each close to its open) would be more accurate and is a future improvement.

- **Default sizing can hit the 5× lot cap on confidence alone** when no `edge_stats` exist yet (early rounds). This is intentional but aggressive; lower `max_lot_multiple` or raise `prior_strength` in `config/defaults.yaml` if you want a more conservative Round 2.

- **Lot sizing is broker-agnostic and relative**, not a precise dollar-risk calc — `default_lot` is treated as the bet at `baseline_risk_fraction` of equity, scaled by the Kelly multiple. Precise dollar sizing would require per-symbol contract/pip-value specs from MT5.
