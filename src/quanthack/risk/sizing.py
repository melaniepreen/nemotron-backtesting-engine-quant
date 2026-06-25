"""Position sizing — simple fixed-fractional risk.

Kelly sizing was removed: it amplifies estimation error, and with only a thin,
hard-won edge the Kelly fraction is dominated by noise in the win-rate estimate
(Chopra & Ziemba 1993). For a 4-day competition that rewards a steady return and
a shallow drawdown, a flat, predictable bet is both safer and easier to reason
about.

The rule here is the textbook fixed-fractional model: risk a constant fraction
of equity on every trade, sized off the stop distance.

    lots = (equity * risk_fraction) / (stop_distance_in_price * contract_value)

Because MT5 contract/pip values are not always available per symbol, we keep it
broker-agnostic: `default_lot` is the bet that risks `risk_fraction` of equity
at the `reference_sl_pct` stop distance, and we scale linearly with the actual
stop distance so a wider stop trades fewer lots and a tighter stop trades more.

Two no-trade guards remain (both cheap and protective of the Drawdown / Risk
Discipline score):
  - per-round drawdown budget: stop opening new risk after an intra-round loss
  - storm guard: stand aside when volatility blows out far beyond normal
"""

from __future__ import annotations

import logging
import statistics as st
from dataclasses import dataclass, field

from quanthack.config import Settings
from quanthack.schemas import OrderIntent, SizingDecision

logger = logging.getLogger(__name__)


def vol_target_scale(
    equity_returns_15m: list[float],
    target_std: float,
    window: int = 32,
    min_scale: float = 0.4,
    max_scale: float = 1.6,
) -> float:
    """Scale exposure to keep the std of 15-min EQUITY returns near `target_std`.

    The scored Sharpe is mean/std of 15-min account-equity returns, so the single
    highest-leverage live action is to stabilise the *denominator* — the realised
    volatility of the equity curve. When recent equity vol runs hot we trade
    smaller; when it runs cold we trade a little larger, always clamped so a single
    estimate can't blow up exposure. A smoother equity curve lifts both the
    non-annualised Sharpe (10%) and the drawdown rank (15%).
    """
    if target_std <= 0:
        return 1.0
    recent = equity_returns_15m[-window:] if len(equity_returns_15m) > 2 else []
    if len(recent) < 3:
        return 1.0
    realized = st.pstdev(recent)
    if realized <= 0:
        return 1.0
    return max(min_scale, min(max_scale, target_std / realized))


@dataclass
class SizingInputs:
    symbol: str
    rolling_vol: float
    entry: float
    sl_distance: float
    equity: float
    round_high_water: float
    # Recent 15-min account-equity returns r_t = (E_t - E_{t-1})/E_{t-1}; drives
    # the live Sharpe vol-targeter. Empty/short => neutral 1.0 scale.
    equity_returns_15m: list[float] = field(default_factory=list)


class FixedFractionSizer:
    """Risk a fixed fraction of equity per trade; stand aside in stress."""

    def __init__(self, settings: Settings):
        self.settings = settings
        cfg = settings.defaults.get("sizing", {})
        self.risk_fraction = float(cfg.get("risk_fraction", 0.01))
        self.reference_sl_pct = float(cfg.get("reference_sl_pct", 0.004))
        self.max_lot_multiple = float(cfg.get("max_lot_multiple", 2.0))
        self.min_lot_multiple = float(cfg.get("min_lot_multiple", 0.5))
        self.per_round_drawdown_fraction = float(cfg.get("per_round_drawdown_fraction", 0.04))
        self.storm_vol = float(cfg.get("storm_vol", 0.02))

        # FINALS profile (Section 6): the live 15-min-equity vol-targeter. These
        # only affect live sizing; they never touch the offline validation gate.
        fin = (settings.defaults.get("finals", {}) or {}).get("sizing", {}) or {}
        self.finals_active = settings.defaults.get("profile") == "finals_24h"
        self.vol_target_15m = float(fin.get("vol_target_15m_equity", 0.0010))
        self.vol_target_window = int(fin.get("vol_target_window", 32))
        self.vol_target_min_scale = float(fin.get("vol_target_min_scale", 0.4))
        self.vol_target_max_scale = float(fin.get("vol_target_max_scale", 1.6))
        if self.finals_active:
            # Finals uses a tighter drawdown cap (stand aside well before stop-out).
            self.per_round_drawdown_fraction = float(
                fin.get("per_round_drawdown_cap_pct", self.per_round_drawdown_fraction)
            )
            self.risk_fraction = float(fin.get("per_trade_risk_fraction", self.risk_fraction))

    def decide(self, order: OrderIntent, inp: SizingInputs) -> SizingDecision:
        diagnostics: dict = {"rolling_vol": round(inp.rolling_vol, 8)}

        def heave_to(reason: str) -> SizingDecision:
            logger.info("STAND-ASIDE %s: %s", inp.symbol, reason)
            return SizingDecision(
                action="heave_to", size=0.0, risk_fraction=0.0,
                reason=reason, diagnostics=diagnostics,
            )

        # Guard 1 — per-round drawdown budget (competition metrics reset daily).
        round_dd = 0.0
        if inp.round_high_water > 0:
            round_dd = max(0.0, (inp.round_high_water - inp.equity) / inp.round_high_water)
        diagnostics["round_drawdown"] = round(round_dd, 4)
        if round_dd >= self.per_round_drawdown_fraction:
            return heave_to(
                f"round drawdown {round_dd:.2%} >= budget {self.per_round_drawdown_fraction:.2%}"
            )

        # Guard 2 — storm: volatility far beyond normal. Survive, don't trade.
        if inp.rolling_vol > self.storm_vol:
            return heave_to(f"storm vol {inp.rolling_vol:.5f} > {self.storm_vol}")

        # Fixed-fractional size, scaled inversely by how wide the stop is vs the
        # reference. Wider stop -> fewer lots so the dollar risk stays constant.
        sl_pct = inp.sl_distance / inp.entry if inp.entry > 0 else self.reference_sl_pct
        sl_pct = max(sl_pct, 1e-6)
        scale = self.reference_sl_pct / sl_pct
        scale = max(self.min_lot_multiple, min(self.max_lot_multiple, scale))

        # FINALS: scale exposure toward the target 15-min equity volatility so the
        # equity curve stays smooth (better non-annualised Sharpe + shallower DD).
        vt_scale = 1.0
        if self.finals_active:
            vt_scale = vol_target_scale(
                inp.equity_returns_15m,
                target_std=self.vol_target_15m,
                window=self.vol_target_window,
                min_scale=self.vol_target_min_scale,
                max_scale=self.vol_target_max_scale,
            )
        scale *= vt_scale

        size = round(self.settings.default_lot * scale, 2)
        diagnostics["stop_scale"] = round(scale, 3)
        diagnostics["vol_target_scale"] = round(vt_scale, 3)
        diagnostics["sl_pct"] = round(sl_pct, 5)

        if size <= 0:
            return heave_to("size rounded to zero")

        return SizingDecision(
            action="trade", size=size, risk_fraction=self.risk_fraction,
            reason="fixed-fraction", diagnostics=diagnostics,
        )


# Backwards-compatible alias so existing imports keep working.
SizingRiskNode = FixedFractionSizer
