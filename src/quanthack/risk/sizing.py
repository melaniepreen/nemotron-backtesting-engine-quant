"""Sizing/Risk node — the "reefing, sea room, and heave-to" layer.

This sits between the experts (which decide *direction*) and order submission
(which needs a *survivable size*). It implements the survival half of the
"Trading in Two Waters" architecture:

  - Reefing:        volatility-scaled position sizing (cut sail in rough water)
  - Lee shore:      margin / liquidation-distance headroom checks
  - Heave-to:       a flat / no-trade branch when the correct move is no move
  - Kelly sizing:   fractional Kelly with shrinkage to tackle estimation risk

Estimation-risk handling (Lillo, Mazzarisi & Tsaknaki 2025; Chopra & Ziemba
1993): the Kelly fraction is dominated by error in the *edge* (the mean / win
probability), not the variance. We therefore (a) shrink the win-probability
estimate toward a conservative prior using a pseudo-count, and (b) bet only a
*fraction* of full Kelly (half-Kelly by default). Both make the bet robust to
mis-estimated inputs, which is the practical analogue of the paper's
"convex combination of two Kelly portfolios."
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

from quanthack.config import Settings
from quanthack.schemas import OrderIntent, SizingDecision

logger = logging.getLogger(__name__)


@dataclass
class SizingInputs:
    symbol: str
    regime: str
    confidence: float
    rolling_vol: float
    entry: float
    sl_distance: float
    equity: float
    round_high_water: float


class SizingRiskNode:
    """Translate a directional signal into a survivable size, or heave-to."""

    def __init__(self, settings: Settings):
        self.settings = settings
        cfg = settings.defaults.get("sizing", {})
        self.kelly_fraction = float(cfg.get("kelly_fraction", 0.5))
        self.baseline_risk_fraction = float(cfg.get("baseline_risk_fraction", 0.01))
        self.max_lot_multiple = float(cfg.get("max_lot_multiple", 5.0))
        self.min_edge = float(cfg.get("min_edge", 0.0))
        self.min_confidence = float(cfg.get("min_confidence", 0.55))
        self.prior_win_prob = float(cfg.get("prior_win_prob", 0.5))
        self.prior_strength = float(cfg.get("prior_strength", 20.0))
        self.target_vol = cfg.get("target_vol", {"stable": 0.0008, "volatile": 0.004})
        self.reef_floor = float(cfg.get("reef_floor", 0.2))
        self.storm_vol_multiple = float(cfg.get("storm_vol_multiple", 4.0))
        self.per_round_drawdown_fraction = float(cfg.get("per_round_drawdown_fraction", 0.04))
        self.stop_out_pct = float(cfg.get("stop_out_pct", 0.30))
        self.min_samples = int(cfg.get("min_samples", 10))
        self.edge_stats = settings.params.get("edge_stats", {})
        # Measured out-of-sample edge per symbol (from run_pnl_backtest.py).
        self.validated = settings.params.get("validated", {})

    # --- edge estimation (estimation-risk aware) ---------------------------

    def _payoff_ratio(self, symbol: str) -> float:
        """Measured win:loss payoff ratio for the symbol; fall back to RR ratio."""
        v = self.validated.get(symbol)
        if v and float(v.get("payoff_ratio", 0.0)) > 0:
            return max(float(v["payoff_ratio"]), 0.1)
        return max(self.settings.rr_ratio, 0.1)

    def _win_prob(self, symbol: str, regime: str, confidence: float) -> tuple[float, int]:
        """Shrunk win-probability estimate, MEASURED-edge first.

        Priority: validated OOS win rate > realized edge_stats > conservative
        prior. In all cases we shrink toward 0.5 with a pseudo-count so the thin
        samples behind a backtested edge cannot drive an oversized bet. Regime
        confidence is NOT used as a win probability (that was the old bug).
        """
        v = self.validated.get(symbol)
        if v and int(v.get("num_trades", 0)) >= self.min_samples:
            samples = int(v["num_trades"])
            wins = float(v["win_prob"]) * samples
        else:
            stats = self.edge_stats.get(symbol, {}).get(regime, {})
            wins = float(stats.get("wins", 0.0))
            losses = float(stats.get("losses", 0.0))
            samples = int(wins + losses)

        # Bayesian-style shrinkage toward the prior (tackles estimation risk).
        shrunk = (wins + self.prior_strength * self.prior_win_prob) / (
            samples + self.prior_strength
        )
        return max(0.0, min(1.0, shrunk)), samples

    def kelly_fraction_for(
        self, symbol: str, regime: str, confidence: float
    ) -> tuple[float, float, int]:
        """Return (fractional_kelly, full_kelly, samples)."""
        b = self._payoff_ratio(symbol)
        p, samples = self._win_prob(symbol, regime, confidence)
        q = 1.0 - p
        # f* = (b*p - q) / b = p - q/b
        full_kelly = p - q / b
        fractional = max(0.0, full_kelly) * self.kelly_fraction
        return fractional, full_kelly, samples

    # --- main decision -----------------------------------------------------

    def decide(self, order: OrderIntent, inp: SizingInputs) -> SizingDecision:
        diagnostics: dict = {}
        target_vol = float(self.target_vol.get(inp.regime, 0.001))

        fractional_kelly, full_kelly, samples = self.kelly_fraction_for(
            inp.symbol, inp.regime, inp.confidence
        )
        diagnostics.update(
            full_kelly=round(full_kelly, 4),
            fractional_kelly=round(fractional_kelly, 4),
            samples=samples,
            target_vol=target_vol,
            rolling_vol=round(inp.rolling_vol, 8),
        )

        def heave_to(reason: str) -> SizingDecision:
            logger.info("HEAVE-TO %s (%s): %s", inp.symbol, inp.regime, reason)
            return SizingDecision(
                action="heave_to",
                size=0.0,
                kelly_fraction=fractional_kelly,
                risk_fraction=0.0,
                reason=reason,
                diagnostics=diagnostics,
            )

        # Gate 1 — no edge: Kelly says bet nothing.
        if full_kelly <= self.min_edge:
            return heave_to(f"no edge (full_kelly={full_kelly:.3f})")

        # Gate 2 — ambiguous regime (boundary whipsaw): demand a confidence band.
        if inp.confidence < self.min_confidence:
            return heave_to(f"low confidence {inp.confidence:.2f} < {self.min_confidence}")

        # Gate 3 — storm: volatility far above the regime target. Stop and survive.
        if inp.rolling_vol > self.storm_vol_multiple * target_vol:
            return heave_to(
                f"storm vol {inp.rolling_vol:.5f} > {self.storm_vol_multiple}x target"
            )

        # Gate 4 — per-round drawdown budget (metrics reset each round at 10PM).
        round_dd = 0.0
        if inp.round_high_water > 0:
            round_dd = max(0.0, (inp.round_high_water - inp.equity) / inp.round_high_water)
        diagnostics["round_drawdown"] = round(round_dd, 4)
        if round_dd >= self.per_round_drawdown_fraction:
            return heave_to(
                f"round drawdown {round_dd:.2%} >= budget {self.per_round_drawdown_fraction:.2%}"
            )

        # --- Reefing: scale size down as realized vol exceeds the target -----
        reef_factor = 1.0
        if inp.rolling_vol > 0:
            reef_factor = min(1.0, target_vol / inp.rolling_vol)
        reef_factor = max(self.reef_floor, reef_factor)
        diagnostics["reef_factor"] = round(reef_factor, 3)

        # --- Lee shore: keep leverage low enough that the stop fires before a
        # margin stop-out. Shrink (don't hard-reject) if headroom is thin. -----
        sl_pct = inp.sl_distance / inp.entry if inp.entry > 0 else self.settings.max_sl_pct
        effective_loss = sl_pct * self.settings.max_leverage
        lee_factor = 1.0
        if effective_loss > 0:
            lee_factor = min(1.0, self.stop_out_pct / max(effective_loss, 1e-9))
        diagnostics["lee_factor"] = round(lee_factor, 3)

        # --- Translate Kelly fraction into a lot size --------------------------
        # default_lot is treated as the bet at `baseline_risk_fraction` of equity
        # at risk. We scale linearly by how much Kelly wants relative to that,
        # then apply the reefing and lee-shore multipliers.
        risk_fraction = fractional_kelly * reef_factor * lee_factor
        kelly_multiple = risk_fraction / max(self.baseline_risk_fraction, 1e-9)
        kelly_multiple = min(kelly_multiple, self.max_lot_multiple)

        size = self.settings.default_lot * kelly_multiple
        size = max(0.0, round(size, 2))
        diagnostics["risk_fraction"] = round(risk_fraction, 4)
        diagnostics["kelly_multiple"] = round(kelly_multiple, 3)

        if size <= 0:
            return heave_to("size rounded to zero after reefing/lee-shore")

        return SizingDecision(
            action="trade",
            size=size,
            kelly_fraction=fractional_kelly,
            risk_fraction=risk_fraction,
            reason="sized",
            diagnostics=diagnostics,
        )
