"""Main trading pipeline — orchestrates one 15-minute cycle."""

from __future__ import annotations

import logging
from typing import Any

import pandas as pd

from quanthack.agents.regime import build_regime_classifier
from quanthack.agents.stable_expert import StableExpert
from quanthack.agents.volatile_expert import VolatileExpert
from quanthack.config import Settings, configure_logfire
from quanthack.data.features import add_features
from quanthack.execution.mt5_client import MT5Client
from quanthack.risk.circuit_breaker import CircuitBreaker
from quanthack.risk.sizing import SizingInputs, SizingRiskNode
from quanthack.schemas import OrderIntent, RegimeFeatures, TradeResult

logger = logging.getLogger(__name__)


class TradingPipeline:
    def __init__(self, settings: Settings, use_nemotron: bool = False):
        self.settings = settings
        configure_logfire(settings)
        self.mt5 = MT5Client(settings)
        self.regime_classifier = build_regime_classifier(settings, use_nemotron=use_nemotron)
        self.stable_expert = StableExpert(settings)
        self.volatile_expert = VolatileExpert(settings)
        self.sizing_node = SizingRiskNode(settings)
        self.circuit_breaker = CircuitBreaker(settings)
        self.trade_log: list[dict[str, Any]] = []
        # Per-round high-water mark for the drawdown budget (resets each round).
        self.round_high_water: float = settings.starting_equity
        # Symbols with proven out-of-sample edge (from run_pnl_backtest.py). When
        # non-empty, ONLY these are traded, each routed to its validated rule.
        self.validated: dict[str, Any] = settings.params.get("validated", {})

    def start_new_round(self, equity: float | None = None) -> None:
        """Reset per-round risk state (competition metrics reset 10PM daily)."""
        self.round_high_water = equity or self.settings.starting_equity
        logger.info("New round: reset high-water mark to %.2f", self.round_high_water)

    def connect(self) -> None:
        self.mt5.initialize()

    def disconnect(self) -> None:
        self.mt5.shutdown()

    def _bars_from_mt5(self, symbol: str) -> pd.DataFrame:
        raw = self.mt5.fetch_bars(symbol, count=250)
        df = pd.DataFrame(raw)
        df["time"] = pd.to_datetime(df["time"], unit="s", utc=True)
        cfg = self.settings.defaults
        df = add_features(
            df,
            vol_window=cfg.get("vol_window", 20),
            atr_period=cfg.get("atr_period", 14),
            ema_short=cfg.get("ema_short", 12),
            ema_long=cfg.get("ema_long", 26),
        )
        df["symbol"] = symbol
        return df

    def _regime_features(self, symbol: str, bars: pd.DataFrame) -> RegimeFeatures:
        last = bars.iloc[-1]
        return RegimeFeatures(
            instrument=symbol,
            rolling_vol=float(last["rolling_vol"]) if pd.notna(last["rolling_vol"]) else 0.0,
            trend_slope=float(last["trend_slope"]) if pd.notna(last["trend_slope"]) else 0.0,
            atr=float(last["atr"]) if pd.notna(last["atr"]) else 0.0,
        )

    def run_cycle_for_symbol(
        self,
        symbol: str,
        dry_run: bool = False,
        round_num: int | None = None,
    ) -> TradeResult | None:
        round_num = round_num or self.settings.competition_round
        equity = self.mt5.get_equity()
        self.round_high_water = max(self.round_high_water, equity)
        self.circuit_breaker.check(equity)

        try:
            sym_info = self.mt5.symbol_details(symbol)
            stop_level = sym_info["trade_stops_level"]
            point = sym_info["point"]
        except Exception:
            stop_level = 0
            point = 0.00001

        # Validated-only gate: if we have a proven edge set, skip anything not in it.
        if self.validated and symbol not in self.validated:
            logger.info("Skip %s: not in validated edge set", symbol)
            return None

        bars = self._bars_from_mt5(symbol)
        features = self._regime_features(symbol, bars)

        order: OrderIntent | None = None
        regime_label = "stable"
        regime_confidence = 1.0

        if self.circuit_breaker.is_active():
            fallback = self.circuit_breaker.get_fallback_agent()
            fb_symbol = self.settings.fallback_symbol
            fb_bars = self._bars_from_mt5(fb_symbol)
            prices = fb_bars["close"].tolist()
            order = fallback.decide(prices)
            if order:
                order.symbol = fb_symbol
        elif symbol in self.validated:
            # Deterministic: trade the exact rule that validated out-of-sample.
            # No regime classifier / Nemotron call — the rule is fixed per symbol.
            v = self.validated[symbol]
            regime_label = "volatile" if v.get("expert") == "volatile" else "stable"
            if v.get("expert") == "volatile":
                order = self.volatile_expert.decide(
                    symbol, bars, round_num, self.settings.default_lot,
                    regime="volatile", stop_level_points=stop_level, point=point,
                    window_override=v.get("window"),
                )
            else:
                order = self.stable_expert.decide(
                    symbol, bars, round_num, self.settings.default_lot,
                    regime="stable", stop_level_points=stop_level, point=point,
                    method_override=v.get("method"),
                    k_override=v.get("k"),
                    lam_override=v.get("lambda"),
                )
        else:
            # Legacy path (no validated set yet): regime classifier picks the expert.
            try:
                import logfire

                with logfire.span("Stage0_decision", instrument=symbol, round=round_num):
                    regime_decision = self.regime_classifier.classify(features)
            except ImportError:
                regime_decision = self.regime_classifier.classify(features)
            regime_label = regime_decision.regime
            regime_confidence = regime_decision.confidence

            expert = self.volatile_expert if regime_label == "volatile" else self.stable_expert
            order = expert.decide(
                symbol, bars, round_num, self.settings.default_lot,
                regime=regime_label, stop_level_points=stop_level, point=point,
            )

        if order is None:
            logger.info("No signal for %s", symbol)
            return None

        # Stage 1.5 — sizing/risk node (skip when the circuit breaker fallback
        # is driving; that path is already capital-preservation mode).
        if not self.circuit_breaker.is_active():
            sl_distance = abs((order.entry_price or 0.0) - order.stop_loss)
            sizing_inputs = SizingInputs(
                symbol=symbol,
                regime=regime_label,
                confidence=regime_confidence,
                rolling_vol=features.rolling_vol,
                entry=order.entry_price or 0.0,
                sl_distance=sl_distance,
                equity=equity,
                round_high_water=self.round_high_water,
            )
            try:
                import logfire

                with logfire.span("Stage1_5_sizing", instrument=symbol, regime=regime_label, round=round_num):
                    sizing = self.sizing_node.decide(order, sizing_inputs)
            except ImportError:
                sizing = self.sizing_node.decide(order, sizing_inputs)

            if sizing.action == "heave_to":
                logger.info("Heave-to for %s: %s", symbol, sizing.reason)
                return None
            order.size = sizing.size

        effective_dry_run = dry_run or not self.settings.live_trading
        if not effective_dry_run and self.mt5.has_open_position(order.symbol):
            logger.info("Skip %s: position already open (no stacking)", order.symbol)
            return None

        result = self.mt5.submit_order(order, dry_run=effective_dry_run)
        self.trade_log.append(result.model_dump())
        logger.info(
            "Order %s for %s: retcode=%s comment=%s",
            "simulated" if effective_dry_run else "sent",
            symbol,
            result.retcode,
            result.comment,
        )
        return result

    def run_cycle(self, symbols: list[str] | None = None, dry_run: bool = False) -> list[TradeResult | None]:
        symbols = symbols or self.settings.fx_pairs
        results: list[TradeResult | None] = []
        for symbol in symbols:
            try:
                results.append(self.run_cycle_for_symbol(symbol, dry_run=dry_run))
            except Exception as exc:
                logger.exception("Cycle failed for %s: %s", symbol, exc)
                results.append(None)
        return results
