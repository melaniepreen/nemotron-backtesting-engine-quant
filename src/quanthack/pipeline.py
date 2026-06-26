"""Trading pipeline — one cycle per symbol.

Trade one validated rule per symbol (EMA or visibility-geometric — whichever
won offline validation / horse-race), size with a fixed fraction of equity,
and submit. No regime classifier at runtime, no Kelly. A symbol is only traded
if it survived the MCPT gate (scripts/run_validation.py -> params.json
'validated', keyed by ``method``).
"""

from __future__ import annotations

import logging
from typing import Any

import pandas as pd

from quanthack.agents.stable_expert import EMAExpert
from quanthack.agents.visibility_expert import VisibilityExpert
from quanthack.config import Settings, configure_logfire
from quanthack.data.features import add_features
from quanthack.execution.mt5_client import MT5Client
from quanthack.risk.circuit_breaker import CircuitBreaker
from quanthack.risk.sizing import FixedFractionSizer, SizingInputs
from quanthack.schemas import MarketFeatures, OrderIntent, TradeResult

logger = logging.getLogger(__name__)


class TradingPipeline:
    def __init__(self, settings: Settings):
        self.settings = settings
        configure_logfire(settings)
        self.mt5 = MT5Client(settings)
        self.expert = EMAExpert(settings)
        self.visibility_expert = VisibilityExpert(settings)
        self.sizer = FixedFractionSizer(settings)
        self.circuit_breaker = CircuitBreaker(settings)
        self.trade_log: list[dict[str, Any]] = []
        self.round_high_water: float = settings.starting_equity
        # Symbols that survived MCPT validation. Only these are traded.
        self.validated: dict[str, Any] = settings.params.get("validated", {})
        # Rolling 15-min account-equity returns — the Sharpe denominator and the
        # input to the live vol-targeter (risk/sizing.vol_target_scale).
        self.equity_returns_15m: list[float] = []
        self._last_equity: float | None = None

    def record_equity(self, equity: float) -> None:
        """Append the 15-min equity return r_t = (E_t - E_{t-1})/E_{t-1}.

        Called once per trading cycle (one M15 bar). Keeps a bounded history so
        the sizer can target a stable equity-curve volatility.
        """
        if self._last_equity and self._last_equity > 0:
            self.equity_returns_15m.append((equity - self._last_equity) / self._last_equity)
            # Bound memory; the vol-targeter only needs the recent window.
            if len(self.equity_returns_15m) > 512:
                self.equity_returns_15m = self.equity_returns_15m[-512:]
        self._last_equity = equity

    def start_new_round(self, equity: float | None = None) -> None:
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

    def _features(self, symbol: str, bars: pd.DataFrame) -> MarketFeatures:
        last = bars.iloc[-1]
        return MarketFeatures(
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
        ignore_validation: bool = False,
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

        # Validated-only gate. If we have a validated set, trade nothing outside it.
        if not ignore_validation and self.validated and symbol not in self.validated:
            logger.info("Skip %s: not in validated set", symbol)
            return None
        if ignore_validation and symbol not in self.validated:
            logger.warning("Force trade %s: bypassing validation gate (EMA + default lambda)", symbol)

        bars = self._bars_from_mt5(symbol)
        features = self._features(symbol, bars)
        order: OrderIntent | None = None

        if self.circuit_breaker.is_active():
            # Capital-preservation fallback takes over entirely.
            fallback = self.circuit_breaker.get_fallback_agent()
            fb_symbol = self.settings.fallback_symbol
            fb_bars = self._bars_from_mt5(fb_symbol)
            order = fallback.decide(fb_bars["close"].tolist())
            if order:
                order.symbol = fb_symbol
        else:
            v = self.validated.get(symbol, {})
            method = v.get("method", "ema")
            if method == "visibility_geometric":
                order = self.visibility_expert.decide(
                    symbol, bars, round_num, self.settings.default_lot,
                    stop_level_points=stop_level, point=point,
                    window_override=v.get("window"),
                    threshold_override=v.get("threshold"),
                )
            else:
                lam_override = v.get("lambda")
                order = self.expert.decide(
                    symbol, bars, round_num, self.settings.default_lot,
                    stop_level_points=stop_level, point=point,
                    lam_override=lam_override,
                )

        if order is None:
            logger.info("No signal for %s", symbol)
            return None

        # Fixed-fraction sizing (skipped in fallback — that path is already minimal).
        if not self.circuit_breaker.is_active():
            sl_distance = abs((order.entry_price or 0.0) - order.stop_loss)
            sizing_inputs = SizingInputs(
                symbol=symbol,
                rolling_vol=features.rolling_vol,
                entry=order.entry_price or 0.0,
                sl_distance=sl_distance,
                equity=equity,
                round_high_water=self.round_high_water,
                equity_returns_15m=self.equity_returns_15m,
            )
            try:
                import logfire

                with logfire.span("sizing", instrument=symbol, round=round_num):
                    sizing = self.sizer.decide(order, sizing_inputs)
            except ImportError:
                sizing = self.sizer.decide(order, sizing_inputs)

            if sizing.action == "heave_to":
                logger.info("Stand aside for %s: %s", symbol, sizing.reason)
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
            symbol, result.retcode, result.comment,
        )
        return result

    def run_cycle(
        self,
        symbols: list[str] | None = None,
        dry_run: bool = False,
        ignore_validation: bool = False,
    ) -> list[TradeResult | None]:
        symbols = symbols or self.settings.fx_pairs
        # Record the 15-min equity return once per cycle so the vol-targeter and
        # the Sharpe denominator see one sample per M15 bar (not per symbol).
        try:
            self.record_equity(self.mt5.get_equity())
        except Exception:
            pass
        results: list[TradeResult | None] = []
        for symbol in symbols:
            try:
                results.append(
                    self.run_cycle_for_symbol(
                        symbol, dry_run=dry_run, ignore_validation=ignore_validation,
                    )
                )
            except Exception as exc:
                logger.exception("Cycle failed for %s: %s", symbol, exc)
                results.append(None)
        return results
