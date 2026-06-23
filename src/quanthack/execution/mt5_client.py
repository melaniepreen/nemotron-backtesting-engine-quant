"""MetaTrader 5 execution client."""

from __future__ import annotations

import logging
from typing import Any

from quanthack.config import Settings
from quanthack.schemas import OrderIntent, TradeResult

logger = logging.getLogger(__name__)

try:
    import MetaTrader5 as mt5
except ImportError:
    mt5 = None  # type: ignore[assignment]


class MT5Client:
    def __init__(self, settings: Settings):
        self.settings = settings
        self._symbol_map: dict[str, str] = {}
        self._initialized = False

    def initialize(self) -> bool:
        if mt5 is None:
            raise RuntimeError("MetaTrader5 package not installed. pip install MetaTrader5")

        kwargs: dict[str, Any] = {"path": self.settings.mt5_path}
        if self.settings.mt5_login and self.settings.mt5_password and self.settings.mt5_server:
            kwargs.update(
                login=self.settings.mt5_login,
                password=self.settings.mt5_password,
                server=self.settings.mt5_server,
            )

        if not mt5.initialize(**kwargs):
            code, msg = mt5.last_error()
            raise RuntimeError(f"MT5 initialize failed: {code} {msg}")

        self._initialized = True
        self._build_symbol_map()
        return True

    def shutdown(self) -> None:
        if mt5 and self._initialized:
            mt5.shutdown()
            self._initialized = False

    def _build_symbol_map(self) -> None:
        if mt5 is None:
            return
        all_symbols = mt5.symbols_get()
        if not all_symbols:
            return
        names = [s.name for s in all_symbols]
        tradeable = (
            self.settings.fx_pairs
            + self.settings.metals
            + self.settings.crypto
            + [self.settings.fallback_symbol]
        )
        for base in tradeable:
            if base in names:
                self._symbol_map[base] = base
                continue
            for name in names:
                if name.upper().startswith(base.upper()):
                    self._symbol_map[base] = name
                    break

    def normalize_symbol(self, symbol: str) -> str:
        return self._symbol_map.get(symbol, symbol)

    def ensure_symbol(self, symbol: str) -> bool:
        if mt5 is None:
            return False
        broker_symbol = self.normalize_symbol(symbol)
        info = mt5.symbol_info(broker_symbol)
        if info is None:
            logger.warning("Symbol not found: %s (mapped from %s)", broker_symbol, symbol)
            return False
        if not info.visible:
            mt5.symbol_select(broker_symbol, True)
        return True

    def get_equity(self) -> float:
        if mt5 is None:
            raise RuntimeError("MT5 not available")
        info = mt5.account_info()
        if info is None:
            raise RuntimeError("Could not fetch account info")
        return float(info.equity)

    def closed_pnl(self, since_ts: float) -> dict[str, float]:
        """Realized profit per base symbol from closed deals since `since_ts`.

        Used at round-end to compute realized edge for Kelly sizing. Returns an
        empty dict if MT5 is unavailable so callers degrade gracefully.
        """
        if mt5 is None:
            return {}
        from datetime import datetime, timezone

        deals = mt5.history_deals_get(datetime.fromtimestamp(since_ts, tz=timezone.utc), datetime.now(timezone.utc))
        if not deals:
            return {}
        reverse_map = {v: k for k, v in self._symbol_map.items()}
        pnl: dict[str, float] = {}
        for d in deals:
            base = reverse_map.get(d.symbol, d.symbol)
            pnl[base] = pnl.get(base, 0.0) + float(d.profit)
        return pnl

    def get_tick(self, symbol: str) -> tuple[float, float]:
        broker_symbol = self.normalize_symbol(symbol)
        tick = mt5.symbol_info_tick(broker_symbol) if mt5 else None
        if tick is None:
            raise RuntimeError(f"No tick for {broker_symbol}")
        return float(tick.bid), float(tick.ask)

    def fetch_bars(self, symbol: str, count: int = 200, timeframe: int | None = None) -> list[dict]:
        if mt5 is None:
            raise RuntimeError("MT5 not available")
        broker_symbol = self.normalize_symbol(symbol)
        tf = timeframe or mt5.TIMEFRAME_M15
        rates = mt5.copy_rates_from_pos(broker_symbol, tf, 0, count)
        if rates is None:
            raise RuntimeError(f"Could not fetch bars for {broker_symbol}")
        return [
            {
                "time": r["time"],
                "open": float(r["open"]),
                "high": float(r["high"]),
                "low": float(r["low"]),
                "close": float(r["close"]),
                "volume": float(r["tick_volume"]),
            }
            for r in rates
        ]

    def _filling_mode(self, symbol: str) -> int:
        if mt5 is None:
            return 0
        info = mt5.symbol_info(self.normalize_symbol(symbol))
        if info is None:
            return mt5.ORDER_FILLING_IOC
        filling = info.filling_mode
        if filling & mt5.ORDER_FILLING_IOC:
            return mt5.ORDER_FILLING_IOC
        if filling & mt5.ORDER_FILLING_FOK:
            return mt5.ORDER_FILLING_FOK
        return mt5.ORDER_FILLING_RETURN

    def submit_order(self, order: OrderIntent, dry_run: bool = False) -> TradeResult:
        if mt5 is None:
            raise RuntimeError("MT5 not available")

        broker_symbol = self.normalize_symbol(order.symbol)
        if not self.ensure_symbol(order.symbol):
            return TradeResult(symbol=order.symbol, success=False, retcode=-1, comment="symbol unavailable")

        bid, ask = self.get_tick(order.symbol)
        price = ask if order.side == "buy" else bid
        order_type = mt5.ORDER_TYPE_BUY if order.side == "buy" else mt5.ORDER_TYPE_SELL

        info = mt5.symbol_info(broker_symbol)
        point = float(info.point) if info else 0.00001
        digits = int(info.digits) if info else 5

        request = {
            "action": mt5.TRADE_ACTION_DEAL,
            "symbol": broker_symbol,
            "volume": float(order.size),
            "type": order_type,
            "price": round(price, digits),
            "sl": round(order.stop_loss, digits),
            "tp": round(order.take_profit, digits) if order.take_profit else 0.0,
            "deviation": self.settings.defaults.get("order_deviation", 10),
            "magic": self.settings.defaults.get("magic_number", 20260621),
            "comment": order.model_used[:31],
            "type_time": mt5.ORDER_TIME_GTC,
            "type_filling": self._filling_mode(order.symbol),
        }

        if dry_run:
            logger.info("DRY RUN order: %s", request)
            return TradeResult(symbol=order.symbol, success=True, retcode=0, comment="dry_run", order_intent=order)

        result = mt5.order_send(request)
        if result is None:
            code, msg = mt5.last_error()
            return TradeResult(symbol=order.symbol, success=False, retcode=code, comment=str(msg))

        success = result.retcode == mt5.TRADE_RETCODE_DONE
        try:
            import logfire

            logfire.info("mt5_order_result", retcode=result.retcode, order=order.model_dump())
        except Exception:
            pass

        return TradeResult(
            symbol=order.symbol,
            success=success,
            retcode=int(result.retcode),
            comment=str(result.comment),
            order_intent=order,
        )

    def account_summary(self) -> dict[str, Any]:
        if mt5 is None:
            raise RuntimeError("MT5 not available")
        info = mt5.account_info()
        if info is None:
            raise RuntimeError("No account info")
        return {
            "login": info.login,
            "server": info.server,
            "equity": float(info.equity),
            "balance": float(info.balance),
            "margin": float(info.margin),
            "free_margin": float(info.margin_free),
            "leverage": int(info.leverage),
        }

    def symbol_details(self, symbol: str) -> dict[str, Any]:
        if mt5 is None:
            raise RuntimeError("MT5 not available")
        broker_symbol = self.normalize_symbol(symbol)
        info = mt5.symbol_info(broker_symbol)
        if info is None:
            raise RuntimeError(f"No symbol info for {broker_symbol}")
        return {
            "name": info.name,
            "digits": info.digits,
            "point": float(info.point),
            "trade_stops_level": int(info.trade_stops_level),
            "volume_min": float(info.volume_min),
            "volume_step": float(info.volume_step),
        }
