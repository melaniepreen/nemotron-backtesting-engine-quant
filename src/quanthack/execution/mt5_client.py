"""MetaTrader 5 execution client."""

from __future__ import annotations

import logging
import math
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
        self._filling_cache: dict[str, int] = {}  # symbol → known-working filling mode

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

    def open_positions(self, symbol: str | None = None, magic_only: bool = True) -> list[dict]:
        """Open positions, by default only this bot's (filtered by magic).

        Set magic_only=False to include manual / other-EA positions too.
        """
        if mt5 is None:
            return []
        magic = int(self.settings.defaults.get("magic_number", 20260621))
        broker_symbol = self.normalize_symbol(symbol) if symbol else None
        positions = mt5.positions_get(symbol=broker_symbol) if broker_symbol else mt5.positions_get()
        if not positions:
            return []
        return [
            {
                "symbol": p.symbol,
                "type": "buy" if p.type == mt5.POSITION_TYPE_BUY else "sell",
                "volume": float(p.volume),
                "ticket": int(p.ticket),
            }
            for p in positions
            if (not magic_only or int(p.magic) == magic)
        ]

    def has_open_position(self, symbol: str) -> bool:
        return len(self.open_positions(symbol)) > 0

    def get_tick(self, symbol: str) -> tuple[float, float]:
        broker_symbol = self.normalize_symbol(symbol)
        tick = mt5.symbol_info_tick(broker_symbol) if mt5 else None
        if tick is None:
            raise RuntimeError(f"No tick for {broker_symbol}")
        return float(tick.bid), float(tick.ask)

    @staticmethod
    def _rates_to_dicts(rates) -> list[dict]:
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

    def fetch_bars(self, symbol: str, count: int = 200, timeframe: int | None = None) -> list[dict]:
        """Most recent `count` bars from the terminal's local history cache.

        NOTE: copy_rates_from_pos only returns bars MT5 has already downloaded —
        it does not pull from the broker server. For deep history use
        fetch_bars_range, which forces a download.
        """
        if mt5 is None:
            raise RuntimeError("MT5 not available")
        broker_symbol = self.normalize_symbol(symbol)
        tf = timeframe or mt5.TIMEFRAME_M15
        rates = mt5.copy_rates_from_pos(broker_symbol, tf, 0, count)
        if rates is None:
            raise RuntimeError(f"Could not fetch bars for {broker_symbol}")
        return self._rates_to_dicts(rates)

    def fetch_bars_range(
        self,
        symbol: str,
        days_back: int = 365,
        timeframe: int | None = None,
    ) -> list[dict]:
        """Bars over the last `days_back` days via copy_rates_range.

        Unlike copy_rates_from_pos, copy_rates_range asks for an explicit time
        window, which makes MT5 download missing history from the broker server.
        The symbol is selected into Market Watch first so the download can start.
        Falls back to copy_rates_from_pos if the range query returns nothing.
        """
        if mt5 is None:
            raise RuntimeError("MT5 not available")
        import time
        from datetime import datetime, timedelta

        broker_symbol = self.normalize_symbol(symbol)
        # Selecting the symbol is what lets MT5 sync its history base.
        mt5.symbol_select(broker_symbol, True)
        tf = timeframe or mt5.TIMEFRAME_M15
        # MT5 wants NAIVE datetimes (UTC). Passing tz-aware ones returns the
        # "-2 Invalid params" error, which is what made earlier range calls fail.
        date_to = datetime.utcnow() + timedelta(days=1)
        date_from = datetime.utcnow() - timedelta(days=days_back)

        # The first copy_rates_range call kicks off an ASYNC download and often
        # returns nothing until the data arrives. Retry a few times with a short
        # wait so the terminal can backfill from the broker server.
        rates = None
        for attempt in range(5):
            rates = mt5.copy_rates_range(broker_symbol, tf, date_from, date_to)
            if rates is not None and len(rates) > 0:
                break
            time.sleep(1.5)
            logger.info("Waiting for %s history download (attempt %d)...", broker_symbol, attempt + 1)

        # Fall back to cached bars if the range never populated. Cap the request
        # at the terminal's maxbars — asking for more returns 0 on most builds.
        if rates is None or len(rates) == 0:
            logger.warning(
                "copy_rates_range empty for %s — using cached bars (broker may not hold this much M15 history)",
                broker_symbol,
            )
            # Requesting >= the terminal's maxbars returns 0 ("Invalid params"),
            # so step down through safe counts and take the largest that works.
            for count in (50000, 20000, 10000, 5000, 2000, 1000):
                rates = mt5.copy_rates_from_pos(broker_symbol, tf, 0, count)
                if rates is not None and len(rates) > 0:
                    break
        if rates is None or len(rates) == 0:
            raise RuntimeError(f"Could not fetch range bars for {broker_symbol}")
        logger.info("%s: %d M15 bars available", broker_symbol, len(rates))
        return self._rates_to_dicts(rates)

    def _filling_mode(self, symbol: str) -> int:
        if mt5 is None:
            return 0
        info = mt5.symbol_info(self.normalize_symbol(symbol))
        if info is None:
            return mt5.ORDER_FILLING_IOC
        filling = info.filling_mode
        # SYMBOL filling_mode bitmask: bit 0 (value 1) = FOK capable, bit 1 (value 2) = IOC capable.
        # ORDER constants: ORDER_FILLING_FOK=0, ORDER_FILLING_IOC=1, ORDER_FILLING_RETURN=2.
        if filling & 1:
            return mt5.ORDER_FILLING_FOK
        if filling & 2:
            return mt5.ORDER_FILLING_IOC
        return mt5.ORDER_FILLING_RETURN

    @staticmethod
    def _clamp_volume(volume: float, info: Any) -> float:
        """Clamp a requested lot size to the broker's min/max and round to step.

        Brokers reject orders whose volume is below volume_min, above volume_max,
        or not aligned to volume_step. We round DOWN to the nearest step (never
        bet more than intended), then clamp into [volume_min, volume_max].
        """
        vmin = float(getattr(info, "volume_min", 0.01)) if info else 0.01
        vmax = float(getattr(info, "volume_max", 0.0)) if info else 0.0
        vstep = float(getattr(info, "volume_step", 0.01)) if info else 0.01

        v = volume
        if vstep > 0:
            v = math.floor(v / vstep) * vstep
        if vmax > 0:
            v = min(v, vmax)
        v = max(v, vmin)
        # Align decimals to the step to avoid float noise (e.g. 9.999999999).
        decimals = max(0, len(f"{vstep:.8f}".rstrip("0").split(".")[-1])) if vstep > 0 else 2
        return round(v, decimals)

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

        clamped_volume = self._clamp_volume(float(order.size), info)
        if clamped_volume != float(order.size):
            logger.warning(
                "Volume for %s clamped %.4f -> %.4f (broker min/max/step)",
                order.symbol,
                float(order.size),
                clamped_volume,
            )

        # Deviation is measured in POINTS. A flat 10 is fine for FX (price ~1.0)
        # but on a high-priced instrument like BTC (price ~60k, point 0.001) it is
        # only a $0.01 slippage tolerance — tighter than the spread — so the broker
        # rejects the market order (retcode 10006). Scale it to a fraction of price.
        configured_dev = int(self.settings.defaults.get("order_deviation", 10))
        deviation_pct = float(self.settings.defaults.get("deviation_pct", 0.002))
        price_based_dev = int((price * deviation_pct) / point) if point else configured_dev
        deviation = max(configured_dev, price_based_dev)

        base_request = {
            "action": mt5.TRADE_ACTION_DEAL,
            "symbol": broker_symbol,
            "volume": clamped_volume,
            "type": order_type,
            "price": round(price, digits),
            "sl": round(order.stop_loss, digits),
            "tp": round(order.take_profit, digits) if order.take_profit else 0.0,
            "deviation": deviation,
            "magic": self.settings.defaults.get("magic_number", 20260621),
            "comment": order.model_used[:31],
            "type_time": mt5.ORDER_TIME_GTC,
        }

        if dry_run:
            request = {**base_request, "type_filling": self._filling_mode(order.symbol)}
            logger.info("DRY RUN order: %s", request)
            return TradeResult(symbol=order.symbol, success=True, retcode=0, comment="dry_run", order_intent=order)

        # Try the cached/detected filling mode first, then fall back through all modes.
        # retcode=10030 means unsupported filling mode — try the next one.
        if order.symbol in self._filling_cache:
            candidates = [self._filling_cache[order.symbol]]
        else:
            preferred = self._filling_mode(order.symbol)
            all_modes = [mt5.ORDER_FILLING_FOK, mt5.ORDER_FILLING_IOC, mt5.ORDER_FILLING_RETURN]
            candidates = [preferred] + [m for m in all_modes if m != preferred]

        result = None
        for filling in candidates:
            request = {**base_request, "type_filling": filling}
            result = mt5.order_send(request)
            if result is None:
                code, msg = mt5.last_error()
                return TradeResult(symbol=order.symbol, success=False, retcode=code, comment=str(msg))
            if result.retcode != 10030:
                if result.retcode == mt5.TRADE_RETCODE_DONE:
                    self._filling_cache[order.symbol] = filling
                    logger.info("Filling mode %d works for %s — cached", filling, order.symbol)
                break
            logger.warning("Filling mode %d rejected for %s (10030), trying next", filling, order.symbol)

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

    def close_position(self, position: dict, dry_run: bool = False) -> TradeResult:
        """Close a single open position (dict from open_positions) at market."""
        if mt5 is None:
            raise RuntimeError("MT5 not available")

        broker_symbol = position["symbol"]
        ticket = int(position["ticket"])
        volume = float(position["volume"])
        is_buy = position["type"] == "buy"

        tick = mt5.symbol_info_tick(broker_symbol)
        if tick is None:
            return TradeResult(symbol=broker_symbol, success=False, retcode=-1, comment="no tick")
        info = mt5.symbol_info(broker_symbol)
        digits = int(info.digits) if info else 5

        # Close a buy by selling at bid; close a sell by buying at ask.
        close_type = mt5.ORDER_TYPE_SELL if is_buy else mt5.ORDER_TYPE_BUY
        price = float(tick.bid) if is_buy else float(tick.ask)

        base_request = {
            "action": mt5.TRADE_ACTION_DEAL,
            "symbol": broker_symbol,
            "volume": volume,
            "type": close_type,
            "position": ticket,
            "price": round(price, digits),
            "deviation": self.settings.defaults.get("order_deviation", 10),
            "magic": self.settings.defaults.get("magic_number", 20260621),
            "comment": "close_all",
            "type_time": mt5.ORDER_TIME_GTC,
        }

        if dry_run:
            logger.info("DRY RUN close: %s", base_request)
            return TradeResult(symbol=broker_symbol, success=True, retcode=0, comment="dry_run_close")

        result = None
        for filling in (mt5.ORDER_FILLING_FOK, mt5.ORDER_FILLING_IOC, mt5.ORDER_FILLING_RETURN):
            request = {**base_request, "type_filling": filling}
            result = mt5.order_send(request)
            if result is None:
                code, msg = mt5.last_error()
                return TradeResult(symbol=broker_symbol, success=False, retcode=code, comment=str(msg))
            if result.retcode != 10030:
                break
            logger.warning("Filling mode %d rejected closing %s (10030), trying next", filling, broker_symbol)

        success = result.retcode == mt5.TRADE_RETCODE_DONE
        return TradeResult(
            symbol=broker_symbol,
            success=success,
            retcode=int(result.retcode),
            comment=str(result.comment),
        )

    def close_all(
        self, symbol: str | None = None, magic_only: bool = True, dry_run: bool = False
    ) -> list[TradeResult]:
        """Close open positions. By default only this bot's (magic-filtered)."""
        positions = self.open_positions(symbol, magic_only=magic_only)
        results: list[TradeResult] = []
        for p in positions:
            try:
                results.append(self.close_position(p, dry_run=dry_run))
            except Exception as exc:
                logger.exception("Failed to close %s ticket=%s: %s", p["symbol"], p["ticket"], exc)
                results.append(
                    TradeResult(symbol=p["symbol"], success=False, retcode=-1, comment=str(exc))
                )
        return results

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
