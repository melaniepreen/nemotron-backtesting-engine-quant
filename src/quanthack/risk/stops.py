"""Stop-loss and take-profit construction with margin-aware validation."""

from __future__ import annotations

from dataclasses import dataclass

from quanthack.config import Settings
from quanthack.schemas import OrderIntent


@dataclass
class StopLevels:
    stop_loss: float
    take_profit: float | None
    sl_distance: float


def pip_size(symbol: str) -> float:
    """Approximate pip size for FX pairs."""
    sym = symbol.upper().replace(".", "").replace("#", "")
    if sym.endswith("JPY"):
        return 0.01
    return 0.0001


def min_sl_distance(
    price: float,
    symbol: str,
    min_pips: float,
    stop_level_points: int = 0,
    point: float = 0.00001,
) -> tuple[float, float]:
    pip_dist = min_pips * pip_size(symbol)
    broker_dist = stop_level_points * point if stop_level_points else 0.0
    min_dist = max(pip_dist, broker_dist, 0.0)
    pct_cap = price * 0.005  # 0.5% hard cap distance
    return min_dist, pct_cap


def compute_stop_levels(
    side: str,
    entry: float,
    atr_value: float,
    symbol: str,
    settings: Settings,
    stop_level_points: int = 0,
    point: float = 0.00001,
) -> StopLevels:
    atr_dist = settings.atr_sl_multiplier * max(atr_value, 0.0)
    min_dist, pct_cap = min_sl_distance(entry, symbol, settings.min_sl_pips, stop_level_points, point)
    sl_distance = min(max(atr_dist, min_dist), pct_cap)

    if sl_distance <= 0:
        sl_distance = min_dist or entry * settings.max_sl_pct

    if side == "buy":
        stop_loss = entry - sl_distance
        take_profit = entry + sl_distance * settings.rr_ratio if settings.use_take_profit else None
    else:
        stop_loss = entry + sl_distance
        take_profit = entry - sl_distance * settings.rr_ratio if settings.use_take_profit else None

    return StopLevels(stop_loss=stop_loss, take_profit=take_profit, sl_distance=sl_distance)


def validate_stop_margin(
    entry: float,
    stop_loss: float,
    leverage: int,
    stop_out_pct: float = 0.30,
) -> bool:
    """Reject stops so wide that margin stop-out triggers before the stop."""
    sl_pct = abs(entry - stop_loss) / entry
    # Approximate: loss at stop as fraction of notional * leverage vs stop-out threshold
    effective_loss = sl_pct * leverage
    return effective_loss < stop_out_pct


def build_order_intent(
    symbol: str,
    side: str,
    size: float,
    entry: float,
    atr_value: float,
    regime: str,
    model_used: str,
    round_num: int,
    settings: Settings,
    stop_level_points: int = 0,
    point: float = 0.00001,
) -> OrderIntent:
    levels = compute_stop_levels(
        side=side,
        entry=entry,
        atr_value=atr_value,
        symbol=symbol,
        settings=settings,
        stop_level_points=stop_level_points,
        point=point,
    )
    if not validate_stop_margin(entry, levels.stop_loss, settings.max_leverage):
        raise ValueError(
            f"Stop distance too wide for {symbol}: would breach {settings.max_leverage}x leverage stop-out"
        )

    return OrderIntent(
        symbol=symbol,
        side=side,  # type: ignore[arg-type]
        size=size,
        stop_loss=levels.stop_loss,
        take_profit=levels.take_profit,
        regime=regime,  # type: ignore[arg-type]
        model_used=model_used,
        round=round_num,
        entry_price=entry,
    )
