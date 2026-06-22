"""Stage 2 grid search backtest for SMA/WMA/EMA and regime calibration."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from quanthack.agents.stable_expert import ema_forecast, sma_forecast, wma_forecast
from quanthack.config import Settings
from quanthack.data.features import vol_percentile_threshold
from quanthack.data.loader import load_symbol_bars


def mae(actual: np.ndarray, predicted: np.ndarray) -> float:
    return float(np.mean(np.abs(actual - predicted)))


def evaluate_method(prices: np.ndarray, method: str, k: int, lam: float, start: int, end: int) -> float:
    errors: list[float] = []
    for i in range(start, end):
        window = prices[:i].tolist()
        if method == "sma":
            pred = sma_forecast(window, k)
        elif method == "wma":
            pred = wma_forecast(window, k)
        else:
            pred = ema_forecast(window, lam)
        if pred is None:
            continue
        errors.append(abs(prices[i] - pred))
    return float(np.mean(errors)) if errors else float("inf")


def grid_search_symbol(bars: pd.DataFrame, train_ratio: float = 0.7) -> dict[str, Any]:
    prices = bars["close"].values.astype(float)
    n = len(prices)
    split = int(n * train_ratio)
    if split < 50 or n - split < 20:
        raise ValueError("Insufficient data for train/validation split")

    k_grid = [10, 15, 20, 25, 30]
    lam_grid = [0.05, 0.10, 0.15, 0.20]

    best: dict[str, Any] = {}

    # SMA
    sma_scores = {k: evaluate_method(prices, "sma", k, 0.1, split, n) for k in k_grid}
    best_k_sma = min(sma_scores, key=sma_scores.get)

    # WMA
    wma_scores = {k: evaluate_method(prices, "wma", k, 0.1, split, n) for k in k_grid}
    best_k_wma = min(wma_scores, key=wma_scores.get)

    # EMA flat
    ema_scores = {lam: evaluate_method(prices, "ema", 20, lam, split, n) for lam in lam_grid}
    best_lam = min(ema_scores, key=ema_scores.get)

    # Escalation vs flat EMA from round 1
    escalation_score = (
        evaluate_method(prices, "sma", best_k_sma, 0.1, split, n)
        + evaluate_method(prices, "wma", best_k_wma, 0.1, split, n)
        + evaluate_method(prices, "ema", 20, best_lam, split, n)
    ) / 3.0
    flat_ema_score = evaluate_method(prices, "ema", 20, best_lam, split, n)

    vol_threshold = vol_percentile_threshold(bars["rolling_vol"], 70.0)

    best["sma"] = {"k": best_k_sma, "val_mae": sma_scores[best_k_sma]}
    best["wma"] = {"k": best_k_wma, "val_mae": wma_scores[best_k_wma]}
    best["ema"] = {"lambda": best_lam, "val_mae": ema_scores[best_lam]}
    best["recommendation"] = "flat_ema" if flat_ema_score <= escalation_score else "escalation"
    best["round1_method"] = "ema" if flat_ema_score <= escalation_score else "sma"
    best["k"] = best_k_sma if best["round1_method"] == "sma" else best_k_wma
    best["lambda"] = best_lam
    best["vol_threshold"] = vol_threshold
    return best


def run_backtest(settings: Settings, output_path: Path | None = None) -> dict[str, Any]:
    data_dir = settings.data_dir
    symbols = settings.fx_pairs
    defaults = settings.defaults

    vol_thresholds: dict[str, float] = {}
    stable_expert: dict[str, dict] = {}
    per_symbol: dict[str, Any] = {}

    for symbol in symbols:
        try:
            bars = load_symbol_bars(data_dir, symbol, defaults=defaults)
        except FileNotFoundError:
            continue
        result = grid_search_symbol(bars)
        per_symbol[symbol] = result
        vol_thresholds[symbol] = result["vol_threshold"]
        stable_expert[symbol] = {
            "k": result["k"],
            "lambda": result["lambda"],
            "round1_method": result["round1_method"],
            "recommendation": result["recommendation"],
        }

    output = {
        "vol_thresholds": vol_thresholds,
        "stable_expert": stable_expert,
        "per_symbol": per_symbol,
        "macro_event_note": (
            "Training window 2026-05-11 to 2026-06-10 may include NFP/CB events; "
            "validate thresholds live during Round 1."
        ),
    }

    if output_path is None:
        output_path = settings.root_dir / "config" / "params.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        json.dump(output, f, indent=2)

    return output
