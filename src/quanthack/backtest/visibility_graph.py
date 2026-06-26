"""Visibility graph utilities (Lacasa et al. 2008; Gregnanin et al. 2026).

Builds a horizontal visibility graph on a price window and derives a lightweight
regime label: *structured* seas (periodic / trending geometry) vs *choppy* random
seas. Inspired by Lacasa et al. (2008) HVG and Gregnanin et al. (2026) Time-Geometric
framework (arXiv:2605.21192); live VG-Regime Trader uses degree→regime rules only — no GNN.
"""

from __future__ import annotations

import numpy as np

# Normalised average degree above this → structured → trend-follow; below → mean-revert.
DEFAULT_THRESHOLD = 0.50


def visibility_adjacency(prices: np.ndarray) -> np.ndarray:
    """Undirected horizontal visibility graph adjacency for `prices` (length n)."""
    n = len(prices)
    adj = np.zeros((n, n), dtype=np.float64)
    for i in range(n - 1):
        pi = prices[i]
        for j in range(i + 1, n):
            pj = prices[j]
            slope = (pj - pi) / (j - i)
            blocked = False
            for k in range(i + 1, j):
                if prices[k] >= pi + slope * (k - i):
                    blocked = True
                    break
            if not blocked:
                adj[i, j] = adj[j, i] = 1.0
    return adj


def _visible_from_last(prices: np.ndarray) -> float:
    """O(window) proxy: fraction of prior bars visible from the last bar."""
    n = len(prices)
    if n < 3:
        return 0.0
    j, pj = n - 1, prices[-1]
    count = 0
    for i in range(n - 2, -1, -1):
        pi = prices[i]
        blocked = False
        for k in range(i + 1, j):
            if prices[k] >= pi + (pj - pi) * (k - i) / (j - i):
                blocked = True
                break
        if not blocked:
            count += 1
    return count / max(n - 1, 1)


def normalised_avg_degree(prices: np.ndarray, *, fast: bool = False) -> float:
    """Mean node degree / (n-1). `fast=True` uses endpoint visibility (backtest speed)."""
    if fast:
        return _visible_from_last(prices)
    n = len(prices)
    if n < 3:
        return 0.0
    adj = visibility_adjacency(prices)
    return float(adj.sum(axis=1).mean() / max(n - 1, 1))


def regime_label(prices: np.ndarray, threshold: float = DEFAULT_THRESHOLD, *, fast: bool = False) -> str:
    """'trend' if graph looks structured; else 'mean_revert' (choppy seas)."""
    return "trend" if normalised_avg_degree(prices, fast=fast) >= threshold else "mean_revert"


def signal_from_regime(prices: np.ndarray, regime: str, momentum_bars: int = 8) -> float:
    """+1 long / -1 short from regime. Uses only data up to the last bar."""
    n = len(prices)
    if n < momentum_bars + 1:
        return 0.0
    current = prices[-1]
    if regime == "trend":
        # Structured seas — sail with the swell (2h momentum on M15).
        return 1.0 if current > prices[-1 - momentum_bars] else -1.0
    # Choppy seas — fade the stretch vs session mean.
    return 1.0 if current < prices.mean() else -1.0


def position_at_bar(
    close: np.ndarray, i: int, window: int, threshold: float, *, fast: bool = True,
) -> float:
    """Position decided at bar `i` using the trailing `window` closes (inclusive)."""
    if i < window - 1:
        return 0.0
    w = close[i - window + 1 : i + 1]
    regime = regime_label(w, threshold, fast=fast)
    sig = signal_from_regime(w, regime)
    return sig if sig != 0.0 else -1.0
