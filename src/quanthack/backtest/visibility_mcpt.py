"""Visibility-Geometric strategy validation — same 4-stage MCPT gate as EMA.

VG-Regime Trader (bucket `visibility_geometric`): HVG on rolling M15 windows
(Lacasa et al. 2008; geometry motivation from Gregnanin et al. 2026 Time-Geometric,
arXiv:2605.21192). Structured geometry → trend-follow; choppy → mean-revert.
Grid-search (window, threshold), then in-sample MCPT, walk-forward, walk-forward MCPT.
Profitability gate only — not forecast R².
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from quanthack.backtest.mcpt import (
    MCPTResult,
    WalkForwardResult,
    insample_mcpt,
    permute_close,
    profit_factor,
    sharpe,
    total_return,
    walk_forward_mcpt,
)
from quanthack.backtest.visibility_graph import position_at_bar

WINDOW_GRID: list[int] = [32, 48]              # 8h, 12h on M15
THRESHOLD_GRID: list[float] = [0.45, 0.55]
MAX_BARS: int = 2500                           # last N bars for graph backtest (matches WF minimum)


def strategy_returns(
    close: np.ndarray,
    window: int,
    threshold: float,
    cost: float = 0.0,
) -> np.ndarray:
    """Per-bar net log returns of the visibility-geometric rule."""
    n = len(close)
    if n < window + 2:
        return np.array([])
    log_close = np.log(close)
    rets = np.diff(log_close)
    pos = np.zeros(n, dtype=float)
    for i in range(window - 1, n):
        pos[i] = position_at_bar(close, i, window, threshold)
    gross = pos[:-1] * rets
    flips = np.abs(np.diff(pos[:-1])) / 2.0
    cost_vec = np.zeros_like(gross)
    cost_vec[1:] = flips * cost
    return gross - cost_vec


def _grid() -> list[tuple[int, float]]:
    return [(w, t) for w in WINDOW_GRID for t in THRESHOLD_GRID]


def optimise(close: np.ndarray, cost: float = 0.0) -> tuple[int, float, float]:
    best_w, best_t, best_pf = WINDOW_GRID[0], THRESHOLD_GRID[0], -float("inf")
    for w, t in _grid():
        pf = profit_factor(strategy_returns(close, w, t, cost))
        if pf > best_pf:
            best_pf, best_w, best_t = pf, w, t
    return best_w, best_t, best_pf


def _optimise_on_grid(close: np.ndarray, cost: float, grid: list[tuple[int, float]]) -> tuple[int, float, float]:
    best_w, best_t, best_pf = grid[0][0], grid[0][1], -float("inf")
    for w, t in grid:
        pf = profit_factor(strategy_returns(close, w, t, cost))
        if pf > best_pf:
            best_pf, best_w, best_t = pf, w, t
    return best_w, best_t, best_pf


def insample_mcpt_visibility(
    close: np.ndarray,
    cost: float = 0.0,
    n_perm: int = 200,
    seed: int = 42,
) -> MCPTResult:
    rng = np.random.default_rng(seed)
    grid = _grid()
    best_w, best_t, real_pf = _optimise_on_grid(close, cost, grid)
    perm_better = 0
    for _ in range(n_perm):
        perm_close = permute_close(close, rng)
        _, _, perm_pf = _optimise_on_grid(perm_close, cost, grid)
        if perm_pf >= real_pf:
            perm_better += 1
    p_value = (1 + perm_better) / (n_perm + 1)
    return MCPTResult(real_pf, p_value, n_perm, perm_better, best_lambda=0.0)


def walk_forward_visibility(
    close: np.ndarray,
    train: int = 2000,
    step: int = 250,
    cost: float = 0.0,
) -> WalkForwardResult:
    n = len(close)
    grid = _grid()
    oos_returns: list[float] = []
    configs: list[tuple[int, float]] = []
    steps = 0
    start = train
    while start < n - 1:
        end = min(start + step, n)
        window = close[start - train:start]
        best_w, best_t, _ = _optimise_on_grid(window, cost, grid)
        seg = close[start - 1:end]
        seg_ret = strategy_returns(seg, best_w, best_t, cost)
        oos_returns.extend(seg_ret.tolist())
        configs.append((best_w, best_t))
        steps += 1
        start = end
    arr = np.array(oos_returns, dtype=float)
    return WalkForwardResult(
        returns=arr,
        profit_factor=profit_factor(arr),
        sharpe=sharpe(arr),
        total_return=total_return(arr),
        num_steps=steps,
        lambdas=[float(c[0]) for c in configs],  # reuse field: window stored here
    )


def walk_forward_mcpt_visibility(
    close: np.ndarray,
    train: int = 2000,
    step: int = 250,
    cost: float = 0.0,
    n_perm: int = 100,
    seed: int = 7,
) -> MCPTResult:
    rng = np.random.default_rng(seed)
    real = walk_forward_visibility(close, train, step, cost)
    real_pf = real.profit_factor
    perm_better = 0
    for _ in range(n_perm):
        perm_close = permute_close(close, rng, start=train)
        perm_wf = walk_forward_visibility(perm_close, train, step, cost)
        if perm_wf.profit_factor >= real_pf:
            perm_better += 1
    p_value = (1 + perm_better) / (n_perm + 1)
    return MCPTResult(real_pf, p_value, n_perm, perm_better)


@dataclass
class VisibilityValidationReport:
    symbol: str
    num_bars: int
    insample_window: int
    insample_threshold: float
    insample_pf: float
    insample_p: float
    wf: dict
    wf_p: float
    passed: bool
    reason: str

    def to_dict(self) -> dict:
        return {
            "symbol": self.symbol,
            "num_bars": self.num_bars,
            "insample_window": self.insample_window,
            "insample_threshold": self.insample_threshold,
            "insample_pf": round(self.insample_pf, 4),
            "insample_p": round(self.insample_p, 4),
            "walk_forward": self.wf,
            "wf_p": round(self.wf_p, 4),
            "passed": self.passed,
            "reason": self.reason,
        }


def cpcv_validate_visibility(
    close: np.ndarray,
    cost: float = 0.0,
    n_groups: int = 8,
    test_groups: int = 2,
    embargo_pct: float = 0.01,
):
    """CPCV + PBO for the visibility-geometric grid."""
    from quanthack.backtest.cpcv import cpcv_validate_matrix

    grid = _grid()
    rows = [strategy_returns(close, w, t, cost) for w, t in grid]
    if not rows or len(rows[0]) == 0:
        from quanthack.backtest.cpcv import CPCVResult
        return CPCVResult(0.0, 0, 0.0, 0.0, 1.0, float(WINDOW_GRID[0]))
    R = np.vstack(rows)
    labels = [float(w) for w, _ in grid]
    return cpcv_validate_matrix(R, labels, n_groups, test_groups, embargo_pct)


def validate_symbol_visibility(
    close: np.ndarray,
    symbol: str,
    cost: float = 0.0,
    train: int = 2000,
    step: int = 250,
    insample_perm: int = 200,
    wf_perm: int = 100,
    alpha: float = 0.05,
) -> VisibilityValidationReport:
    n = len(close)
    if n > MAX_BARS:
        close = close[-MAX_BARS:]
        n = len(close)
    if n < train + 2 * step:
        return VisibilityValidationReport(
            symbol, n, WINDOW_GRID[0], THRESHOLD_GRID[0], 0.0, 1.0, {}, 1.0, False,
            f"insufficient data ({n} bars, need >= {train + 2 * step})",
        )

    best_w, best_t, _ = optimise(close, cost)
    ins = insample_mcpt_visibility(close, cost, insample_perm)
    # Re-run optimise to attach best window/threshold to ins result
    ins_w, ins_t, ins_pf = optimise(close, cost)
    ins.real_pf = ins_pf
    ins.best_lambda = 0.0  # unused

    wf = walk_forward_visibility(close, train, step, cost)
    wf_mcpt = walk_forward_mcpt_visibility(close, train, step, cost, wf_perm)

    reasons = []
    if ins.p_value > alpha:
        reasons.append(f"in-sample MCPT not significant (p={ins.p_value:.3f})")
    if wf.profit_factor <= 1.0:
        reasons.append(f"walk-forward PF <= 1 ({wf.profit_factor:.3f})")
    if wf_mcpt.p_value > alpha:
        reasons.append(f"walk-forward MCPT not significant (p={wf_mcpt.p_value:.3f})")

    passed = not reasons
    return VisibilityValidationReport(
        symbol=symbol,
        num_bars=n,
        insample_window=ins_w,
        insample_threshold=ins_t,
        insample_pf=ins.real_pf,
        insample_p=ins.p_value,
        wf=wf.to_dict(),
        wf_p=wf_mcpt.p_value,
        passed=passed,
        reason="passed all 4 stages" if passed else "; ".join(reasons),
    )
