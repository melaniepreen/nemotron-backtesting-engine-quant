"""Robust backtesting engine — the 4-stage validation methodology.

A strategy is only trusted if it survives all four stages, in order:

  1. In-sample optimisation      — grid-search the EMA parameter on the
                                    training data, pick the best by profit factor.
  2. In-sample MCPT              — Monte Carlo Permutation Test: re-optimise on
                                    many shuffled copies of the SAME data. If the
                                    real edge isn't better than ~95% of random
                                    edges, it is just curve-fit noise.
  3. Walk-forward test           — re-optimise on a rolling window and trade the
                                    next unseen window. Measures true OOS edge.
  4. Walk-forward MCPT           — permute the OOS region and re-run the whole
                                    walk-forward. Final significance check.

The strategy itself is deliberately simple: a single one-sided EMA. Position is
+1 (long) when the EMA sits above price and -1 (short) when below — the same
mean-reversion rule the live StableExpert uses, so the backtest and live signal
are identical.

Everything here is pure NumPy on a close-price array, so it is fast enough to run
hundreds of permutations per symbol and is unit-testable without a broker.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

# Discrete EMA smoothing grid (alpha). Kept small + sensible: low alpha = slow,
# calmer pairs; higher alpha = faster reaction.
LAM_GRID: list[float] = [0.02, 0.05, 0.08, 0.10, 0.15, 0.20, 0.30]

# M15 bar counts per calendar year (approximate; used when --train-years is set).
M15_BARS_PER_YEAR_FOREX = 96 * 252  # ~96 M15 bars / FX session day, 252 days
M15_BARS_PER_YEAR_247 = int(365.25 * 24 * 4)  # crypto / 24-7 markets


def bars_per_year_m15(symbol: str, *, crypto_symbols: frozenset[str] | set[str]) -> int:
    """Approximate M15 bars in one calendar year for walk-forward sizing."""
    if symbol in crypto_symbols:
        return M15_BARS_PER_YEAR_247
    return M15_BARS_PER_YEAR_FOREX


def resolve_walk_forward_bars(
    symbol: str,
    *,
    train_years: float = 1.0,
    step_years: float = 0.25,
    train_bars: int | None = None,
    step_bars: int | None = None,
    crypto_symbols: frozenset[str] | set[str] = frozenset(),
) -> tuple[int, int]:
    """Convert year-based walk-forward windows to bar counts (per symbol).

    Explicit ``train_bars`` / ``step_bars`` override the year fractions when set.
    """
    bpy = bars_per_year_m15(symbol, crypto_symbols=crypto_symbols)
    train = train_bars if train_bars is not None else max(1, int(train_years * bpy))
    step = step_bars if step_bars is not None else max(1, int(step_years * bpy))
    return train, step


# ---------------------------------------------------------------------------
# Strategy primitives
# ---------------------------------------------------------------------------

def ema(prices: np.ndarray, lam: float) -> np.ndarray:
    """One-sided exponential moving average (uses only past + current data)."""
    out = np.empty_like(prices, dtype=float)
    out[0] = prices[0]
    one_minus = 1.0 - lam
    for i in range(1, len(prices)):
        out[i] = lam * prices[i] + one_minus * out[i - 1]
    return out


def ema_positions(close: np.ndarray, lam: float) -> np.ndarray:
    """Position decided at each bar from data up to and including that bar.

    Mirrors StableExpert.decide: buy (long) when the EMA forecast is above the
    current price, sell (short) otherwise. Returns +1 / -1 per bar.
    """
    e = ema(close, lam)
    return np.where(e > close, 1.0, -1.0)


def strategy_returns(close: np.ndarray, lam: float, cost: float = 0.0) -> np.ndarray:
    """Per-bar net log returns of the EMA rule on `close`.

    `cost` is the round-trip cost in *log-return units* charged whenever the
    position flips. The position decided at bar i is applied to the return from
    bar i to i+1, so there is no look-ahead.
    """
    if len(close) < 3:
        return np.array([])
    log_close = np.log(close)
    rets = np.diff(log_close)            # rets[i] = return from bar i -> i+1
    pos = ema_positions(close, lam)      # pos[i] decided using info up to bar i
    gross = pos[:-1] * rets              # realised on the next bar
    # Charge cost when the position changes between consecutive bars.
    flips = np.abs(np.diff(pos[:-1])) / 2.0  # 0 or 1 per change
    cost_vec = np.zeros_like(gross)
    cost_vec[1:] = flips * cost
    return gross - cost_vec


# ---------------------------------------------------------------------------
# Performance metrics
# ---------------------------------------------------------------------------

def profit_factor(returns: np.ndarray) -> float:
    """Sum of wins / sum of losses. The MCPT objective (NeuroTrader convention)."""
    if len(returns) == 0:
        return 0.0
    wins = returns[returns > 0].sum()
    losses = -returns[returns < 0].sum()
    if losses <= 1e-12:
        return float("inf") if wins > 0 else 0.0
    return float(wins / losses)


def sharpe(returns: np.ndarray) -> float:
    """Annualised-agnostic Sharpe: mean/std scaled by sqrt(N) (per-bar basis)."""
    if len(returns) < 2:
        return 0.0
    std = returns.std()
    if std <= 1e-12:
        return 0.0
    return float(returns.mean() / std * math.sqrt(len(returns)))


def total_return(returns: np.ndarray) -> float:
    return float(returns.sum())


# ---------------------------------------------------------------------------
# Multiple-testing correction (Benjamini-Hochberg FDR)
# ---------------------------------------------------------------------------

def benjamini_hochberg(pvals: dict[str, float], alpha: float = 0.05) -> dict[str, bool]:
    """Benjamini-Hochberg FDR control across the per-symbol p-values.

    Running 15 symbols through MCPT means ~15 independent tests, so a naive
    p<=0.05 per symbol would expect ~0.75 false survivors by chance. BH controls
    the expected *false discovery rate*: sort the m p-values ascending, find the
    largest k with p_(k) <= (k/m)*alpha, and reject (accept as significant) all
    hypotheses up to that k. Returns {symbol: passes_fdr}.
    (Harvey, Liu & Zhu 2016 recommend exactly this for the multiple-trials problem.)
    """
    if not pvals:
        return {}
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m = len(items)
    threshold_rank = 0
    for k, (_, p) in enumerate(items, start=1):
        if p <= (k / m) * alpha:
            threshold_rank = k
    cutoff = items[threshold_rank - 1][1] if threshold_rank > 0 else -1.0
    return {sym: (p <= cutoff) for sym, p in pvals.items()}


# ---------------------------------------------------------------------------
# Bar permutation (the heart of the Monte Carlo Permutation Test)
# ---------------------------------------------------------------------------

def permute_close(close: np.ndarray, rng: np.random.Generator, start: int = 0) -> np.ndarray:
    """Return a permuted close series that preserves the return distribution
    but destroys serial structure.

    Log returns from index `start` onward are shuffled and re-accumulated, so
    everything before `start` is left intact (used by the walk-forward MCPT to
    keep the first training window real). A strategy with a genuine edge relies
    on serial structure, so it should perform far worse on these shuffles.
    """
    log_close = np.log(close)
    out = log_close.copy()
    rets = np.diff(log_close[start:])
    perm = rng.permutation(rets)
    out[start + 1:] = log_close[start] + np.cumsum(perm)
    return np.exp(out)


# ---------------------------------------------------------------------------
# Stage 1 — In-sample optimisation
# ---------------------------------------------------------------------------

def optimise(close: np.ndarray, cost: float = 0.0, grid: list[float] | None = None) -> tuple[float, float]:
    """Grid-search the EMA parameter; return (best_lambda, best_profit_factor)."""
    grid = grid or LAM_GRID
    best_lam = grid[0]
    best_pf = -float("inf")
    for lam in grid:
        pf = profit_factor(strategy_returns(close, lam, cost))
        if pf > best_pf:
            best_pf = pf
            best_lam = lam
    return best_lam, best_pf


# ---------------------------------------------------------------------------
# Stage 2 — In-sample Monte Carlo Permutation Test
# ---------------------------------------------------------------------------

@dataclass
class MCPTResult:
    real_pf: float
    p_value: float
    n_perm: int
    perm_better: int
    best_lambda: float = 0.0
    perm_pfs: list[float] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "real_pf": round(self.real_pf, 4),
            "p_value": round(self.p_value, 4),
            "n_perm": self.n_perm,
            "perm_better": self.perm_better,
            "best_lambda": self.best_lambda,
        }


def insample_mcpt(
    close: np.ndarray,
    cost: float = 0.0,
    n_perm: int = 200,
    grid: list[float] | None = None,
    seed: int = 42,
) -> MCPTResult:
    """Optimise on real data, then on `n_perm` shuffled copies; return a p-value.

    p = (1 + #{perm PF >= real PF}) / (n_perm + 1). A small p (<= 0.05) means the
    real edge is unlikely to be a fluke of curve-fitting on noise.
    """
    rng = np.random.default_rng(seed)
    best_lam, real_pf = optimise(close, cost, grid)

    perm_better = 0
    perm_pfs: list[float] = []
    for _ in range(n_perm):
        perm_close = permute_close(close, rng)
        _, perm_pf = optimise(perm_close, cost, grid)
        perm_pfs.append(perm_pf)
        if perm_pf >= real_pf:
            perm_better += 1

    p_value = (1 + perm_better) / (n_perm + 1)
    return MCPTResult(real_pf, p_value, n_perm, perm_better, best_lam, perm_pfs)


# ---------------------------------------------------------------------------
# Stage 3 — Walk-forward test
# ---------------------------------------------------------------------------

@dataclass
class WalkForwardResult:
    returns: np.ndarray
    profit_factor: float
    sharpe: float
    total_return: float
    num_steps: int
    lambdas: list[float] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "profit_factor": round(self.profit_factor, 4),
            "sharpe": round(self.sharpe, 4),
            "total_return": round(self.total_return, 6),
            "num_steps": self.num_steps,
            "num_oos_bars": len(self.returns),
            "lambdas_used": sorted(set(self.lambdas)),
        }


def walk_forward(
    close: np.ndarray,
    train: int = 2000,
    step: int = 250,
    cost: float = 0.0,
    grid: list[float] | None = None,
) -> WalkForwardResult:
    """Roll forward: re-optimise on the trailing `train` bars, trade the next
    `step` bars out-of-sample, repeat. Concatenate all OOS returns.
    """
    n = len(close)
    oos_returns: list[float] = []
    lambdas: list[float] = []
    steps = 0
    start = train
    while start < n - 1:
        end = min(start + step, n)
        window = close[start - train:start]
        best_lam, _ = optimise(window, cost, grid)
        # Apply to the OOS segment; include one prior bar so the first position
        # has a return to act on.
        seg = close[start - 1:end]
        seg_ret = strategy_returns(seg, best_lam, cost)
        oos_returns.extend(seg_ret.tolist())
        lambdas.append(best_lam)
        steps += 1
        start = end

    arr = np.array(oos_returns, dtype=float)
    return WalkForwardResult(
        returns=arr,
        profit_factor=profit_factor(arr),
        sharpe=sharpe(arr),
        total_return=total_return(arr),
        num_steps=steps,
        lambdas=lambdas,
    )


# ---------------------------------------------------------------------------
# Stage 4 — Walk-forward Monte Carlo Permutation Test
# ---------------------------------------------------------------------------

def walk_forward_mcpt(
    close: np.ndarray,
    train: int = 2000,
    step: int = 250,
    cost: float = 0.0,
    n_perm: int = 100,
    grid: list[float] | None = None,
    seed: int = 7,
) -> MCPTResult:
    """Run the real walk-forward, then re-run it on `n_perm` series whose OOS
    region (everything after the first training window) is permuted.

    Keeping the first training block real means each permutation still seeds the
    very first optimisation with genuine data — only the unseen future is
    shuffled, which is exactly what we want to test for spurious OOS edge.
    """
    rng = np.random.default_rng(seed)
    real = walk_forward(close, train, step, cost, grid)
    real_pf = real.profit_factor

    perm_better = 0
    for _ in range(n_perm):
        perm_close = permute_close(close, rng, start=train)
        perm_wf = walk_forward(perm_close, train, step, cost, grid)
        if perm_wf.profit_factor >= real_pf:
            perm_better += 1

    p_value = (1 + perm_better) / (n_perm + 1)
    return MCPTResult(real_pf, p_value, n_perm, perm_better)


# ---------------------------------------------------------------------------
# Full pipeline for one symbol
# ---------------------------------------------------------------------------

@dataclass
class ValidationReport:
    symbol: str
    num_bars: int
    insample_lambda: float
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
            "insample_lambda": self.insample_lambda,
            "insample_pf": round(self.insample_pf, 4),
            "insample_p": round(self.insample_p, 4),
            "walk_forward": self.wf,
            "wf_p": round(self.wf_p, 4),
            "passed": self.passed,
            "reason": self.reason,
        }


def validate_symbol(
    close: np.ndarray,
    symbol: str,
    cost: float = 0.0,
    train: int = 2000,
    step: int = 250,
    insample_perm: int = 200,
    wf_perm: int = 100,
    alpha: float = 0.05,
    grid: list[float] | None = None,
) -> ValidationReport:
    """Run all four stages and decide whether the EMA edge is real for `symbol`.

    A symbol passes only if BOTH permutation tests are significant (p <= alpha)
    AND the walk-forward profit factor exceeds 1 (makes money out-of-sample).
    """
    n = len(close)
    if n < train + 2 * step:
        return ValidationReport(
            symbol, n, 0.0, 0.0, 1.0, {}, 1.0, False,
            f"insufficient data ({n} bars, need >= {train + 2 * step})",
        )

    # Stage 1 + 2 — in-sample optimisation and its permutation test.
    ins = insample_mcpt(close, cost, insample_perm, grid)

    # Stage 3 — walk-forward.
    wf = walk_forward(close, train, step, cost, grid)

    # Stage 4 — walk-forward permutation test.
    wf_mcpt = walk_forward_mcpt(close, train, step, cost, wf_perm, grid)

    reasons = []
    if ins.p_value > alpha:
        reasons.append(f"in-sample MCPT not significant (p={ins.p_value:.3f})")
    if wf.profit_factor <= 1.0:
        reasons.append(f"walk-forward PF <= 1 ({wf.profit_factor:.3f})")
    if wf_mcpt.p_value > alpha:
        reasons.append(f"walk-forward MCPT not significant (p={wf_mcpt.p_value:.3f})")

    passed = not reasons
    return ValidationReport(
        symbol=symbol,
        num_bars=n,
        insample_lambda=ins.best_lambda,
        insample_pf=ins.real_pf,
        insample_p=ins.p_value,
        wf=wf.to_dict(),
        wf_p=wf_mcpt.p_value,
        passed=passed,
        reason="passed all 4 stages" if passed else "; ".join(reasons),
    )
