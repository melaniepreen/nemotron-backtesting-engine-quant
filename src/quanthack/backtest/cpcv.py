"""Combinatorial Purged Cross-Validation (CPCV) — OFFLINE validation guards only.

Lopez de Prado (2018), *Advances in Financial Machine Learning*, ch. 7 & 11-12.

Two guards live here, neither of which ever touches the live trading loop:

  * **CPCV P(positive return)** — instead of a single walk-forward path, split the
    history into N groups, hold out every combination of k groups as the test set
    (C(N, k) backtest paths), purge + embargo the bars around each test block to
    kill look-ahead leakage, re-optimise lambda on the remaining train bars, and
    measure the out-of-sample return. The fraction of paths with a positive OOS
    return is the `P(positive) >= 0.80` gate.

  * **PBO (Probability of Backtest Overfitting)** — via Combinatorially Symmetric
    Cross-Validation (Bailey et al. 2016): how often does the in-sample-best
    lambda land in the *bottom half* of the out-of-sample ranking? A high PBO
    means our selection is fitting noise. Gate `PBO < 0.10`.

Built on the same EMA primitives as `mcpt.py`, so the backtest and the live
signal stay identical.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from itertools import combinations

import numpy as np

from quanthack.backtest.mcpt import LAM_GRID, sharpe, strategy_returns, total_return


def _config_returns(close: np.ndarray, grid: list[float], cost: float) -> tuple[np.ndarray, list[float]]:
    """Per-bar net returns for every lambda. Shape (n_configs, T), T = len(close)-1."""
    rows = [strategy_returns(close, lam, cost) for lam in grid]
    return np.vstack(rows), list(grid)


def _contiguous_blocks(n: int, n_groups: int) -> list[np.ndarray]:
    """Split index range [0, n) into `n_groups` roughly equal contiguous blocks."""
    return [b for b in np.array_split(np.arange(n), n_groups) if len(b) > 0]


@dataclass
class CPCVResult:
    prob_positive: float
    n_paths: int
    mean_oos_return: float
    median_oos_return: float
    pbo: float
    best_lambda_mode: float

    def to_dict(self) -> dict:
        return {
            "prob_positive": round(self.prob_positive, 4),
            "n_paths": self.n_paths,
            "mean_oos_return": round(self.mean_oos_return, 6),
            "median_oos_return": round(self.median_oos_return, 6),
            "pbo": round(self.pbo, 4),
            "best_lambda_mode": self.best_lambda_mode,
        }


def cpcv_validate(
    close: np.ndarray,
    cost: float = 0.0,
    grid: list[float] | None = None,
    n_groups: int = 8,
    test_groups: int = 2,
    embargo_pct: float = 0.01,
) -> CPCVResult:
    """Run CPCV and CSCV-PBO on the EMA rule for one symbol's close series."""
    grid = grid or LAM_GRID
    R, lambdas = _config_returns(close, grid, cost)  # (n_configs, T)
    return cpcv_validate_matrix(R, lambdas, n_groups, test_groups, embargo_pct)


def cpcv_validate_matrix(
    R: np.ndarray,
    config_labels: list,
    n_groups: int = 8,
    test_groups: int = 2,
    embargo_pct: float = 0.01,
) -> CPCVResult:
    """CPCV + PBO on a pre-built (n_configs × T) return matrix."""
    T = R.shape[1]
    if T < n_groups * 4:
        return CPCVResult(0.0, 0, 0.0, 0.0, 1.0, float(config_labels[0]) if config_labels else 0.0)

    blocks = _contiguous_blocks(T, n_groups)
    embargo = max(1, int(round(embargo_pct * T)))

    oos_returns: list[float] = []
    chosen_lambdas: list[float] = []

    for test_combo in combinations(range(len(blocks)), test_groups):
        test_idx = np.concatenate([blocks[g] for g in test_combo])
        test_lo, test_hi = int(test_idx.min()), int(test_idx.max())

        # Purge + embargo: drop train bars adjacent to (and one embargo window
        # after) the test block so leakage can't inflate the OOS estimate.
        train_mask = np.ones(T, dtype=bool)
        train_mask[max(0, test_lo - embargo): min(T, test_hi + 1 + embargo)] = False
        train_idx = np.where(train_mask)[0]
        if len(train_idx) < n_groups:
            continue

        # Optimise lambda IN-SAMPLE (by per-obs Sharpe on the purged train set),
        # then score it OUT-OF-SAMPLE on the held-out test block.
        is_perf = R[:, train_idx].mean(axis=1) / (R[:, train_idx].std(axis=1) + 1e-12)
        best = int(np.argmax(is_perf))
        oos = float(R[best, test_idx].sum())
        oos_returns.append(oos)
        chosen_lambdas.append(config_labels[best])

    if not oos_returns:
        return CPCVResult(0.0, 0, 0.0, 0.0, 1.0, float(config_labels[0]) if config_labels else 0.0)

    arr = np.asarray(oos_returns)
    prob_positive = float((arr > 0).mean())
    pbo = _pbo_cscv(R, n_groups)
    mode_lam = max(set(chosen_lambdas), key=chosen_lambdas.count)

    return CPCVResult(
        prob_positive=prob_positive,
        n_paths=len(oos_returns),
        mean_oos_return=float(arr.mean()),
        median_oos_return=float(np.median(arr)),
        pbo=pbo,
        best_lambda_mode=mode_lam,
    )


def _pbo_cscv(R: np.ndarray, n_groups: int) -> float:
    """Probability of Backtest Overfitting via Combinatorially Symmetric CV.

    Partition the per-config return matrix into S row-blocks, take every split of
    S/2 blocks as in-sample and the complement as out-of-sample, find the IS-best
    config, and record its relative OOS rank. PBO = P(IS-best is below the OOS
    median) = fraction of splits whose rank-logit <= 0.
    """
    T = R.shape[1]
    S = n_groups if n_groups % 2 == 0 else n_groups - 1
    if S < 2:
        return 1.0
    blocks = _contiguous_blocks(T, S)
    if len(blocks) < S:
        S = len(blocks)
        if S < 2:
            return 1.0

    half = S // 2
    logits: list[float] = []
    for is_combo in combinations(range(S), half):
        is_set = set(is_combo)
        is_idx = np.concatenate([blocks[g] for g in range(S) if g in is_set])
        oos_idx = np.concatenate([blocks[g] for g in range(S) if g not in is_set])

        is_perf = R[:, is_idx].mean(axis=1) / (R[:, is_idx].std(axis=1) + 1e-12)
        oos_perf = R[:, oos_idx].mean(axis=1) / (R[:, oos_idx].std(axis=1) + 1e-12)

        n_star = int(np.argmax(is_perf))
        # Relative rank of the IS-best config in the OOS performance ordering.
        order = np.argsort(oos_perf)            # ascending
        rank = int(np.where(order == n_star)[0][0]) + 1
        omega = rank / (len(oos_perf) + 1.0)
        omega = min(max(omega, 1e-6), 1.0 - 1e-6)
        logits.append(math.log(omega / (1.0 - omega)))

    if not logits:
        return 1.0
    return float((np.asarray(logits) <= 0.0).mean())
