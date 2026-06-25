"""Deflated Sharpe Ratio (DSR) — an OFFLINE validation guard only.

Bailey & Lopez de Prado (2014), "The Deflated Sharpe Ratio: Correcting for
Selection Bias, Backtest Overfitting and Non-Normality" (SSRN 2460551).

This statistic NEVER appears in the competition score. It is a backtest-selection
guard: it discounts an in-sample Sharpe for (a) the number of trials we ran while
optimising lambda, and (b) the non-normality (skew / kurtosis) of the returns. We
only use it to decide which lambda is allowed to survive the validation gate
(`DSR > 0`). Do not confuse it with the *scored* Sharpe (mean/std of 15-min equity
returns), which is a property of the live equity curve, not of a backtest.

Everything is pure NumPy on a per-bar return array so it runs fast inside the
permutation / CPCV loops and is unit-testable without a broker.
"""

from __future__ import annotations

import math

import numpy as np

# Euler-Mascheroni constant — used for the expected maximum of N Gaussian trials.
_EULER_GAMMA = 0.5772156649015329


def _norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def _norm_ppf(p: float) -> float:
    """Inverse standard-normal CDF (Acklam's rational approximation)."""
    if p <= 0.0:
        return -math.inf
    if p >= 1.0:
        return math.inf
    a = [-3.969683028665376e01, 2.209460984245205e02, -2.759285104469687e02,
         1.383577518672690e02, -3.066479806614716e01, 2.506628277459239e00]
    b = [-5.447609879822406e01, 1.615858368580409e02, -1.556989798598866e02,
         6.680131188771972e01, -1.328068155288572e01]
    c = [-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e00,
         -2.549732539343734e00, 4.374664141464968e00, 2.938163982698783e00]
    d = [7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e00,
         3.754408661907416e00]
    p_low, p_high = 0.02425, 1.0 - 0.02425
    if p < p_low:
        q = math.sqrt(-2.0 * math.log(p))
        return (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / \
               ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0)
    if p <= p_high:
        q = p - 0.5
        r = q * q
        return (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q / \
               (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1.0)
    q = math.sqrt(-2.0 * math.log(1.0 - p))
    return -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / \
            ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0)


def sharpe_per_obs(returns: np.ndarray) -> float:
    """Non-annualised, per-observation Sharpe = mean / std. This is the SR the
    DSR formula expects (NOT the sqrt(N)-scaled one used elsewhere)."""
    if len(returns) < 2:
        return 0.0
    std = float(returns.std(ddof=1))
    if std <= 1e-12:
        return 0.0
    return float(returns.mean() / std)


def probabilistic_sharpe_ratio(
    sr: float, n_obs: int, skew: float, kurt: float, sr_benchmark: float = 0.0
) -> float:
    """PSR: P(true SR > benchmark SR) given observed SR, sample size and the
    return distribution's skew / (non-excess) kurtosis."""
    if n_obs < 2:
        return 0.0
    denom = 1.0 - skew * sr + ((kurt - 1.0) / 4.0) * sr * sr
    if denom <= 0:
        return 0.0
    z = (sr - sr_benchmark) * math.sqrt(n_obs - 1) / math.sqrt(denom)
    return _norm_cdf(z)


def expected_max_sharpe(sr_trials_std: float, n_trials: int) -> float:
    """Expected maximum of `n_trials` independent N(0, sr_trials_std^2) Sharpe
    estimates — the benchmark a real edge must beat (selection-bias adjustment)."""
    if n_trials < 2 or sr_trials_std <= 0:
        return 0.0
    e1 = _norm_ppf(1.0 - 1.0 / n_trials)
    e2 = _norm_ppf(1.0 - 1.0 / (n_trials * math.e))
    return float(sr_trials_std * ((1.0 - _EULER_GAMMA) * e1 + _EULER_GAMMA * e2))


def deflated_sharpe_ratio(
    returns: np.ndarray,
    sr_trials: list[float] | np.ndarray,
) -> dict:
    """Deflated Sharpe Ratio of `returns`, deflated by the dispersion of the
    Sharpe estimates observed across all optimisation `sr_trials`.

    Returns a dict with the deflated SR (a probability in [0, 1]), the observed
    per-obs Sharpe, and the selection-bias benchmark. Gate the survivor on
    `dsr > 0.5` (i.e. statistically better than the best-of-N-trials fluke);
    the architecture doc's coarser `DSR > 0` gate maps to dsr meaningfully above
    the degenerate 0.
    """
    n = len(returns)
    sr = sharpe_per_obs(returns)
    skew = float(_skew(returns))
    kurt = float(_kurtosis(returns))  # non-excess (normal == 3)

    trials = np.asarray(list(sr_trials), dtype=float)
    sr_trials_std = float(trials.std(ddof=1)) if len(trials) > 1 else abs(sr)
    sr0 = expected_max_sharpe(sr_trials_std, max(len(trials), 2))

    dsr = probabilistic_sharpe_ratio(sr, n, skew, kurt, sr_benchmark=sr0)
    return {
        "dsr": round(dsr, 4),
        "sharpe_per_obs": round(sr, 6),
        "sr_benchmark": round(sr0, 6),
        "n_trials": int(len(trials)),
        "skew": round(skew, 4),
        "kurtosis": round(kurt, 4),
    }


def _skew(x: np.ndarray) -> float:
    if len(x) < 3:
        return 0.0
    m = x.mean()
    s = x.std()
    if s <= 1e-12:
        return 0.0
    return float(np.mean(((x - m) / s) ** 3))


def _kurtosis(x: np.ndarray) -> float:
    """Non-excess kurtosis (Gaussian == 3.0)."""
    if len(x) < 4:
        return 3.0
    m = x.mean()
    s = x.std()
    if s <= 1e-12:
        return 3.0
    return float(np.mean(((x - m) / s) ** 4))
