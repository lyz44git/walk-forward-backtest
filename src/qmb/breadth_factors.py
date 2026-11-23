"""Part 7, Stage 1 (design/breadth_plan.md): breadth across published predictors, using only what was published by each date."""
from __future__ import annotations

import numpy as np
import pandas as pd

PER_YEAR = 12
MIN_HISTORY = 60                       # months of returns needed before a predictor enters
MIN_ELIGIBLE = 32
BLOCK = 12


def eligibility(returns: pd.DataFrame, publication_year: pd.Series) -> pd.DataFrame:
    """True when a predictor may be held in a month: after its publication year, with 60 earlier months of returns,
    and with a return in that month."""
    out = pd.DataFrame(False, index=returns.index, columns=returns.columns)
    history = returns.notna().cumsum().shift(1).fillna(0)
    for name in returns.columns:
        entry = pd.Period(f"{int(publication_year[name]) + 1}-01", "M")
        if entry > returns.index[-1]:
            continue
        start = max(entry, returns.index[0])
        count_at_entry = history.loc[start, name]
        if count_at_entry >= MIN_HISTORY:
            out.loc[start:, name] = returns.loc[start:, name].notna()
    return out


def first_month(eligible: pd.DataFrame) -> pd.Period:
    counts = eligible.sum(axis=1)
    return counts.index[counts >= MIN_ELIGIBLE][0]


def annual_sharpe(x, axis=0):
    return np.sqrt(PER_YEAR) * np.nanmean(x, axis=axis) / np.nanstd(x, axis=axis, ddof=1)


def random_portfolios(returns: np.ndarray, eligible: np.ndarray, k: int, draws: int, seed: int) -> np.ndarray:
    """Equal-weight portfolios of the first k eligible predictors in a random order fixed for the whole sample (months x draws)."""
    rng = np.random.default_rng(seed)
    T, N = returns.shape
    filled = np.where(eligible, returns, 0.0)
    out = np.empty((T, draws))
    for d in range(draws):
        order = rng.permutation(N)
        held = eligible[:, order]
        chosen = held & (held.cumsum(axis=1) <= k)
        out[:, d] = (filled[:, order] * chosen).sum(axis=1) / chosen.sum(axis=1)
    return out


def bootstrap_indices(n: int, draws: int, block: int = BLOCK, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    idx = np.empty((draws, n), dtype=int)
    for path in idx:
        path[0] = rng.integers(n)
        restart, jump = rng.random(n) < 1.0 / block, rng.integers(n, size=n)
        for i in range(1, n):
            path[i] = jump[i] if restart[i] else (path[i - 1] + 1) % n
    return idx


def log_slope(ks, sharpes) -> float:
    """Log-log slope of the Sharpe ratio on k; not defined when any Sharpe ratio is not positive."""
    sharpes = np.asarray(sharpes, float)
    if (sharpes <= 0).any() or not np.isfinite(sharpes).all():
        return np.nan
    return float(np.polyfit(np.log(ks), np.log(sharpes), 1)[0])


def tangency_long_only(mu: np.ndarray, cov: np.ndarray) -> np.ndarray | None:
    """Long-only weights summing to one with the highest ratio of mean to volatility; None if no mean is positive."""
    import cvxpy as cp
    if (mu <= 0).all():
        return None
    scale = np.sqrt(np.mean(np.diag(cov)))
    L = np.linalg.cholesky(cov / scale ** 2)
    y = cp.Variable(len(mu), nonneg=True)
    problem = cp.Problem(cp.Minimize(cp.sum_squares(L.T @ y)), [(mu / scale) @ y == 1])
    problem.solve(solver=cp.CLARABEL)
    if y.value is None:
        raise RuntimeError(f"solver status {problem.status}")
    w = np.maximum(np.asarray(y.value), 0.0)
    return w / w.sum()


def estimation_window(returns: np.ndarray, t: int, candidates: np.ndarray) -> tuple[np.ndarray, int]:
    """Predictors with no gap in the 60 months before t, and the start of the longest gap-free window they share."""
    recent = np.isfinite(returns[t - MIN_HISTORY:t, :]).all(axis=0)
    kept = np.flatnonzero(candidates & recent)
    complete = np.isfinite(returns[:t, kept]).all(axis=1)
    gaps = np.flatnonzero(~complete)
    return kept, int(gaps[-1] + 1) if len(gaps) else 0


def decay_table(returns: pd.DataFrame, publication_year: pd.Series) -> pd.DataFrame:
    rows = []
    for name in returns.columns:
        cut = pd.Period(f"{int(publication_year[name])}-12", "M")
        series = returns[name].dropna()
        before, after = series.loc[:cut], series.loc[cut + 1:]
        if len(before) >= MIN_HISTORY and len(after) >= MIN_HISTORY:
            rows.append({"predictor": name, "months_before": len(before), "months_after": len(after),
                         "mean_before": before.mean(), "mean_after": after.mean()})
    return pd.DataFrame(rows)
