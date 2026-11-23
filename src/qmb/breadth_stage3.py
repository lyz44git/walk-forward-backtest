"""Part 7, Stage 3 (design/breadth_stage3_plan.md): trading the saved forecasts with a slower signal and a buy/hold band.

Trades, costs and returns stay in breadth.account. This module only decides which stocks are held each week.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

from . import breadth


def percentile_ranks(score: pd.Series) -> pd.Series:
    """(position - 0.5) / n within each week, ascending in the score; ties are broken by asset, missing scores dropped."""
    s = score.dropna()
    week = s.index.get_level_values(0).to_numpy(np.int64)
    asset = s.index.get_level_values(1).to_numpy(np.int64)
    order = np.lexsort((asset, s.to_numpy(float), week))
    w, a = week[order], asset[order]
    starts = np.r_[True, w[1:] != w[:-1]]
    group = np.cumsum(starts) - 1
    first = np.flatnonzero(starts)
    position = np.arange(len(w)) - first[group] + 1
    size = np.diff(np.r_[first, len(w)])[group]
    index = pd.MultiIndex.from_arrays([w, a], names=["week", "asset"])
    return pd.Series((position - 0.5) / size, index=index).sort_index()


def smoothed_signal(ranks: pd.Series, weeks: int) -> pd.Series:
    """Mean rank over the current and previous weeks-1 scheduled weeks; a stock needs all of them, and a gap restarts the count."""
    if weeks == 1:
        return ranks.copy()
    week = ranks.index.get_level_values(0).to_numpy(np.int64)
    asset = ranks.index.get_level_values(1).to_numpy(np.int64)
    order = np.lexsort((week, asset))
    w, a, r = week[order], asset[order], ranks.to_numpy(float)[order]
    if len(r) < weeks:
        return pd.Series(dtype=float, index=pd.MultiIndex.from_arrays([[], []], names=["week", "asset"]))
    starts = np.r_[True, (a[1:] != a[:-1]) | (w[1:] != w[:-1] + 1)]
    run = np.cumsum(starts) - 1
    position = np.arange(len(r)) - np.flatnonzero(starts)[run]
    keep = np.flatnonzero(position >= weeks - 1)
    means = np.lib.stride_tricks.sliding_window_view(r, weeks).mean(axis=1)[keep - (weeks - 1)]
    index = pd.MultiIndex.from_arrays([w[keep], a[keep]], names=["week", "asset"])
    return pd.Series(means, index=index).sort_index()


def band_targets(signal: pd.Series, buy: float, hold: float, weeks) -> dict:
    """Weights for each week: enter inside `buy`, stay inside `hold`, equal weight, 100% per leg, shorts mirrored.

    A held stock with no signal this week is sold. With hold no wider than buy this is a plain top and bottom quantile book.
    """
    week = signal.index.get_level_values(0).to_numpy(np.int64)
    asset = signal.index.get_level_values(1).to_numpy(np.int64)
    order = np.lexsort((asset, signal.to_numpy(float), week))
    w, a = week[order], asset[order]
    weeks = np.asarray(weeks, np.int64)
    lefts, rights = np.searchsorted(w, weeks, "left"), np.searchsorted(w, weeks, "right")
    held_long, held_short = np.empty(0, np.int64), np.empty(0, np.int64)
    out = {}
    for t, i, j in zip(weeks.tolist(), lefts.tolist(), rights.tolist()):
        names, n = a[i:j], j - i
        if n < 2:
            held_long, held_short = np.empty(0, np.int64), np.empty(0, np.int64)
            out[t] = pd.Series(dtype=float)
            continue
        k_buy = max(1, int(round(buy * n)))
        k_hold = int(math.floor(hold * n + 1e-9))
        top_hold = names[n - k_hold:] if k_hold else names[:0]
        bottom_hold = names[:k_hold]
        held_long = np.union1d(names[n - k_buy:], held_long[np.isin(held_long, top_hold)])
        held_short = np.union1d(names[:k_buy], held_short[np.isin(held_short, bottom_hold)])
        if np.intersect1d(held_long, held_short).size:
            raise ValueError(f"long and short legs overlap in week {t}")
        out[t] = pd.Series(np.r_[np.full(len(held_long), 1.0 / len(held_long)), np.full(len(held_short), -1.0 / len(held_short))],
                           index=np.r_[held_long, held_short])
    return out


def trade_log(targets: dict, returns: pd.DataFrame, costs_bps: pd.DataFrame) -> pd.DataFrame:
    """One row per stock traded each week, with the drift of breadth.account: week, asset, before, after, cost_bps."""
    frames, drifted = [], pd.Series(dtype=float)
    for week in returns.index:
        target = targets.get(week, pd.Series(dtype=float))
        names = drifted.index.union(target.index)
        before, after = drifted.reindex(names, fill_value=0.0).to_numpy(), target.reindex(names, fill_value=0.0).to_numpy()
        traded = before != after
        cost = costs_bps.loc[week].reindex(names).fillna(breadth.COST_CAP_BPS).to_numpy()
        frames.append(pd.DataFrame({"week": week, "asset": names.to_numpy(np.int64)[traded], "before": before[traded],
                                    "after": after[traded], "cost_bps": cost[traded]}))
        week_return = returns.loc[week].reindex(target.index).fillna(0.0)
        gross = float((target * week_return).sum())
        grown = target * (1.0 + week_return)
        drifted = grown / (1.0 + gross) if (1.0 + gross) > 0 else grown * 0.0
    return pd.concat(frames, ignore_index=True)


def classify_trades(log: pd.DataFrame) -> pd.DataFrame:
    """Add traded weight, its long-leg and short-leg parts, and whether the trade opens, closes or flips a position."""
    out = log.copy()
    before, after = out["before"].to_numpy(), out["after"].to_numpy()
    out["traded"] = np.abs(after - before)
    out["traded_long"] = np.abs(np.maximum(after, 0.0) - np.maximum(before, 0.0))
    out["traded_short"] = np.abs(np.minimum(after, 0.0) - np.minimum(before, 0.0))
    out["enter_exit"] = (before == 0.0) | (after == 0.0) | (np.sign(before) != np.sign(after))
    return out


def break_even_multiple(gross: pd.Series, cost: pd.Series, borrow: pd.Series) -> float:
    """Multiple of the spread cost at which the mean net return is zero; undefined when the mean cost is zero."""
    mean_cost = float(cost.mean())
    return (float(gross.mean()) - float(borrow.mean())) / mean_cost if mean_cost > 0 else float("nan")


def reading(low: float, high: float) -> str:
    """The plan's three-way reading of an interval."""
    return "positive" if low > 0 else "negative" if high < 0 else "includes zero"
