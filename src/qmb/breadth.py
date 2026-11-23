"""Part 7, Stage 2 (design/breadth_plan.md): stock panel, universe, delisting, costs, industries and accounting.

Everything here works on the panel format of the plan and is tested on synthetic data (tests/test_breadth.py).
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

DAILY_COLUMNS = ["permno", "date", "ret", "dlret", "dlstcd", "prc", "high", "low", "bid", "ask", "vol", "shrout",
                 "shrcd", "exchcd", "siccd"]
COMMON_SHARES = (10, 11)
EXCHANGES = (1, 2, 3)                # NYSE, AMEX, NASDAQ
NYSE = 1
MIN_PRICE = 5.0
SIZE_PERCENTILE = 0.20
SPREAD_WINDOW = 21
RANGE_WINDOW = 63
COST_FLOOR_BPS, COST_CAP_BPS = 1.0, 200.0
BORROW_BPS_PER_YEAR = 50.0
WEEKS_PER_YEAR = 52


def validate_panel(panel: pd.DataFrame) -> pd.DataFrame:
    """Stop on a missing column or a repeated stock-day; return the panel sorted by stock and date."""
    missing = sorted(set(DAILY_COLUMNS) - set(panel.columns))
    if missing:
        raise ValueError(f"missing columns: {missing}")
    if panel.duplicated(["permno", "date"]).any():
        raise ValueError("repeated stock-day rows")
    return panel.sort_values(["permno", "date"]).reset_index(drop=True)


def is_performance_delisting(code) -> np.ndarray:
    code = np.asarray(code, dtype=float)
    return (code == 500) | ((code >= 520) & (code <= 584))


def total_return(ret, dlret, dlstcd, exchcd) -> np.ndarray:
    """Return including delisting: a missing performance-delisting return is -30% (NYSE, AMEX) or -55% (NASDAQ)."""
    ret, dlret, exchcd = (np.asarray(v, dtype=float) for v in (ret, dlret, exchcd))
    filled = dlret.copy()
    missing = np.isnan(filled) & is_performance_delisting(dlstcd)
    filled[missing] = np.where(exchcd[missing] == 3, -0.55, -0.30)
    base, extra = np.where(np.isnan(ret), 0.0, ret), np.where(np.isnan(filled), 0.0, filled)
    out = (1.0 + base) * (1.0 + extra) - 1.0
    out[np.isnan(ret) & np.isnan(filled)] = np.nan
    return out


def market_cap(prc, shrout) -> np.ndarray:
    """Market value in thousands of dollars. CRSP marks a bid-ask midpoint with a negative price."""
    return np.abs(np.asarray(prc, dtype=float)) * np.asarray(shrout, dtype=float)


def universe(day: pd.DataFrame) -> pd.Series:
    """Primary universe on one signal date, using only that row of data: common stock, $5, above the NYSE 20th pct."""
    price = np.abs(day["prc"].to_numpy(dtype=float))
    size = market_cap(day["prc"], day["shrout"])
    listed = day["shrcd"].isin(COMMON_SHARES).to_numpy() & day["exchcd"].isin(EXCHANGES).to_numpy()
    nyse = listed & (day["exchcd"].to_numpy() == NYSE) & np.isfinite(size)
    if not nyse.any():
        return pd.Series(False, index=day.index)
    breakpoint_ = np.quantile(size[nyse], SIZE_PERCENTILE)
    return pd.Series(listed & (price >= MIN_PRICE) & (size > breakpoint_), index=day.index)


def abdi_ranaldo(high: pd.Series, low: pd.Series, close: pd.Series, window: int = RANGE_WINDOW) -> pd.Series:
    """Full proportional spread on each date from the close-high-low estimator, using data up to that date only.

    Each two-day term is 4 (c[t-1] - m[t-1]) (c[t-1] - m[t]), with c the log close and m the log high-low midpoint.
    The terms are averaged over the window, a negative mean is set to zero, and the square root is taken. In simulation
    this recovers spreads above about 50 bps and overstates smaller ones (design/deviations.md, Part 7, item 5).
    """
    c = np.log(np.abs(close))
    mid = (np.log(high) + np.log(low)) / 2.0
    terms = 4.0 * (c.shift(1) - mid.shift(1)) * (c.shift(1) - mid)
    return np.sqrt(terms.rolling(window, min_periods=window // 2).mean().clip(lower=0.0))


def quoted_spread(bid: pd.Series, ask: pd.Series, window: int = SPREAD_WINDOW) -> pd.Series:
    """Mean closing quoted spread over the midpoint; invalid quotes are ignored; needs half the window."""
    bid, ask = bid.where(bid > 0), ask.where(ask > 0)
    mid = (bid + ask) / 2.0
    relative = ((ask - bid) / mid).where((ask > bid) & ((ask - bid) / mid < 0.5))
    return relative.rolling(window, min_periods=window // 2).mean()


def spread_estimate(bid, ask, high, low, close) -> pd.Series:
    """Primary spread: the closing quoted spread where available, otherwise the close-high-low estimate."""
    return quoted_spread(bid, ask).combine_first(abdi_ranaldo(high, low, close))


def one_way_cost_bps(spread) -> np.ndarray:
    """Half the spread in basis points, floored and capped as in the plan. A missing estimate takes the cap."""
    bps = np.asarray(spread, dtype=float) * 1e4 / 2.0
    return np.clip(np.where(np.isnan(bps), COST_CAP_BPS, bps), COST_FLOOR_BPS, COST_CAP_BPS)


def parse_siccodes(text: str) -> list[tuple[int, int, int]]:
    """(first SIC, last SIC, industry number) from the Fama-French Siccodes49 definition file."""
    ranges, industry = [], None
    for line in text.splitlines():
        head = re.match(r"\s*(\d{1,2})\s+[A-Za-z]", line)
        span = re.match(r"\s*(\d{4})-(\d{4})", line)
        if span and industry is not None:
            ranges.append((int(span.group(1)), int(span.group(2)), industry))
        elif head:
            industry = int(head.group(1))
    return ranges


def assign_industry(sic, ranges: list[tuple[int, int, int]], other: int = 49) -> np.ndarray:
    """Industry number of each SIC code; codes outside every range go to Other, as in the French library."""
    sic = np.asarray(sic, dtype=float)
    out = np.full(len(sic), other, dtype=int)
    for first, last, industry in ranges:
        out[(sic >= first) & (sic <= last)] = industry
    return out


def value_weighted(returns: pd.DataFrame, lagged_size: pd.DataFrame, groups: pd.Series) -> pd.DataFrame:
    """Value-weighted return of each group; weights are market values known before the return."""
    out = {}
    for group, members in groups.groupby(groups).groups.items():
        r, w = returns[list(members)], lagged_size[list(members)].where(returns[list(members)].notna())
        out[group] = (r * w).sum(axis=1, min_count=1) / w.sum(axis=1, min_count=1)
    return pd.DataFrame(out)


def long_short_targets(score: pd.Series, quantile: float = 0.2) -> pd.Series:
    """Equal-weight long the top and short the bottom quantile, 100% per leg; empty if a leg cannot be formed."""
    score = score.dropna()
    if score.empty:
        return pd.Series(dtype=float)
    k = max(1, int(round(quantile * len(score))))        # the leg size of engine.portfolio
    order = score.sort_values(kind="mergesort")
    target = pd.Series(0.0, index=score.index)
    target[order.index[-k:]] = 1.0 / k
    target[order.index[:k]] = -1.0 / k
    return target[target != 0.0]


def account(targets: dict, returns: pd.DataFrame, costs_bps: pd.DataFrame) -> pd.DataFrame:
    """Week-by-week long-short accounting with stock-level costs.

    targets[t]      weights chosen at the signal of week t and held over week t's return.
    returns.loc[t]  return of each stock over that holding week, including delisting.
    costs_bps.loc[t] one-way cost of each stock, known at the signal of week t.
    A held stock with no return in a week has left the sample: its position is closed at zero return and at its cost.
    """
    rows, drifted = [], pd.Series(dtype=float)
    for week in returns.index:
        target = targets.get(week, pd.Series(dtype=float))
        names = drifted.index.union(target.index)
        change = target.reindex(names, fill_value=0.0) - drifted.reindex(names, fill_value=0.0)
        cost = costs_bps.loc[week].reindex(names).fillna(COST_CAP_BPS).to_numpy() / 1e4
        trade_cost = float((change.abs().to_numpy() * cost).sum())
        week_return = returns.loc[week].reindex(target.index).fillna(0.0)
        gross = float((target * week_return).sum())
        short = float(-target[target < 0].sum())
        borrow = short * BORROW_BPS_PER_YEAR / 1e4 / WEEKS_PER_YEAR
        rows.append({"week": week, "gross": gross, "cost": trade_cost, "borrow": borrow,
                     "net": gross - trade_cost - borrow, "turnover": float(change.abs().sum()),
                     "names": int(len(target))})
        grown = target * (1.0 + week_return)
        drifted = grown / (1.0 + gross) if (1.0 + gross) > 0 else grown * 0.0
    return pd.DataFrame(rows).set_index("week")


def available_from(rdq, datadate) -> pd.Series:
    """First usable day of an accounting value: the day after the report date, else six months after period end."""
    rdq, datadate = pd.to_datetime(pd.Series(rdq)), pd.to_datetime(pd.Series(datadate))
    return (rdq + pd.Timedelta(days=1)).where(rdq.notna(), datadate + pd.DateOffset(months=6))


def link_compustat(accounts: pd.DataFrame, links: pd.DataFrame) -> pd.DataFrame:
    """Attach a permno to each accounting row within the link's valid dates (primary links of type LC or LU)."""
    keep = links[links["linktype"].isin(["LC", "LU"]) & links["linkprim"].isin(["P", "C"])].copy()
    keep["linkdt"] = pd.to_datetime(keep["linkdt"])
    keep["linkenddt"] = pd.to_datetime(keep["linkenddt"]).fillna(pd.Timestamp.max.normalize())
    merged = accounts.merge(keep[["gvkey", "permno", "linkdt", "linkenddt"]], on="gvkey")
    date = pd.to_datetime(merged["datadate"])
    return merged[(date >= merged["linkdt"]) & (date <= merged["linkenddt"])].drop(columns=["linkdt", "linkenddt"])
