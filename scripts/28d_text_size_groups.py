"""Part 10: the word-count book by size group (design/deviations.md, item 54). Descriptive; no test is run again.

Run with a Python that reads the WRDS files, after `scripts/28_text_tests.py prepare`. Splits the Part 10 universe at
each signal date at the NYSE median market value (large above it, small from the NYSE 20th percentile to it) and forms
the value-weighted word-count book within each group. Writes reports/text/size_groups.csv and
reports/text/size_groups_monthly.csv.

Usage: WRDS_DATA_DIR=... python scripts/28d_text_size_groups.py
"""
from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from qmb import breadth_stage2 as s2, native  # noqa: E402

spec = importlib.util.spec_from_file_location("tt", ROOT / "scripts" / "28_text_tests.py")
tt = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tt)

GROUPS = {"large": "big", "small": "small"}     # label here -> label of breadth_stage2.signal_groups
PERIODS = {"2015-2025": tt.TEST, "1996-2014": tt.EARLY, "1996-2025": (tt.EARLY[0], tt.TEST[1])}


def signal_date_rows(sched: pd.DataFrame) -> pd.DataFrame:
    """CRSP rows on the signal dates only, with the columns signal_groups needs."""
    dates = set(pd.DatetimeIndex(sched.signal))
    out = []
    for f in sorted((tt.DATA / "crsp_daily").glob("y[0-9]*.parquet")):
        if int(f.stem[1:]) < tt.FIRST_YEAR:
            continue
        year = s2._map_year(pd.read_parquet(f, columns=s2.DAILY_READ))
        out.append(year.loc[year.date.isin(dates), ["permno", "date", "prc", "shrout", "shrcd", "exchcd"]])
    return pd.concat(out, ignore_index=True)


def label_size(grid: pd.DataFrame, groups: pd.DataFrame) -> pd.Series:
    """The size group of each grid row from (week, permno); missing where the stock has no group that week."""
    key = groups[["week", "permno"]].astype("int64").assign(group=groups["group"].to_numpy())
    key = key.drop_duplicates(["week", "permno"])
    m = grid[["week", "permno"]].astype("int64").merge(key, on=["week", "permno"], how="left")
    return pd.Series(m["group"].to_numpy(), index=grid.index)


def leg_sizes(grid: pd.DataFrame, column: str) -> float:
    """Median over months of the number of stocks in the long leg."""
    counts = []
    for _, g in grid[grid[column].notna()].groupby("week"):
        n = g.permno.nunique()
        if n >= 10:
            counts.append(int(np.floor(n / 5)))
    return float(np.median(counts)) if counts else np.nan


def main() -> None:
    days = pd.DatetimeIndex(np.load(tt.WORK / "days.npy"))
    sched = pd.read_parquet(tt.WORK / "sched.parquet")
    sched["hold"] = pd.PeriodIndex(sched.hold, freq="M")
    members = pd.read_parquet(tt.WORK / "members.parquet")
    monthly = pd.read_parquet(tt.WORK / "monthly_returns.parquet")
    costs = pd.read_parquet(tt.WORK / "costs.parquet")
    grid = tt.signal_grid(members, sched, tt.filings_by_stock(days))
    grid["word"] = grid.sim_word.where(grid.valid)
    groups = s2.signal_groups(signal_date_rows(sched), sched)
    grid["size_group"] = label_size(grid, groups)
    tt.log("rows without a size group:", int(grid.size_group.isna().sum()), "of", len(grid))
    series, legs = {}, {}
    for label, code in GROUPS.items():
        col = f"word_{label}"
        grid[col] = grid.word.where(grid.size_group == code)
        book = tt.run_book(grid, col, monthly, costs)
        for c in ("gross", "net", "turnover"):
            series[f"{label}_{c}"] = book[c]
        legs[label] = leg_sizes(grid, col)
    s = pd.DataFrame(series)
    s.index = sched.hold.to_numpy()[s.index].astype(str)
    s.to_csv(tt.OUT / "size_groups_monthly.csv", float_format="%.6f")
    p = pd.PeriodIndex(s.index, freq="M")
    rows = []
    for label in GROUPS:
        for period, (lo, hi) in PERIODS.items():
            w = s[(p >= lo) & (p <= hi)]
            g, n = w[f"{label}_gross"].dropna(), w[f"{label}_net"].dropna()
            idx = native.bootstrap_indices(len(g), tt.BLOCK, tt.DRAWS, 2)
            low, high = tt.interval(g.to_numpy()[idx].mean(axis=1), 0.95)
            rows.append({"group": label, "period": period, "mean_gross": g.mean(), "ci_95_low": low, "ci_95_high": high,
                         "mean_net": n.mean(), "net_sharpe": n.mean() / n.std(ddof=1) * np.sqrt(12),
                         "turnover_a_year": w[f"{label}_turnover"].mean() * 12, "months": len(g),
                         "median_stocks_per_leg": legs[label]})
    table = pd.DataFrame(rows)
    table.to_csv(tt.OUT / "size_groups.csv", index=False, float_format="%.6f")
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
