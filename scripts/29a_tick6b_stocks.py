"""Part 6b (design/tick_costs_extension_plan.md): the 100 large stocks and their cost-model values.

Run with a Python that reads the WRDS files. Picks the 100 largest stocks of the universe at the close of 28 November
2025 with a letters-only CRSP ticker valid that day, and computes for each the Stage 2 cost-model value (half the 21-day
mean closing quoted spread ending 15 December 2025, floor and cap as in Stage 2). Per-stock values stay in tmp/tick6b
(git-ignored), because they derive from licensed data; only means across the 100 stocks are published.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from qmb import breadth as br  # noqa: E402
from qmb import breadth_stage2 as s2  # noqa: E402

WRDS = Path(os.environ.get("WRDS_DATA_DIR", "/Volumes/LaCie 3/wrds_data"))
OUT = ROOT / "tmp" / "tick6b"
PICK_DAY, COST_DAY, N = pd.Timestamp("2025-11-28"), pd.Timestamp("2025-12-15"), 100


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    year = s2._map_year(pd.read_parquet(WRDS / "crsp_daily" / "y2025.parquet", columns=s2.DAILY_READ))
    day = year[year.date == PICK_DAY].copy()
    day = day[br.universe(day).to_numpy()]
    day["size"] = br.market_cap(day.prc, day.shrout)
    tickers = pd.read_parquet(WRDS / "stock_tickers.parquet")
    tickers = tickers[(pd.to_datetime(tickers.start) <= PICK_DAY) & (pd.to_datetime(tickers.end) >= PICK_DAY)]
    day = day.merge(tickers[["permno", "ticker"]].drop_duplicates("permno"), on="permno", how="left")
    ranked = day.sort_values("size", ascending=False)
    eligible = ranked[ranked.ticker.fillna("").str.fullmatch(r"[A-Z]+")]
    dropped = ranked.head(len(eligible.head(N)) + 50)
    dropped = dropped[~dropped.permno.isin(eligible.head(N).permno) & (dropped["size"] >= eligible.head(N)["size"].min())]
    stocks = eligible.head(N)[["permno", "ticker", "size"]].reset_index(drop=True)
    rows = []
    for permno in stocks.permno:
        g = year[(year.permno == permno) & (year.date <= COST_DAY)].sort_values("date")
        spread = br.spread_estimate(g.bid, g.ask, g.high, g.low, g.close)
        rows.append(float(br.one_way_cost_bps(spread.iloc[[-1]])[0]))
    stocks["cost_model_bps"] = rows
    stocks.to_csv(OUT / "stocks.csv", index=False)
    print(f"stocks: {len(stocks)}; larger stocks dropped for a ticker with a class suffix or none: {len(dropped)}")
    print(f"mean cost-model value: {np.mean(rows):.3f} bps")


if __name__ == "__main__":
    main()
