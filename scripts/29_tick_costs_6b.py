"""Part 6b (design/tick_costs_extension_plan.md): the Part 6 measures on 16 to 18 December 2025, for the 30 ETFs and
the 100 large stocks of scripts/29a_tick6b_stocks.py.

The Part 6 parser and measures are reused unchanged from scripts/17_tick_costs.py. Days are streamed from NASDAQ and not
stored. Published: per-ETF rows (reports/tick6b/etf_costs.csv) and, for stocks, only means across the 100 stocks
(reports/tick6b/summary.csv); per-stock values stay in tmp/tick6b because the cost-model side derives from licensed data.

Usage: python3 scripts/29_tick_costs_6b.py [--day 2025-12-16]
"""
from __future__ import annotations

import argparse
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("tick", ROOT / "scripts" / "17_tick_costs.py")
tick = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tick)

DAYS = {"2025-12-16": "S121625-v50.txt.gz", "2025-12-17": "S121725-v50.txt.gz", "2025-12-18": "S121825-v50.txt.gz"}
ETFS = list(tick.ETFS)
TMP, OUT = ROOT / "tmp" / "tick6b", ROOT / "reports" / "tick6b"
STOCKS = pd.read_csv(TMP / "stocks.csv")


def run_day(day: str) -> pd.DataFrame:
    tick.DAYS, tick.TMP = DAYS, TMP
    symbols = list(dict.fromkeys(ETFS + list(STOCKS.ticker)))     # one entry per symbol
    tick.ETFS = tuple(symbols)
    prefix = tick.parse(day, reparse=False)
    summary = pd.read_csv(f"{prefix}_summary.csv")
    found = set(summary.symbol[summary.displayed_execs > 0])      # a symbol absent from the day's messages is left out
    tick.ETFS = tuple(s for s in symbols if s in found)
    table = tick.measure(day, prefix).rename(columns={"etf": "symbol"})
    table["group"] = np.where(table.symbol.isin(ETFS), "etf", "stock")
    return table


def bootstrap_mean_diff(diff: np.ndarray, draws: int = 50_000, seed: int = 20261203) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    means = diff[rng.integers(0, len(diff), size=(draws, len(diff)))].mean(axis=1)
    return float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


def main() -> None:
    a = argparse.ArgumentParser()
    a.add_argument("--day", choices=sorted(DAYS))
    args = a.parse_args()
    TMP.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    days = [args.day] if args.day else sorted(DAYS)
    tables = {d: run_day(d) for d in days}
    done = sorted(d for d in DAYS if (TMP / f"{d}_summary.csv").exists())
    tables.update({d: run_day(d) for d in done if d not in tables})
    full = pd.concat([tables[d] for d in done], ignore_index=True)
    full.to_csv(TMP / "all_symbols.csv", index=False)
    full[full.group == "etf"].drop(columns="group").to_csv(OUT / "etf_costs.csv", index=False)
    rows = []
    for d in done:
        g = full[full.day == d]
        e = g[g.group == "etf"].effective_half_spread_bps
        s = g[g.group == "stock"].merge(STOCKS[["ticker", "cost_model_bps"]], left_on="symbol", right_on="ticker")
        s = s.dropna(subset=["effective_half_spread_bps"])
        diff = (s.effective_half_spread_bps - s.cost_model_bps).to_numpy()
        lo, hi = bootstrap_mean_diff(diff) if len(diff) else (np.nan, np.nan)
        rows.append({"day": d, "E1_etfs": int(e.notna().sum()), "E1_mean_effective_half_spread_bps": e.mean(),
                     "E1_median": e.median(), "E1_min": e.min(), "E1_max": e.max(),
                     "E2_stocks_measured": len(s), "E2_mean_itch_effective_half_spread_bps": s.effective_half_spread_bps.mean(),
                     "E2_mean_cost_model_bps": s.cost_model_bps.mean(), "E2_mean_difference_bps": diff.mean() if len(diff) else np.nan,
                     "E2_difference_ci_low": lo, "E2_difference_ci_high": hi,
                     "E2_mean_quoted_half_spread_bps": s.quoted_half_spread_bps.mean(),
                     "E2_mean_impact_5min_bps": s.impact_5min_bps.mean()})
    summary = pd.DataFrame(rows)
    summary.to_csv(OUT / "summary.csv", index=False)
    checks = pd.concat([pd.read_csv(TMP / f"{d}_checks.csv").assign(day=d) for d in done], ignore_index=True)
    checks.to_csv(OUT / "checks.csv", index=False)
    print(summary.round(3).T.to_string())


if __name__ == "__main__":
    main()
