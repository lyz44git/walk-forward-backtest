"""Part 8 (design/market_making_plan.md): would a small quote at the back of the queue have been filled, and at what cost.

Usage:
  python3 scripts/20_market_making.py --step0    development days (8 and 9 December 2025): ledger check, eligible ETFs
  python3 scripts/20_market_making.py --test     test days (10, 11, 12 December 2025), run once
Per-day simulator outputs stay in tmp/mm (git-ignored). Outputs in reports/market_making/:
  step0_ledger.csv, step0_fills.csv, eligible_etfs.csv
  test_primary.csv       the pre-specified statistic with its interval, pooled and by day
  test_by_etf.csv        fills against market executions by ETF
  test_scenarios.csv     every horizon, hidden-liquidity bound and latency
  test_strategy.csv      fills, quoting time, position and result by scenario
  shading.csv            shaded against unshaded quotes
"""
from pathlib import Path
import argparse
import subprocess
import sys
import time

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "native"))
import build as native_build  # noqa: E402

DEV = {"2025-12-08": "S120825-v50.txt.gz", "2025-12-09": "S120925-v50.txt.gz"}
TEST = {"2025-12-10": "S121025-v50.txt.gz", "2025-12-11": "S121125-v50.txt.gz", "2025-12-12": "S121225-v50.txt.gz"}
SOURCE = "https://emi.nasdaq.com/ITCH/Nasdaq%20ITCH/"
ETFS = ("DBC DIA EEM EFA EWJ FXI GLD HYG IEF IWM IYR LQD MDY QQQ SHY SLV SPY TIP TLT USO VGK XLB XLE XLF XLI XLK "
        "XLP XLU XLV XLY").split()
TMP, OUT = ROOT / "tmp" / "mm", ROOT / "reports" / "market_making"
MIN_FILLS, DRAWS = 30, 2000
REBATE, CLOSE_FEE = 0.0020, 0.0030
HORIZONS = ("1s", "10s", "60s", "300s")
PRIMARY = "base"


def simulate(day, name):
    prefix = TMP / day
    if (TMP / f"{day}_strategy.csv").exists():
        return prefix
    binary = native_build.build_mm()
    command = (f"set -o pipefail; curl -sS --fail -A research-download '{SOURCE}{name}' | gzip -dc | "
               f"'{binary}' --symbols {','.join(ETFS)} --out '{prefix}'")
    start = time.time()
    done = subprocess.run(["bash", "-c", command])
    if done.returncode:
        raise SystemExit(f"{day}: stream or simulator failed ({done.returncode})")
    print(f"{day}: {time.time() - start:.0f} s", flush=True)
    return prefix


def read(day, part):
    return pd.read_csv(TMP / f"{day}_{part}.csv").assign(day=day)


def ledger(day):
    """Cash, position and fees recomputed from the list of fills alone, against the simulator's totals."""
    fills = read(day, "fills")
    fills["signed"] = np.where(fills["side"] == "B", 1, -1) * fills["shares"]
    fills["cash"] = -fills["signed"] * fills["price_e4"]
    own = fills.groupby(["scenario", "symbol"]).agg(cash=("cash", "sum"), position=("signed", "sum"))
    own["added"] = fills[fills["kind"] == "F"].groupby(["scenario", "symbol"])["shares"].sum()
    own["closed"] = fills[fills["kind"] == "C"].groupby(["scenario", "symbol"])["shares"].sum()
    own = own.fillna(0)
    sim = read(day, "strategy").set_index(["scenario", "symbol"])
    joined = sim.join(own, how="left").fillna({"cash": 0, "position": 0, "added": 0, "closed": 0})
    return pd.DataFrame({"day": [day], "rows": [len(joined)], "max_cash_gap_dollars": [float((joined["cash_e4"] - joined["cash"]).abs().max() / 1e4)],
                         "max_position_gap": [float((joined["final_position"] - joined["position"]).abs().max())],
                         "max_added_gap": [float((joined["fill_shares"] - joined["added"]).abs().max())],
                         "max_close_gap": [float((joined["close_shares"] - joined["closed"]).abs().max())],
                         "open_positions": [int((joined["final_position"] != 0).sum())]})


def step0():
    OUT.mkdir(parents=True, exist_ok=True)
    TMP.mkdir(parents=True, exist_ok=True)
    for day, name in DEV.items():
        simulate(day, name)
    checks = pd.concat([read(d, "checks") for d in DEV])
    bad = checks[checks["item"].isin(["bad_length", "unknown_reference", "negative_level", "over_position_limit"]) & (checks["value"] != 0)]
    if len(bad):
        raise SystemExit(f"integrity check failed:\n{bad}")
    gaps = pd.concat([ledger(d) for d in DEV])
    gaps.to_csv(OUT / "step0_ledger.csv", index=False)
    print(gaps.to_string(index=False))
    if (gaps.drop(columns=["day", "rows"]).to_numpy() >= 0.01).any():
        raise SystemExit("the ledger does not reconcile to the cent")
    base = pd.concat([read(d, "strategy") for d in DEV])
    base = base[base["scenario"] == PRIMARY]
    table = base.pivot(index="symbol", columns="day", values="fills")
    table.to_csv(OUT / "step0_fills.csv")
    eligible = table.index[(table >= MIN_FILLS).all(axis=1)].tolist()
    pd.DataFrame({"symbol": eligible}).to_csv(OUT / "eligible_etfs.csv", index=False)
    print(f"{len(eligible)} of {len(ETFS)} ETFs have at least {MIN_FILLS} fills on both days; left out:",
          sorted(set(ETFS) - set(eligible)))
    print(table.describe().round(0).to_string())


def statistic(frame, eligible, scenario, horizon, blocks=None):
    """Equal-weighted mean across ETFs of (mean realized half-spread of fills - that of market executions)."""
    w, r = f"w_{horizon}", f"realized_{horizon}"
    data = frame if blocks is None else frame.merge(blocks, on=["day", "block"])
    sums = data[data["scenario"].isin([scenario, "market"])].groupby(["scenario", "symbol"])[[w, r]].sum()
    if scenario not in sums.index.get_level_values(0):
        return np.nan
    fills = sums.loc[scenario]
    market = sums.loc["market"]
    gaps = (fills[r] / fills[w].where(fills[w] > 0)).reindex(eligible) - (market[r] / market[w].where(market[w] > 0)).reindex(eligible)
    return float(gaps.mean())


def block_bootstrap(frame, eligible, scenario, horizon):
    """Resample half-hour blocks across all ETFs together. Sums per draw are built with a weight per (day, block)."""
    w, r = f"w_{horizon}", f"realized_{horizon}"
    keys = frame[["day", "block"]].drop_duplicates().sort_values(["day", "block"]).reset_index(drop=True)
    index = {k: i for i, k in enumerate(map(tuple, keys.to_numpy()))}
    symbols = {s: i for i, s in enumerate(eligible)}
    n_blocks, n_sym = len(keys), len(eligible)
    arrays = {}
    for label, source in (("fill", frame[frame["scenario"] == scenario]), ("market", frame[frame["scenario"] == "market"])):
        wa, ra = np.zeros((n_blocks, n_sym)), np.zeros((n_blocks, n_sym))
        source = source[source["symbol"].isin(symbols)]
        b = [index[k] for k in zip(source["day"], source["block"])]
        s = source["symbol"].map(symbols).to_numpy()
        np.add.at(wa, (b, s), source[w].to_numpy())
        np.add.at(ra, (b, s), source[r].to_numpy())
        arrays[label] = (wa, ra)
    rng = np.random.default_rng(0)
    draws = np.empty(DRAWS)
    for d in range(DRAWS):
        take = rng.integers(n_blocks, size=n_blocks)
        with np.errstate(divide="ignore", invalid="ignore"):
            fill = arrays["fill"][1][take].sum(0) / arrays["fill"][0][take].sum(0)
            market = arrays["market"][1][take].sum(0) / arrays["market"][0][take].sum(0)
        draws[d] = np.nanmean(fill - market)
    return float(np.quantile(draws, 0.025)), float(np.quantile(draws, 0.975)), n_blocks


def mean_of(frame, scenario, eligible, column, weight):
    data = frame[(frame["scenario"] == scenario) & frame["symbol"].isin(eligible)].groupby("symbol")[[weight, column]].sum()
    return float((data[column] / data[weight].where(data[weight] > 0)).mean())


def test():
    path = OUT / "eligible_etfs.csv"
    if not path.exists():
        raise SystemExit("run --step0 first")
    eligible = pd.read_csv(path)["symbol"].tolist()
    for day, name in TEST.items():
        simulate(day, name)
    checks = pd.concat([read(d, "checks") for d in TEST])
    checks.to_csv(OUT / "test_checks.csv", index=False)
    bad = checks[checks["item"].isin(["bad_length", "unknown_reference", "negative_level", "over_position_limit"]) & (checks["value"] != 0)]
    if len(bad):
        raise SystemExit(f"integrity check failed:\n{bad}")
    gaps = pd.concat([ledger(d) for d in TEST])
    gaps.to_csv(OUT / "test_ledger.csv", index=False)
    if (gaps.drop(columns=["day", "rows"]).to_numpy() >= 0.01).any():
        raise SystemExit("the ledger does not reconcile to the cent")
    frame = pd.concat([read(d, "blocks") for d in TEST])

    rows = []
    for label, sub in [("pooled", frame)] + [(d, frame[frame["day"] == d]) for d in TEST]:
        low, high, n = block_bootstrap(sub, eligible, PRIMARY, "300s")
        rows.append({"sample": label, "etfs": len(eligible), "blocks": n, "difference_bps": statistic(sub, eligible, PRIMARY, "300s"),
                     "ci_low": low, "ci_high": high, "fills_realized_bps": mean_of(sub, PRIMARY, eligible, "realized_300s", "w_300s"),
                     "market_realized_bps": mean_of(sub, "market", eligible, "realized_300s", "w_300s")})
    primary = pd.DataFrame(rows)
    primary.to_csv(OUT / "test_primary.csv", index=False)

    by_etf = []
    data = frame.groupby(["scenario", "symbol"])[["shares", "earned", "w_300s", "move_300s", "realized_300s"]].sum()
    for symbol in eligible:
        f, m = data.loc[(PRIMARY, symbol)], data.loc[("market", symbol)]
        by_etf.append({"symbol": symbol, "fill_shares": f["shares"], "fill_earned_bps": f["earned"] / f["shares"],
                       "fill_move_5min_bps": f["move_300s"] / f["w_300s"], "fill_realized_5min_bps": f["realized_300s"] / f["w_300s"],
                       "market_earned_bps": m["earned"] / m["shares"], "market_move_5min_bps": m["move_300s"] / m["w_300s"],
                       "market_realized_5min_bps": m["realized_300s"] / m["w_300s"]})
    pd.DataFrame(by_etf).to_csv(OUT / "test_by_etf.csv", index=False)

    scenarios = []
    for scenario in [s for s in frame["scenario"].unique() if s != "market"]:
        for h in HORIZONS:
            scenarios.append({"scenario": scenario, "horizon": h, "difference_bps": statistic(frame, eligible, scenario, h),
                              "fills_move_bps": mean_of(frame, scenario, eligible, f"move_{h}", f"w_{h}"),
                              "market_move_bps": mean_of(frame, "market", eligible, f"move_{h}", f"w_{h}"),
                              "fills_realized_bps": mean_of(frame, scenario, eligible, f"realized_{h}", f"w_{h}"),
                              "market_realized_bps": mean_of(frame, "market", eligible, f"realized_{h}", f"w_{h}")})
    pd.DataFrame(scenarios).to_csv(OUT / "test_scenarios.csv", index=False)

    strategy = pd.concat([read(d, "strategy") for d in TEST])
    strategy = strategy[strategy["symbol"].isin(eligible)].copy()
    strategy["result_usd"] = strategy["cash_e4"] / 1e4
    strategy["result_after_fees_usd"] = strategy["result_usd"] + REBATE * strategy["fill_shares"] - CLOSE_FEE * strategy["close_shares"]
    seconds = 22800.0
    table = strategy.groupby("scenario").agg(fills=("fills", "sum"), fill_shares=("fill_shares", "sum"), quotes=("quotes", "sum"),
                                             traded_value_usd=("traded_value_e4", lambda x: x.sum() / 1e4), result_usd=("result_usd", "sum"),
                                             result_after_fees_usd=("result_after_fees_usd", "sum"),
                                             mean_abs_position=("abs_position_share_seconds", lambda x: x.mean() / seconds),
                                             bid_quoted_share=("bid_seconds", lambda x: x.mean() / seconds),
                                             ask_quoted_share=("ask_seconds", lambda x: x.mean() / seconds),
                                             ttf_s=("time_to_fill_seconds", "sum"), ttf_n=("time_to_fill_n", "sum"))
    table["mean_seconds_to_fill"] = table.pop("ttf_s") / table.pop("ttf_n")
    table["result_bps_of_value"] = table["result_usd"] / table["traded_value_usd"] * 1e4
    table["after_fees_bps_of_value"] = table["result_after_fees_usd"] / table["traded_value_usd"] * 1e4
    table.reset_index().to_csv(OUT / "test_strategy.csv", index=False)

    equity = pd.concat([read(d, "equity") for d in TEST])
    equity = equity[equity["symbol"].isin(eligible)].sort_values(["scenario", "day", "symbol", "block"])
    equity["change"] = equity.groupby(["scenario", "day", "symbol"])["equity"].diff().fillna(equity["equity"])
    half_hour = equity.groupby(["scenario", "day", "block"])["change"].sum()
    shade = []
    for scenario in ("base", "shaded"):
        row = table.loc[scenario]
        shade.append({"scenario": scenario, "mean_abs_position": row["mean_abs_position"], "fill_shares": row["fill_shares"],
                      "earned_bps": mean_of(frame, scenario, eligible, "earned", "shares"),
                      "half_hour_mean_usd": float(half_hour.loc[scenario].mean()), "half_hour_sd_usd": float(half_hour.loc[scenario].std(ddof=1))})
    pd.DataFrame(shade).to_csv(OUT / "shading.csv", index=False)
    pd.set_option("display.width", 220)
    for name in ("test_primary", "shading"):
        print(pd.read_csv(OUT / f"{name}.csv").round(4).to_string(index=False))
    print(table.round(3).T.to_string())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--step0", action="store_true")
    parser.add_argument("--test", action="store_true")
    args = parser.parse_args()
    if args.step0:
        step0()
    if args.test:
        test()
