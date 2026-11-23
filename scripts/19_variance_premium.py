"""Part 9, section C (design/pricing_hedging_plan.md): implied variance from the VIX against realized variance of SPY.

Input:   data/raw/cboe/VIX_History.csv (Cboe public history); data/clean/etf_daily.parquet.
Usage:   python3 scripts/19_variance_premium.py --step0    coverage only, no difference is computed
         python3 scripts/19_variance_premium.py            the test
Outputs: reports/pricing/variance_step0.json, variance_premium.csv, variance_worst_months.csv;
         tmp/pricing/variance_monthly.csv (not published: it holds Cboe values)
"""
from pathlib import Path
import json
import sys
import urllib.request

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "cboe" / "VIX_History.csv"
OUT = ROOT / "reports" / "pricing"
URL = "https://cdn.cboe.com/api/global/us_indices/daily_prices/VIX_History.csv"
BLOCK, DRAWS, UNITS = 12, 2000, 1e4
SPLIT = pd.Period("2008-12", "M")


def load():
    if not RAW.exists():
        RAW.parent.mkdir(parents=True, exist_ok=True)
        request = urllib.request.Request(URL, headers={"User-Agent": "research-download"})
        RAW.write_bytes(urllib.request.urlopen(request, timeout=60).read())
    vix = pd.read_csv(RAW)
    vix = pd.Series(vix["CLOSE"].to_numpy(float), index=pd.to_datetime(vix["DATE"], format="%m/%d/%Y"), name="vix").sort_index()
    etf = pd.read_parquet(ROOT / "data" / "clean" / "etf_daily.parquet")
    spy = etf[etf["ticker"] == "SPY"].set_index("date")["close_adj"].sort_index()
    spy.index = pd.to_datetime(spy.index)
    return vix, spy


def monthly_panel(vix, spy):
    """One row per month t: VIX on t's last SPY trading day and the realized variance over the trading days of t + 1."""
    returns = np.log(spy).diff().dropna()
    by_month = returns.groupby(returns.index.to_period("M"))
    realized = by_month.apply(lambda r: float((r ** 2).sum() * 252 / len(r)))
    last_day = pd.Series(spy.index, index=spy.index.to_period("M")).groupby(level=0).max()
    complete = last_day.index[:-1]                       # the last month in the SPY file may be partial
    rows = []
    for t in complete[:-1]:
        day = last_day.loc[t]
        known = vix.loc[:day]                            # the latest close known on that day
        stale = int((day - known.index[-1]).days) if len(known) else -1
        rows.append({"month": str(t), "date": day.date().isoformat(), "vix": known.iloc[-1] if 0 <= stale <= 3 else np.nan,
                     "vix_days_old": stale, "realized_next": realized.get(t + 1, np.nan)})
    return pd.DataFrame(rows)


def bootstrap_mean(x, seed=0):
    rng = np.random.default_rng(seed)
    n, out = len(x), np.empty(DRAWS)
    for d in range(DRAWS):
        idx = np.empty(n, dtype=int)
        idx[0] = rng.integers(n)
        new, jumps = rng.random(n) < 1.0 / BLOCK, rng.integers(n, size=n)
        for i in range(1, n):
            idx[i] = jumps[i] if new[i] else (idx[i - 1] + 1) % n
        out[d] = x[idx].mean()
    return float(np.quantile(out, 0.025)), float(np.quantile(out, 0.975))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    vix, spy = load()
    panel = monthly_panel(vix, spy)
    info = {"vix_first": str(vix.index[0].date()), "vix_last": str(vix.index[-1].date()), "spy_first": str(spy.index[0].date()),
            "spy_last": str(spy.index[-1].date()), "first_month": panel["month"].iloc[0], "last_month": panel["month"].iloc[-1],
            "months": len(panel), "months_missing_vix": int(panel["vix"].isna().sum()), "months_using_previous_vix": int((panel["vix_days_old"] > 0).sum()),
            "months_missing_realized": int(panel["realized_next"].isna().sum()), "vix_min": float(vix.min()), "vix_max": float(vix.max())}
    (OUT / "variance_step0.json").write_text(json.dumps(info, indent=2))
    print(json.dumps(info))
    if "--step0" in sys.argv:
        return
    if info["months_missing_vix"] or info["months_missing_realized"]:
        raise SystemExit("step 0 failed: missing months")
    panel["implied"] = (panel["vix"] / 100) ** 2
    panel["difference"] = (panel["implied"] - panel["realized_next"]) * UNITS
    (ROOT / "tmp" / "pricing").mkdir(parents=True, exist_ok=True)
    panel.to_csv(ROOT / "tmp" / "pricing" / "variance_monthly.csv", index=False)   # holds Cboe values: not published
    periods = pd.PeriodIndex(panel["month"], freq="M")
    rows = []
    for label, mask in (("all", np.ones(len(panel), bool)), ("through_2008", periods <= SPLIT), ("after_2008", periods > SPLIT)):
        x = panel.loc[mask, "difference"].to_numpy()
        low, high = bootstrap_mean(x)
        rows.append({"period": label, "months": len(x), "mean": x.mean(), "ci_low": low, "ci_high": high, "median": np.median(x),
                     "share_negative": float((x < 0).mean())})
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "variance_premium.csv", index=False)
    worst = panel.nsmallest(5, "difference")[["month", "difference"]]
    worst.to_csv(OUT / "variance_worst_months.csv", index=False)
    print(out.round(3).to_string(index=False)); print(worst.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
