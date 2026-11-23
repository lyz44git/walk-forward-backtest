"""Part 7, Stage 2: audit added after the results were seen. Descriptive; no test of the plan is changed or repeated.

Gross Sharpe ratios of 4 to 6 before 2000 called for three checks. (1) Is the gross result still there when the same
positions are valued at quote midpoints instead of closing prices (from 1993)? (2) What is left with a one-week delay?
(3) How much of the book is one-week reversal? The stock-minus-industry gap is also shown by era.
"""
import os
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import numpy as np
import pandas as pd

from qmb import breadth, breadth_stage2 as s2, engine, native, stats

DATA = Path(os.environ["WRDS_DATA_DIR"])
WORK = Path(os.environ.get("WRDS_WORK_DIR", DATA / "work"))
OUT = ROOT / "reports" / "breadth"
ARMS = ("stocks_ridge", "stocks_lgbm", "momentum")

panel = s2.load_daily(DATA)
panel, _ = s2.attach_delisting(panel, s2.delisting_events(DATA))
days = pd.DatetimeIndex(np.sort(panel["date"].unique()))
sched = engine.weekly_schedule(days)
signal = pd.DatetimeIndex(sched["signal"])
groups = s2.signal_groups(panel, sched)
members = groups[groups.group != "micro"]
names = np.sort(members["permno"].unique())
live, carried = s2.total_return_index(s2.wide(panel, "tret", days, names))
weekly = s2.weekly_returns(live, carried, sched)

bid, ask, prc = (s2.wide(panel, c, days, names) for c in ("bid", "ask", "prc"))
valid = (bid > 0) & (ask > bid) & ((ask - bid) / ((ask + bid) / 2.0) < 0.5) & (prc.abs() > 0)
ratio = ((bid + ask) / 2.0 / prc.abs()).where(valid)
at_entry = ratio.reindex(pd.DatetimeIndex(sched["entry"])).to_numpy()
at_exit = ratio.reindex(pd.DatetimeIndex(sched["exit"])).to_numpy()
weekly_mid = pd.DataFrame((1.0 + weekly.to_numpy()) * np.nan_to_num(at_exit, nan=1.0) / np.nan_to_num(at_entry, nan=1.0) - 1.0,
                          index=weekly.index, columns=weekly.columns)


def gross(pred, returns, delay=0):
    out = {}
    for week, score in pred.groupby(level=0):
        target = breadth.long_short_targets(score.droplevel(0))
        hold = week + delay
        if hold in returns.index:
            out[week] = float((target * returns.loc[hold].reindex(target.index).fillna(0.0)).sum())
    return pd.Series(out)


pred = {a: pd.read_parquet(WORK / f"pred_{a}.parquet")["pred"] for a in ARMS}
X = pd.read_parquet(WORK / "stocks_X.parquet", columns=["ret_5d"])
pred["reversal_1w"] = -X["ret_5d"].reindex(pred["stocks_ridge"].index)
era = lambda s: {"1975-2000": s[signal[s.index] < "2001-01-01"], "2001-2025": s[signal[s.index] >= "2001-01-01"]}

rows = []
base = {}
for arm, p in pred.items():
    close = gross(p, weekly)
    base[arm] = close
    delayed = gross(p, weekly, delay=1)
    for label, s in era(close).items():
        rows.append({"arm": arm, "check": "close to close", "period": label, "gross_sharpe": stats.sharpe(s),
                     "gross_return_year": s.mean() * 52})
    for label, s in era(delayed).items():
        rows.append({"arm": arm, "check": "positions held one week later", "period": label, "gross_sharpe": stats.sharpe(s),
                     "gross_return_year": s.mean() * 52})
    from1993 = p[signal[p.index.get_level_values(0)] >= "1993-01-01"]
    a, b = gross(from1993, weekly), gross(from1993, weekly_mid)
    rows.append({"arm": arm, "check": "close to close", "period": "1993-2025", "gross_sharpe": stats.sharpe(a), "gross_return_year": a.mean() * 52})
    rows.append({"arm": arm, "check": "valued at quote midpoints", "period": "1993-2025", "gross_sharpe": stats.sharpe(b), "gross_return_year": b.mean() * 52})
    from2001 = p[signal[p.index.get_level_values(0)] >= "2001-01-01"]
    a, b = gross(from2001, weekly), gross(from2001, weekly_mid)
    rows.append({"arm": arm, "check": "close to close", "period": "2001-2025 (quotes)", "gross_sharpe": stats.sharpe(a), "gross_return_year": a.mean() * 52})
    rows.append({"arm": arm, "check": "valued at quote midpoints", "period": "2001-2025 (quotes)", "gross_sharpe": stats.sharpe(b), "gross_return_year": b.mean() * 52})
pd.DataFrame(rows).to_csv(OUT / "stage2_audit.csv", index=False, float_format="%.4f")

corr = pd.DataFrame(base)
corr.corr().round(4).to_csv(OUT / "stage2_audit_correlation.csv")
ok = pd.DataFrame({"p": pred["stocks_lgbm"], "r": pred["reversal_1w"]}).dropna()
rank_corr = ok.groupby(level=0).apply(lambda g: g["p"].corr(g["r"], method="spearman"))

ranges = breadth.parse_siccodes(zipfile.ZipFile(ROOT / "data/raw/french_public/Siccodes49.zip").read("Siccodes49.txt").decode("latin-1"))
week_of_day = np.searchsorted(signal.to_numpy(), panel["date"].to_numpy(), side="left") - 1
key = panel["permno"].to_numpy(np.int64) * 10_000 + week_of_day
member_keys = np.sort(members["permno"].to_numpy(np.int64) * 10_000 + members["week"].to_numpy(np.int64))
pos = np.clip(np.searchsorted(member_keys, key), 0, len(member_keys) - 1)
size = breadth.market_cap(panel["prc"], panel["shrout"])
lag = np.r_[np.nan, size[:-1]]
lag[np.r_[True, panel["permno"].to_numpy()[1:] != panel["permno"].to_numpy()[:-1]]] = np.nan
use = (member_keys[pos] == key) & (week_of_day >= 0) & np.isfinite(lag) & (lag > 0) & np.isfinite(panel["tret"].to_numpy())
cell = days.get_indexer(panel["date"].to_numpy()[use]) * 49 + breadth.assign_industry(panel["siccd"].to_numpy()[use], ranges) - 1
weight = np.bincount(cell, lag[use], len(days) * 49).reshape(-1, 49)
value = np.bincount(cell, lag[use] * panel["tret"].to_numpy()[use], len(days) * 49).reshape(-1, 49)
daily = pd.DataFrame(np.where(weight > 0, value / np.where(weight > 0, weight, 1.0), np.nan), index=days, columns=range(1, 50))
level = (1.0 + daily.fillna(0.0)).cumprod().where(daily.notna())
bridge = engine.build_panel(level, level, engine.daily_features(level), sched)
bridge_gross = {m: engine.portfolio(pd.read_parquet(WORK / f"pred_bridge_{m}.parquet")["pred"], bridge.ret)["ret_gross"] for m in ("ridge", "lgbm")}

rows = []
for label, cut in (("1975-2000", signal < "2001-01-01"), ("2001-2025", signal >= "2001-01-01")):
    weeks = base["stocks_ridge"].index.intersection(bridge_gross["ridge"].index)
    weeks = weeks[cut[weeks]]
    idx = native.bootstrap_indices(len(weeks), 8, 2000, 0)
    draw = lambda s: (lambda x: x.mean(1) / x.std(1, ddof=1) * np.sqrt(52))(s.loc[weeks].to_numpy()[idx])
    gap = (draw(base["stocks_ridge"]) + draw(base["stocks_lgbm"])) / 2 - (draw(bridge_gross["ridge"]) + draw(bridge_gross["lgbm"])) / 2
    stock = (stats.sharpe(base["stocks_ridge"].loc[weeks]) + stats.sharpe(base["stocks_lgbm"].loc[weeks])) / 2
    industry = (stats.sharpe(bridge_gross["ridge"].loc[weeks]) + stats.sharpe(bridge_gross["lgbm"].loc[weeks])) / 2
    rows.append({"period": label, "stocks_gross_sharpe": stock, "bridge_gross_sharpe": industry, "difference": stock - industry,
                 "ci_low": np.quantile(gap, 0.025), "ci_high": np.quantile(gap, 0.975)})
pd.DataFrame(rows).to_csv(OUT / "stage2_audit_h1_by_era.csv", index=False, float_format="%.4f")

print(pd.read_csv(OUT / "stage2_audit.csv").to_string())
print(corr.corr().round(3).to_string())
print("mean weekly rank correlation, LightGBM score with one-week reversal", round(float(rank_corr.mean()), 3))
print(pd.read_csv(OUT / "stage2_audit_h1_by_era.csv").to_string())
