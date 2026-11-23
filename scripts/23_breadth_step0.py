"""Part 7, Stage 2, step 0: map CRSP to the plan's panel and check it. No model output or return statistic is computed.

Aggregate counts go to reports/breadth/. Stock-level work files stay in WRDS_DATA_DIR/work.
"""
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import lightgbm as lgb
import numpy as np
import pandas as pd

from qmb import breadth_stage2 as s2, engine

DATA = Path(os.environ["WRDS_DATA_DIR"])
WORK = Path(os.environ.get("WRDS_WORK_DIR", DATA / "work"))
OUT = ROOT / "reports" / "breadth"
t0 = time.time()
log = lambda *a: print(f"[{time.time() - t0:6.0f}s]", *a, flush=True)

WORK.mkdir(exist_ok=True)
panel = s2.load_daily(DATA)
log("daily rows", len(panel), "stocks", panel.permno.nunique())
if panel.duplicated(["permno", "date"]).any():
    raise SystemExit("repeated stock-day rows")
panel, delist = s2.attach_delisting(panel, s2.delisting_events(DATA))
log("delisting", delist)

days = pd.DatetimeIndex(np.sort(panel["date"].unique()))
sched = engine.weekly_schedule(days)
members = s2.signal_universe(panel, sched)
names = np.sort(members["permno"].unique())
log("weeks", len(sched), "universe rows", len(members), "stocks ever in universe", len(names))

common = panel[panel.shrcd == 11]
year = common["date"].dt.year
counts = (common.groupby([year.rename("year"), "exchcd"])
          .agg(stocks=("permno", "nunique"), stock_days=("permno", "size"), high_low=("high", "count"),
               quotes=("bid", "count"), returns=("ret", "count")).reset_index())
for col in ("high_low", "quotes", "returns"):
    counts[col + "_share"] = counts[col] / counts["stock_days"]
counts = counts.drop(columns=["high_low", "quotes", "returns"])
counts.to_csv(OUT / "stage2_step0_coverage.csv", index=False, float_format="%.4f")

weeks = members.merge(sched[["signal"]], left_on="week", right_index=True)
by_year = weeks.groupby(weeks["signal"].dt.year).apply(lambda g: g.groupby("week").size().median(), include_groups=False)
by_year.rename("median_universe").rename_axis("year").to_csv(OUT / "stage2_step0_universe.csv")

returns = s2.wide(panel, "tret", days, names)
live, carried = s2.total_return_index(returns)
features = engine.daily_features(live)
weekly = s2.weekly_returns(live, carried, sched)
stocks = s2.stock_panel(members, features, weekly, sched)
log("panel rows", len(stocks.X), "with a known return", int(stocks.ret.notna().sum()))
stocks.X.to_parquet(WORK / "stocks_X.parquet")
pd.DataFrame({"ret": stocks.ret, "y": stocks.y}).to_parquet(WORK / "stocks_y.parquet")
sched.to_parquet(WORK / "schedule.parquet")
members.to_parquet(WORK / "members.parquet")

rng = np.random.default_rng(0)                   # timing only: random labels, so no result is seen
start = time.time()
lgb.train(engine.LGB_PARAMS, lgb.Dataset(stocks.X.to_numpy(np.float64), rng.random(len(stocks.X))), engine.LGB_ROUNDS)
seconds = time.time() - start
log("one LightGBM fit on the full panel", round(seconds, 1), "s")

first = int(np.searchsorted(pd.DatetimeIndex(sched["signal"]), pd.Timestamp("1975-07-01")))
summary = {"crsp_format": "current (CIZ, crsp.dsf_v2); delisting returns are separate (crsp.stkdelists)",
           "daily_rows": int(len(panel)), "stocks": int(panel.permno.nunique()),
           "first_date": str(days[0].date()), "last_date": str(days[-1].date()), "weeks": int(len(sched)),
           "first_out_of_sample_signal": str(sched["signal"].iloc[first].date()),
           "universe_stock_weeks": int(len(members)), "stocks_ever_in_universe": int(len(names)),
           "panel_rows": int(len(stocks.X)), "panel_rows_with_return": int(stocks.ret.notna().sum()),
           "delisting": delist, "seconds_one_lightgbm_fit": round(seconds, 1),
           "refits_13_week": int(np.ceil((len(sched) - first) / 13))}
(OUT / "stage2_step0.json").write_text(json.dumps(summary, indent=1))
log(json.dumps(summary, indent=1))
