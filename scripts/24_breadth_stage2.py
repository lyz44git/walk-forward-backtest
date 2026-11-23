"""Part 7, Stage 2: the tests H1, H2 and H3 of design/breadth_plan.md, run once.

Licensed data and stock-level predictions stay in WRDS_DATA_DIR/work. reports/breadth/ receives aggregates only.
"""
import io
import json
import os
import sys
import time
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
PUBLIC = ROOT / "data" / "raw" / "french_public"
REFIT, MODELS = 13, ("ridge", "lgbm")
PLACEBO_SEEDS = {"ridge": 20, "lgbm": 3}
t0 = time.time()
log = lambda *a: print(f"[{time.time() - t0:6.0f}s]", *a, flush=True)


def sharpe_draws(x, idx):
    s = x[idx]
    return s.mean(axis=1) / s.std(axis=1, ddof=1) * np.sqrt(52)


def fit(panel, signal, first, **kw):
    weeks = panel.X.index.get_level_values("week").unique().sort_values()
    return engine.walk_forward(panel, signal, int(first - weeks[0] - 2), refit_every=REFIT, **kw)


def book(pred, weekly, costs):
    targets = {w: breadth.long_short_targets(g.droplevel(0)) for w, g in pred.groupby(level=0)}
    weeks = sorted(targets)
    return breadth.account(targets, weekly.loc[weeks], costs.loc[weeks])


def nw_alpha(y, X, lags=4):
    A = np.column_stack([np.ones(len(y)), X])
    inv = np.linalg.inv(A.T @ A)
    b = inv @ A.T @ y
    u = (y - A @ b)[:, None] * A
    S = u.T @ u
    for L in range(1, lags + 1):
        G = u[L:].T @ u[:-L]
        S += (1 - L / (lags + 1)) * (G + G.T)
    return b[0] * 52, b[0] / np.sqrt((inv @ S @ inv)[0, 0])


# ------------------------------------------------------------------ data
panel = s2.load_daily(DATA)
panel, delist = s2.attach_delisting(panel, s2.delisting_events(DATA))
days = pd.DatetimeIndex(np.sort(panel["date"].unique()))
sched = engine.weekly_schedule(days)
signal = pd.DatetimeIndex(sched["signal"])
first = int(np.searchsorted(signal, pd.Timestamp("1975-07-01")))
groups = s2.signal_groups(panel, sched)
members, micro = groups[groups.group != "micro"], groups[groups.group == "micro"]
names = np.sort(groups["permno"].unique())
log("groups", groups.group.value_counts().to_dict())

fields = {c: s2.wide(panel, c, days, names) for c in ("tret", "bid", "ask", "high", "low", "close", "vol", "prc")}
live, carried = s2.total_return_index(fields["tret"])
features = engine.daily_features(live)
weekly = s2.weekly_returns(live, carried, sched)
stocks = s2.stock_panel(members, features, weekly, sched)
stocks_micro = s2.stock_panel(micro, features, weekly, sched)
del features
log("stock rows", len(stocks.X), "micro rows", len(stocks_micro.X))

positive = {c: fields[c].where(fields[c] > 0) for c in ("high", "low", "close")}
quoted = breadth.quoted_spread(fields["bid"], fields["ask"])
estimate = breadth.abdi_ranaldo(positive["high"], positive["low"], positive["close"])
at_signal = lambda t: t.reindex(signal).to_numpy()
quoted_s, estimate_s = at_signal(quoted), at_signal(estimate)
dollar_s = at_signal(fields["vol"]) * np.abs(at_signal(fields["prc"]))
del quoted, estimate, fields, positive
frame = lambda a: pd.DataFrame(a, index=range(len(sched)), columns=names)
primary = np.where(np.isnan(quoted_s), estimate_s, quoted_s)
costs = frame(breadth.one_way_cost_bps(primary))
costs_estimate = frame(breadth.one_way_cost_bps(estimate_s))
costs_quoted = frame(breadth.one_way_cost_bps(quoted_s))

w = members["week"].to_numpy(); j = np.searchsorted(names, members["permno"].to_numpy())
source = np.select([~np.isnan(quoted_s[w, j]), ~np.isnan(estimate_s[w, j])], ["quotes", "range estimator"], "cap")
sources = pd.DataFrame({"decade": signal.year[w] // 10 * 10, "exchange": members["exchcd"].map({1: "NYSE", 2: "AMEX", 3: "NASDAQ"}).to_numpy(),
                        "source": source, "dollar": np.nan_to_num(dollar_s[w, j])})
sources = sources[signal[w] >= pd.Timestamp("1975-07-01")]
t = sources.groupby(["decade", "exchange", "source"]).agg(stock_weeks=("dollar", "size"), dollar=("dollar", "sum")).reset_index()
t["share_of_stock_weeks"] = t["stock_weeks"] / t.groupby(["decade", "exchange"])["stock_weeks"].transform("sum")
t["share_of_dollar_volume"] = t["dollar"] / t.groupby(["decade", "exchange"])["dollar"].transform("sum")
t.drop(columns="dollar").to_csv(OUT / "stage2_cost_sources.csv", index=False, float_format="%.4f")

# ------------------------------------------------------------------ bridge
ranges = breadth.parse_siccodes(zipfile.ZipFile(PUBLIC / "Siccodes49.zip").read("Siccodes49.txt").decode("latin-1"))
week_of_day = np.searchsorted(signal.to_numpy(), panel["date"].to_numpy(), side="left") - 1
key = panel["permno"].to_numpy(np.int64) * 10_000 + week_of_day
member_keys = np.sort(members["permno"].to_numpy(np.int64) * 10_000 + members["week"].to_numpy(np.int64))
pos = np.clip(np.searchsorted(member_keys, key), 0, len(member_keys) - 1)
in_member = (member_keys[pos] == key) & (week_of_day >= 0)
size = breadth.market_cap(panel["prc"], panel["shrout"])
lag = np.r_[np.nan, size[:-1]]
lag[np.r_[True, panel["permno"].to_numpy()[1:] != panel["permno"].to_numpy()[:-1]]] = np.nan
use = in_member & np.isfinite(lag) & (lag > 0) & np.isfinite(panel["tret"].to_numpy())
day_i = days.get_indexer(panel["date"].to_numpy()[use])
industry = breadth.assign_industry(panel["siccd"].to_numpy()[use], ranges) - 1
cell = day_i * 49 + industry
weight = np.bincount(cell, lag[use], len(days) * 49).reshape(-1, 49)
value = np.bincount(cell, lag[use] * panel["tret"].to_numpy()[use], len(days) * 49).reshape(-1, 49)
industry_returns = pd.DataFrame(np.where(weight > 0, value / np.where(weight > 0, weight, 1.0), np.nan), index=days,
                                columns=range(1, 50))
del panel, cell, value, weight, key
index_level = (1.0 + industry_returns.fillna(0.0)).cumprod().where(industry_returns.notna())
bridge = engine.build_panel(index_level, index_level, engine.daily_features(index_level), sched)
log("bridge rows", len(bridge.X))

# ------------------------------------------------------------------ accounting
accounts = s2.accounting_table(DATA)
extra = s2.accounting_features(stocks.X.index, members, sched, accounts)
coverage = (extra != 0).mean().round(4).to_dict()
log("accounting coverage", coverage)
with_accounting = engine.Panel(sched=sched, X=pd.concat([stocks.X, extra], axis=1), ret=stocks.ret, y=stocks.y,
                               features=stocks.features + list(extra.columns))

# ------------------------------------------------------------------ fits
pred = {}
for model in MODELS:
    pred[f"stocks_{model}"] = fit(stocks, model, first); log("stocks", model)
    pred[f"accounting_{model}"] = fit(with_accounting, model, first); log("accounting", model)
    pred[f"bridge_{model}"] = fit(bridge, model, first); log("bridge", model)
    pred[f"micro_{model}"] = fit(stocks_micro, model, first); log("micro", model)
test_index = pred["stocks_ridge"].index
pred["momentum"] = stocks.X["mom_12_1"].reindex(test_index)
pred["micro_momentum"] = stocks_micro.X["mom_12_1"].reindex(pred["micro_ridge"].index)
for name, p in pred.items():
    p.rename("pred").to_frame().to_parquet(WORK / f"pred_{name}.parquet")

known = stocks.ret.notna()
placebo_panel = engine.Panel(sched=sched, X=stocks.X[known], ret=stocks.ret[known], y=stocks.y[known], features=stocks.features)
placebo_rows = []
real_ic = {m: float(stats.weekly_ic(pred[f"stocks_{m}"], stocks.ret).mean()) for m in MODELS}
for model in MODELS:
    for seed in range(PLACEBO_SEEDS[model]):
        p = fit(placebo_panel, model, first, placebo=True, seed=seed)
        placebo_rows.append({"model": model, "seed": seed, "mean_rank_ic": float(stats.weekly_ic(p, stocks.ret).mean())})
        log("placebo", model, seed)
placebo = pd.DataFrame(placebo_rows)
placebo.to_csv(OUT / "stage2_placebo.csv", index=False, float_format="%.6f")
gate = {m: bool(real_ic[m] > placebo.loc[placebo.model == m, "mean_rank_ic"].max()) for m in MODELS}

# ------------------------------------------------------------------ accounting of each arm
books = {k: book(v, weekly, costs) for k, v in pred.items() if not k.startswith("bridge")}
bridge_gross = {m: engine.portfolio(pred[f"bridge_{m}"], bridge.ret)["ret_gross"] for m in MODELS}
weeks = books["stocks_ridge"].index.intersection(bridge_gross["ridge"].index)
for k in books:
    if not k.startswith("micro"):
        books[k] = books[k].loc[weeks]
pd.concat({k: v for k, v in books.items()}, axis=1).to_parquet(WORK / "weekly_books.parquet")
log("books", len(weeks), "weeks", str(signal[weeks[0]].date()), str(signal[weeks[-1]].date()))

rows = []
for name, b in books.items():
    rows.append({"arm": name, "weeks": len(b), "median_positions": float(b["names"].median()),
                 "rank_ic": float(stats.weekly_ic(pred[name], stocks.ret if not name.startswith("micro") else stocks_micro.ret).mean()),
                 "gross_sharpe": stats.sharpe(b["gross"]), "net_sharpe": stats.sharpe(b["net"]),
                 "gross_return_year": b["gross"].mean() * 52, "net_return_year": b["net"].mean() * 52,
                 "net_vol_year": b["net"].std() * np.sqrt(52), "turnover_year": b["turnover"].mean() * 52,
                 "cost_year": b["cost"].mean() * 52, "borrow_year": b["borrow"].mean() * 52,
                 "max_drawdown_net": stats.max_drawdown(b["net"])})
for m in MODELS:
    g = bridge_gross[m].loc[weeks]
    rows.append({"arm": f"bridge_{m}", "weeks": len(g), "median_positions": 20.0,
                 "rank_ic": float(stats.weekly_ic(pred[f"bridge_{m}"], bridge.ret).mean()), "gross_sharpe": stats.sharpe(g),
                 "gross_return_year": g.mean() * 52})
arms = pd.DataFrame(rows)
trials = arms.loc[arms.arm.isin(["stocks_ridge", "stocks_lgbm", "momentum", "accounting_ridge", "accounting_lgbm"]), "net_sharpe"].tolist()
arms["deflated_sharpe"] = [stats.deflated_sharpe(books[a]["net"], trials) if a in ("stocks_ridge", "stocks_lgbm", "momentum", "accounting_ridge", "accounting_lgbm") else np.nan for a in arms.arm]
arms.to_csv(OUT / "stage2_arms.csv", index=False, float_format="%.5f")

# ------------------------------------------------------------------ tests
idx = native.bootstrap_indices(len(weeks), 8, 2000, 0)
draw = lambda s: sharpe_draws(s.to_numpy(), idx)
point = lambda s: stats.sharpe(s)
mean_of = lambda f, a, b: (f(a) + f(b)) / 2.0
g = lambda k: books[k]["gross"]; n = lambda k: books[k]["net"]
def result(name, a, b, lo_hi):
    return {"test": name, "stat": a - b, "ci_low": float(np.quantile(lo_hi, 0.025)), "ci_high": float(np.quantile(lo_hi, 0.975))}
h1 = result("H1 breadth: gross Sharpe, Stocks minus Bridge",
            mean_of(point, g("stocks_ridge"), g("stocks_lgbm")),
            mean_of(point, bridge_gross["ridge"].loc[weeks], bridge_gross["lgbm"].loc[weeks]),
            mean_of(draw, g("stocks_ridge"), g("stocks_lgbm")) - mean_of(draw, bridge_gross["ridge"].loc[weeks], bridge_gross["lgbm"].loc[weeks]))
h2 = result("H2 cost: net Sharpe, Stocks minus Momentum",
            mean_of(point, n("stocks_ridge"), n("stocks_lgbm")), point(n("momentum")),
            mean_of(draw, n("stocks_ridge"), n("stocks_lgbm")) - draw(n("momentum")))
h2g = result("H2 detail: gross Sharpe, Stocks minus Momentum",
             mean_of(point, g("stocks_ridge"), g("stocks_lgbm")), point(g("momentum")),
             mean_of(draw, g("stocks_ridge"), g("stocks_lgbm")) - draw(g("momentum")))
h3 = result("H3 information: net Sharpe, price and accounting minus price",
            mean_of(point, n("accounting_ridge"), n("accounting_lgbm")), mean_of(point, n("stocks_ridge"), n("stocks_lgbm")),
            mean_of(draw, n("accounting_ridge"), n("accounting_lgbm")) - mean_of(draw, n("stocks_ridge"), n("stocks_lgbm")))
placebo_ok = all(gate.values())
reads = placebo_ok
tests = []
for r in (h1, h2, h3):
    r["passes_interval"] = bool(r["ci_low"] > 0)
    r["read_under_plan"] = bool(reads)
    reads = reads and r["passes_interval"]
    tests.append(r)
h2g["passes_interval"], h2g["read_under_plan"] = bool(h2g["ci_low"] > 0), False
tests.append(h2g)
pd.DataFrame(tests).to_csv(OUT / "stage2_tests.csv", index=False, float_format="%.5f")

# ------------------------------------------------------------------ descriptive
decade = pd.Series(signal[weeks].year // 10 * 10, index=weeks)
out = []
for k in ("stocks_ridge", "stocks_lgbm", "momentum", "accounting_ridge", "accounting_lgbm"):
    for d, ix in decade.groupby(decade).groups.items():
        out.append({"arm": k, "decade": int(d), "gross_sharpe": stats.sharpe(books[k]["gross"].loc[ix]),
                    "net_sharpe": stats.sharpe(books[k]["net"].loc[ix]), "cost_year": books[k]["cost"].loc[ix].mean() * 52})
pd.DataFrame(out).to_csv(OUT / "stage2_by_decade.csv", index=False, float_format="%.4f")

group_key = pd.MultiIndex.from_frame(members[["week", "permno"]].rename(columns={"permno": "asset"}))
group_of = pd.Series(members["group"].to_numpy(), index=group_key)
out = []
for k in ("stocks_ridge", "stocks_lgbm", "momentum"):
    label = group_of.reindex(pred[k].index).to_numpy()
    for size_group in ("small", "big"):
        b = book(pred[k][label == size_group], weekly, costs)
        out.append({"arm": k, "size_group": size_group, "gross_sharpe": stats.sharpe(b["gross"]), "net_sharpe": stats.sharpe(b["net"]),
                    "cost_year": b["cost"].mean() * 52, "turnover_year": b["turnover"].mean() * 52, "median_positions": float(b["names"].median())})
for k in ("micro_ridge", "micro_lgbm", "micro_momentum"):
    b = books[k]
    out.append({"arm": k, "size_group": "micro", "gross_sharpe": stats.sharpe(b["gross"]), "net_sharpe": stats.sharpe(b["net"]),
                "cost_year": b["cost"].mean() * 52, "turnover_year": b["turnover"].mean() * 52, "median_positions": float(b["names"].median())})
pd.DataFrame(out).to_csv(OUT / "stage2_by_size.csv", index=False, float_format="%.4f")

out = []
for k in ("stocks_ridge", "stocks_lgbm", "momentum"):
    b0 = book(pred[k], weekly, costs)
    for label, c, ix in (("estimator only", costs_estimate, b0.index), ("quoted only, from 1993", costs_quoted, b0.index[signal[b0.index] >= pd.Timestamp("1993-01-01")])):
        b = book(pred[k].loc[ix], weekly, c)
        out.append({"arm": k, "scenario": label, "net_sharpe": stats.sharpe(b["net"]), "cost_year": b["cost"].mean() * 52})
    for mult in (0.5, 2.0):
        out.append({"arm": k, "scenario": f"primary x {mult}", "net_sharpe": stats.sharpe(b0["gross"] - mult * b0["cost"] - b0["borrow"]),
                    "cost_year": mult * b0["cost"].mean() * 52})
    out.append({"arm": k, "scenario": "primary from 1993", "net_sharpe": stats.sharpe(b0["net"][signal[b0.index] >= pd.Timestamp("1993-01-01")]),
                "cost_year": b0["cost"][signal[b0.index] >= pd.Timestamp("1993-01-01")].mean() * 52})
pd.DataFrame(out).to_csv(OUT / "stage2_cost_scenarios.csv", index=False, float_format="%.4f")

ff = pd.read_parquet(ROOT / "data" / "clean" / "ff_daily.parquet")[["mkt_rf", "smb", "hml"]]
text = zipfile.ZipFile(PUBLIC / "F-F_Momentum_Factor_daily_CSV.zip").read("F-F_Momentum_Factor_daily.csv").decode("latin-1")
lines = [l for l in text.splitlines() if l[:8].isdigit()]
umd = pd.read_csv(io.StringIO("\n".join(lines)), header=None, names=["date", "umd"])
umd.index = pd.to_datetime(umd["date"].astype(str), format="%Y%m%d")
factors = ff.join(umd["umd"].where(umd["umd"] > -99) / 100.0, how="inner").reindex(days)
level = (1.0 + factors.fillna(0.0)).cumprod()
fw = pd.DataFrame(level.reindex(pd.DatetimeIndex(sched["exit"])).to_numpy() / level.reindex(pd.DatetimeIndex(sched["entry"])).to_numpy() - 1,
                  columns=factors.columns, index=range(len(sched))).loc[weeks]
ok = (pd.DatetimeIndex(sched.loc[weeks, "exit"]) <= factors.dropna().index.max())
out = []
for k in ("stocks_ridge", "stocks_lgbm", "momentum", "accounting_ridge", "accounting_lgbm"):
    for col in ("gross", "net"):
        a, tv = nw_alpha(books[k][col].to_numpy()[ok], fw.to_numpy()[ok])
        out.append({"arm": k, "series": col, "alpha_year": a, "alpha_t": tv, "weeks": int(ok.sum())})
pd.DataFrame(out).to_csv(OUT / "stage2_alpha.csv", index=False, float_format="%.4f")

ret_all = stocks.ret.fillna(0.0)
curve = []
for model in MODELS:
    p = pred[f"stocks_{model}"]
    by_week = [(v.to_numpy(), ret_all.reindex(v.index).to_numpy(), v.index.get_level_values(1).to_numpy()) for _, v in p.groupby(level=0)]
    for draw_id in range(20):
        order = np.random.default_rng(draw_id).permutation(len(names))
        for size_n in (25, 50, 100, 200, 500, 1000):
            r = []
            for pv, rv, nv in by_week:
                take = np.argsort(order[np.searchsorted(names, nv)])[:size_n]
                k_leg = max(1, int(round(0.2 * len(take))))
                sort = take[np.argsort(pv[take], kind="stable")]
                r.append(rv[sort[-k_leg:]].mean() - rv[sort[:k_leg]].mean())
            curve.append({"model": model, "draw": draw_id, "n": size_n, "gross_sharpe": stats.sharpe(pd.Series(r))})
    log("breadth curve", model)
curve = pd.DataFrame(curve)
curve.groupby(["model", "n"])["gross_sharpe"].agg(["median", "min", "max"]).reset_index().to_csv(OUT / "stage2_breadth_curve.csv", index=False, float_format="%.4f")

meta = {"weeks": len(weeks), "first_signal": str(signal[weeks[0]].date()), "last_signal": str(signal[weeks[-1]].date()),
        "real_mean_rank_ic": real_ic, "placebo_gate_passed": gate, "accounting_nonmissing_share": coverage,
        "seconds": round(time.time() - t0)}
(OUT / "stage2_meta.json").write_text(json.dumps(meta, indent=1))
log(json.dumps(meta, indent=1))
log(pd.DataFrame(tests).to_string())
