"""Part 10, addendum (design/text_signal_plan.md): the Part 5 optimizer on the word-count similarity. Descriptive.

Each month, over the stocks with a signal and 52 weekly returns completed by the signal date (design/deviations.md,
item 49), from the drifted holdings d:
    maximize  alpha'h - (gamma / 2) h' Sigma h - sum_i kappa_i |h_i - d_i|,  sum(h) = 0, ||h||_1 <= 2
Sigma is the Ledoit-Wolf shrinkage of the 52 weekly returns (qmb.rebalance.optimizer.ledoit_wolf, written as a
52-row factor plus a diagonal); alpha = IC x sigma x z with IC the 1996-2014 mean monthly rank IC; kappa_i = m x the
stock's one-way cost. gamma and m are chosen on 1996-2014 by the Part 5 rule (qmb.rebalance.optimizer.select).
Writes reports/text/optimizer.csv.
"""
from __future__ import annotations

import importlib.util
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cvxpy as cp
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from qmb.rebalance import optimizer as opt  # noqa: E402

spec = importlib.util.spec_from_file_location("tt", ROOT / "scripts" / "28_text_tests.py")
tt = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tt)
DATA, WORK, OUT = tt.DATA, tt.WORK, tt.OUT
BORROW = 50.0 / 1e4 / 12


def inputs():
    days = pd.DatetimeIndex(np.load(WORK / "days.npy"))
    sched = pd.read_parquet(WORK / "sched.parquet")
    sched["hold"] = pd.PeriodIndex(sched.hold, freq="M")
    members = pd.read_parquet(WORK / "members.parquet")
    monthly = pd.read_parquet(WORK / "monthly_returns.parquet")
    costs = pd.read_parquet(WORK / "costs.parquet")
    grid = tt.signal_grid(members, sched, tt.filings_by_stock(days))
    grid = grid[grid.valid].drop_duplicates(["week", "permno"])
    weekly = pd.read_parquet(DATA / "work" / "stocks_y.parquet")["ret"].unstack("asset")
    wsched = pd.read_parquet(DATA / "work" / "schedule.parquet")
    return sched, grid, monthly, costs, weekly, wsched


def month_inputs(sched, grid, monthly, costs, weekly, wsched, ic):
    """Per month: stock names, alpha, factor rows F and diagonal so that Sigma = F'F + diag, costs, returns."""
    out = {}
    exits = pd.DatetimeIndex(wsched["exit"])
    for t, g in grid.groupby("week"):
        signal = sched.signal.iat[t]
        last = int(np.searchsorted(exits.values, np.datetime64(signal), side="right")) - 1
        rows = weekly.index[(weekly.index <= last) & (weekly.index > last - 52)]
        R = weekly.loc[rows, weekly.columns.intersection(g.permno.astype(int))]
        R = R.loc[:, R.notna().sum() == 52]
        if R.shape[1] < 50:
            continue
        names = R.columns.astype(int)
        X = R.to_numpy()
        T, n = X.shape
        Xc = X - X.mean(axis=0)
        cov, delta = opt.ledoit_wolf(X)
        mu = np.trace(Xc.T @ Xc / T) / n
        F = np.sqrt((1.0 - delta) / T) * Xc          # (1 - delta) S = F'F
        diag = np.full(n, delta * mu)                 # + delta mu I
        sigma = np.sqrt(np.diag(cov))
        score = g.set_index(g.permno.astype(int)).sim_word.reindex(names)
        z = ((score - score.mean()) / score.std(ddof=0)).to_numpy()
        out[t] = {"names": names, "alpha": ic * sigma * z, "F": F, "diag": diag,
                  "cost": costs.loc[t].reindex(names.astype(str)).fillna(200.0).to_numpy() / 1e4,
                  "ret": monthly.loc[t].reindex(names.astype(str)).to_numpy(),
                  "all_costs": costs.loc[t] / 1e4}
    return out


def solve(inp, gamma, kappa_mult, d):
    n = len(inp["names"])
    h = cp.Variable(n)
    risk = cp.sum_squares(inp["F"] @ h) + cp.sum(cp.multiply(inp["diag"], cp.square(h)))
    kappa = kappa_mult * inp["cost"]
    obj = cp.Maximize(inp["alpha"] @ h - gamma / 2.0 * risk - cp.norm1(cp.multiply(kappa, h - d)))
    cp.Problem(obj, [cp.sum(h) == 0, cp.norm1(h) <= opt.GROSS]).solve(solver=cp.CLARABEL)
    return np.asarray(h.value) if h.value is not None else np.zeros(n)


def run(point, months, per_month):
    gamma, m = point
    held = pd.Series(dtype=float)
    rows = []
    for t in months:
        inp = per_month[t]
        names = pd.Index(inp["names"])
        d = held.reindex(names, fill_value=0.0).to_numpy()
        h = pd.Series(solve(inp, gamma, m, d), index=names)
        gone = held.drop(names, errors="ignore")
        r = pd.Series(np.nan_to_num(inp["ret"]), index=names)
        gone_cost = inp["all_costs"].reindex(gone.index.astype(str)).fillna(0.02).to_numpy()
        cost = float((np.abs(h - pd.Series(d, index=names)) * inp["cost"]).sum()) + float((np.abs(gone).to_numpy() * gone_cost).sum())
        gross = float((h * r).sum())
        short = float(-h[h < 0].sum())
        rows.append({"week": t, "gross": gross, "net": gross - cost - short * BORROW, "short": short,
                     "turnover": float(np.abs(h - pd.Series(d, index=names)).sum() + np.abs(gone).sum())})
        held = (h * (1 + r)) / (1 + gross) if 1 + gross > 0 else h * 0
    return point, pd.DataFrame(rows)


def main():
    sched, grid, monthly, costs, weekly, wsched = inputs()
    train = sched.index[(sched.hold >= tt.EARLY[0]) & (sched.hold <= tt.EARLY[1])]
    test = sched.index[(sched.hold >= tt.TEST[0]) & (sched.hold <= tt.TEST[1])]
    ics = []
    for t, g in grid[grid.week.isin(train)].groupby("week"):
        r = monthly.loc[t].reindex(g.permno.astype(int).astype(str)).to_numpy()
        ok = ~np.isnan(r)
        if ok.sum() > 20:
            ics.append(pd.Series(g.sim_word.to_numpy()[ok]).rank().corr(pd.Series(r[ok]).rank()))
    ic = float(np.nanmean(ics))
    per_month = month_inputs(sched, grid, monthly, costs, weekly, wsched, ic)
    train_m = [t for t in train if t in per_month]
    test_m = [t for t in test if t in per_month]
    points = opt.grid(5.0)
    with ProcessPoolExecutor(max_workers=20) as pool:
        trained = dict(pool.map(run, points, [train_m] * len(points), [per_month] * len(points)))
    summary = {p: (b.net.mean() / b.net.std(ddof=1) * np.sqrt(12), b.short.mean()) for p, b in trained.items()}
    best, admissible = opt.select(summary)
    _, book = run(best, test_m, per_month)
    rows = [{"book": "optimizer", "gamma": best[0], "m": best[1], "admissible": admissible, "ic_train": ic,
             "months": len(book), "volatility_a_year": book.gross.std(ddof=1) * np.sqrt(12),
             "turnover_a_year": book.turnover.mean() * 12,
             "net_sharpe": book.net.mean() / book.net.std(ddof=1) * np.sqrt(12)}]
    ls = pd.read_csv(OUT / "monthly_long_short.csv", index_col=0)
    ls = ls[(pd.PeriodIndex(ls.index, freq="M") >= tt.TEST[0]) & (pd.PeriodIndex(ls.index, freq="M") <= tt.TEST[1])]
    rows.append({"book": "value-weighted quintiles", "months": len(ls),
                 "volatility_a_year": ls.word_vw_gross.std(ddof=1) * np.sqrt(12),
                 "turnover_a_year": ls.word_vw_turnover.mean() * 12,
                 "net_sharpe": ls.word_vw_net.mean() / ls.word_vw_net.std(ddof=1) * np.sqrt(12)})
    pd.DataFrame(rows).to_csv(OUT / "optimizer.csv", index=False, float_format="%.6f")
    pd.DataFrame([{"gamma": p[0], "m": p[1], "train_net_sharpe": s[0], "train_mean_short": s[1]}
                  for p, s in summary.items()]).to_csv(OUT / "optimizer_selection.csv", index=False, float_format="%.6f")
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()
