"""Part 7, Stage 2 (design/breadth_plan.md): turn the CRSP daily file into the plan's panel and the weekly stock arm.

The licensed files stay in WRDS_DATA_DIR. Nothing here writes a security-level row into the repository.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from . import breadth, engine

DAILY_READ = ["permno", "date", "dlyret", "dlyprc", "dlyclose", "dlyhigh", "dlylow", "dlybid", "dlyask", "dlyvol",
              "shrout", "siccd", "primaryexch", "sharetype", "securitysubtype", "usincflg", "issuertype"]
EXCHANGE_CODE = {"N": 1, "A": 2, "Q": 3}
# Reasons under the "dropped" action that the legacy file does not code as performance delistings.
NON_PERFORMANCE_REASONS = {"PUBI", "FDCV", "SERQ", "MVB", "MVMF", "MVPAC", "VIO", "UNL", "MVTO", "MVNM", "MVPH",
                           "MVCHI", "MVMO"}
KEY = 100_000                        # permno * KEY + day number identifies a stock-day


def _map_year(frame: pd.DataFrame) -> pd.DataFrame:
    common = (frame["sharetype"].eq("NS") & frame["securitysubtype"].eq("COM") & frame["usincflg"].eq("Y")
              & frame["issuertype"].isin(["ACOR", "CORP"]))
    return pd.DataFrame({
        "permno": frame["permno"].astype("int32"), "date": pd.to_datetime(frame["date"]),
        "ret": frame["dlyret"].astype(float), "prc": frame["dlyprc"].astype(float),
        "close": frame["dlyclose"].astype(float), "high": frame["dlyhigh"].astype(float),
        "low": frame["dlylow"].astype(float), "bid": frame["dlybid"].astype(float),
        "ask": frame["dlyask"].astype(float), "vol": frame["dlyvol"].astype(float),
        "shrout": frame["shrout"].astype(float), "shrcd": np.where(common, 11, 0).astype("int8"),
        "exchcd": frame["primaryexch"].map(EXCHANGE_CODE).astype("int8"),
        "siccd": pd.to_numeric(frame["siccd"], errors="coerce").astype(float)})


def load_daily(root: Path) -> pd.DataFrame:
    files = sorted((root / "crsp_daily").glob("y[0-9]*.parquet"))
    panel = pd.concat([_map_year(pd.read_parquet(f, columns=DAILY_READ)) for f in files], ignore_index=True)
    return panel.sort_values(["permno", "date"], kind="stable").reset_index(drop=True)


def delisting_events(root: Path) -> pd.DataFrame:
    """One row per delisting: current-format date and return, legacy code where one exists, a mapped code otherwise."""
    current = pd.read_parquet(root / "stkdelists.parquet",
                              columns=["permno", "delistingdt", "delret", "delactiontype", "delreasontype"])
    legacy = pd.read_parquet(root / "dsedelist.parquet", columns=["permno", "dlstcd"]).query("dlstcd >= 200")
    out = current.merge(legacy.drop_duplicates("permno"), on="permno", how="left")
    out["delistingdt"] = pd.to_datetime(out["delistingdt"])
    performance = out["delactiontype"].eq("GDR") & ~out["delreasontype"].isin(NON_PERFORMANCE_REASONS)
    out["mapped"] = np.where(performance, 500, 200)
    out["code"] = out["dlstcd"].fillna(out["mapped"])
    return out


def attach_delisting(panel: pd.DataFrame, events: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Place each delisting on the stock's last row on or before its date, then compute the total return."""
    epoch = np.datetime64("1900-01-01")
    day = (panel["date"].to_numpy("datetime64[D]") - epoch).astype(np.int64)
    keys = panel["permno"].to_numpy(np.int64) * KEY + day
    event_day = (events["delistingdt"].to_numpy("datetime64[D]") - epoch).astype(np.int64)
    event_permno = events["permno"].to_numpy(np.int64)
    pos = np.searchsorted(keys, event_permno * KEY + event_day, side="right") - 1
    found = (pos >= 0) & (panel["permno"].to_numpy(np.int64)[np.clip(pos, 0, None)] == event_permno)
    panel = panel.copy()
    dlret, code = np.full(len(panel), np.nan), np.full(len(panel), np.nan)
    dlret[pos[found]] = events["delret"].to_numpy(float)[found]
    code[pos[found]] = events["code"].to_numpy(float)[found]
    panel["dlret"], panel["dlstcd"] = dlret, code
    panel["tret"] = breadth.total_return(panel["ret"], dlret, code, panel["exchcd"])
    missing_perf = np.isnan(dlret) & breadth.is_performance_delisting(code)
    gap = (event_day[found] - day[pos[found]])
    legacy = events["dlstcd"].notna().to_numpy()
    agree = (breadth.is_performance_delisting(events["dlstcd"].to_numpy(float)[legacy])
             == breadth.is_performance_delisting(events["mapped"].to_numpy(float)[legacy]))
    return panel, {"events": int(len(events)), "placed": int(found.sum()), "not_in_panel": int((~found).sum()),
                   "on_same_day": int((gap == 0).sum()), "gap_over_10_days": int((gap > 10).sum()),
                   "performance": int(breadth.is_performance_delisting(code).sum()),
                   "performance_return_missing_filled": int(missing_perf.sum()),
                   "code_from_legacy": int(legacy.sum()), "code_mapped": int((~legacy).sum()),
                   "mapping_agrees_with_legacy": float(agree.mean())}


def signal_universe(panel: pd.DataFrame, sched: pd.DataFrame) -> pd.DataFrame:
    """Rows (week, permno) of the primary universe, judged only from each signal date's own row."""
    week_of = pd.Series(np.arange(len(sched)), index=pd.DatetimeIndex(sched["signal"]))
    rows = panel.loc[panel["date"].isin(week_of.index), ["permno", "date", "prc", "shrout", "shrcd", "exchcd"]]
    out = []
    for date, day in rows.groupby("date", sort=True):
        keep = breadth.universe(day).to_numpy()
        size = breadth.market_cap(day["prc"], day["shrout"])
        out.append(pd.DataFrame({"week": int(week_of[date]), "permno": day["permno"].to_numpy()[keep],
                                 "size": size[keep], "exchcd": day["exchcd"].to_numpy()[keep]}))
    return pd.concat(out, ignore_index=True)


def signal_groups(panel: pd.DataFrame, sched: pd.DataFrame) -> pd.DataFrame:
    """Common stocks of at least $5 at each signal: micro (to the NYSE 20th percentile), small (to the median), big."""
    week_of = pd.Series(np.arange(len(sched)), index=pd.DatetimeIndex(sched["signal"]))
    rows = panel.loc[panel["date"].isin(week_of.index) & panel["shrcd"].isin(breadth.COMMON_SHARES)
                     & panel["exchcd"].isin(breadth.EXCHANGES), ["permno", "date", "prc", "shrout", "exchcd"]]
    out = []
    for date, day in rows.groupby("date", sort=True):
        size = breadth.market_cap(day["prc"], day["shrout"])
        nyse = (day["exchcd"].to_numpy() == breadth.NYSE) & np.isfinite(size)
        if not nyse.any():
            continue
        low, mid = np.quantile(size[nyse], [breadth.SIZE_PERCENTILE, 0.5])
        keep = (np.abs(day["prc"].to_numpy(float)) >= breadth.MIN_PRICE) & np.isfinite(size)
        group = np.select([size <= low, size <= mid], ["micro", "small"], "big")
        out.append(pd.DataFrame({"week": int(week_of[date]), "permno": day["permno"].to_numpy()[keep],
                                 "size": size[keep], "exchcd": day["exchcd"].to_numpy()[keep], "group": group[keep]}))
    return pd.concat(out, ignore_index=True)


def wide(panel: pd.DataFrame, column: str, days: pd.DatetimeIndex, names: np.ndarray) -> pd.DataFrame:
    """Date by stock table for the given stocks, from the sorted long panel."""
    j = np.searchsorted(names, panel["permno"].to_numpy())
    j_clip = np.clip(j, 0, len(names) - 1)
    keep = names[j_clip] == panel["permno"].to_numpy()
    i = days.get_indexer(panel["date"].to_numpy()[keep])
    out = np.full((len(days), len(names)), np.nan)
    out[i, j_clip[keep]] = panel[column].to_numpy(float)[keep]
    return pd.DataFrame(out, index=days, columns=names)


def total_return_index(returns: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(index while listed, index carried past the last row). A missing return inside a stock's life counts as zero."""
    seen = returns.notna().to_numpy()
    started = np.maximum.accumulate(seen, axis=0)
    ended = np.maximum.accumulate(seen[::-1], axis=0)[::-1]
    alive = started & ended
    growth = np.where(alive, 1.0 + np.nan_to_num(returns.to_numpy()), 1.0)
    level = np.cumprod(growth, axis=0)
    carried = pd.DataFrame(np.where(started, level, np.nan), index=returns.index, columns=returns.columns)
    live = pd.DataFrame(np.where(alive, level, np.nan), index=returns.index, columns=returns.columns)
    return live.where(live > 0), carried


def weekly_returns(live: pd.DataFrame, carried: pd.DataFrame, sched: pd.DataFrame) -> pd.DataFrame:
    """Entry close to exit close, including a delisting during the week.

    Missing if the stock has not started trading by the entry day or has stopped before it. A day without a return inside
    the stock's life counts as zero in the index, so such an entry day uses the last earlier close (design/deviations.md,
    item 37)."""
    entry, exit_ = pd.DatetimeIndex(sched["entry"]), pd.DatetimeIndex(sched["exit"])
    start = live.reindex(entry).to_numpy()
    return pd.DataFrame(carried.reindex(exit_).to_numpy() / start - 1.0, index=range(len(sched)), columns=live.columns)


def accounting_table(root: Path) -> pd.DataFrame:
    """One row per stock and fiscal year with the plan's accounting inputs and the first date each is usable."""
    f = pd.read_parquet(root / "funda.parquet")
    for col in f.columns.difference(["gvkey", "datadate"]):
        f[col] = pd.to_numeric(f[col], errors="coerce")
    f["datadate"] = pd.to_datetime(f["datadate"])
    f = f.sort_values(["gvkey", "datadate"]).drop_duplicates(["gvkey", "datadate"], keep="last").reset_index(drop=True)
    preferred = f["pstkrv"].fillna(f["pstkl"]).fillna(f["pstk"]).fillna(0.0)
    equity = f["seq"].fillna(f["ceq"] + f["pstk"]).fillna(f["at"] - f["lt"])
    f["be"] = (equity + f["txditc"].fillna(0.0) - preferred)
    f["be"] = f["be"].where(f["be"] > 0)
    previous = f.groupby("gvkey")[["datadate", "at", "act", "che", "lct", "dlc", "txp", "csho", "ajex"]].shift(1)
    gap = (f["datadate"] - previous["datadate"]).dt.days
    previous = previous.where(gap.between(300, 430))
    average_assets = ((f["at"] + previous["at"]) / 2.0).where(lambda v: v > 0)
    balance_sheet = ((f["act"] - previous["act"]) - (f["che"] - previous["che"]) - (f["lct"] - previous["lct"])
                     + (f["dlc"].fillna(0.0) - previous["dlc"].fillna(0.0))
                     + (f["txp"].fillna(0.0) - previous["txp"].fillna(0.0)) - f["dp"].fillna(0.0))
    assets = f["at"].where(f["at"] > 0)
    f["gp"] = (f["revt"] - f["cogs"]) / assets
    f["op"] = (f["revt"] - f["cogs"] - f["xsga"].fillna(0.0) - f["xint"].fillna(0.0)) / f["be"]
    f["ag"] = f["at"] / previous["at"].where(previous["at"] > 0) - 1.0
    f["accruals"] = (f["ib"] - f["oancf"]).fillna(balance_sheet) / average_assets
    adjusted, adjusted_previous = f["csho"] * f["ajex"], previous["csho"] * previous["ajex"]
    f["nsi"] = np.log(adjusted.where(adjusted > 0) / adjusted_previous.where(adjusted_previous > 0))
    q = pd.read_parquet(root / "fundq.parquet", columns=["gvkey", "datadate", "rdq"]).dropna(subset=["rdq"])
    q["datadate"], q["rdq"] = pd.to_datetime(q["datadate"]), pd.to_datetime(q["rdq"])
    f = f.merge(q.drop_duplicates(["gvkey", "datadate"]), on=["gvkey", "datadate"], how="left")
    f["rdq"] = f["rdq"].where(f["rdq"] >= f["datadate"])
    f["available"] = breadth.available_from(f["rdq"], f["datadate"]).to_numpy()
    links = pd.read_parquet(root / "ccm_links.parquet")
    links["permno"] = links["permno"].astype(int)
    keep = ["gvkey", "datadate", "available", "be", "ib", "gp", "op", "ag", "accruals", "nsi"]
    out = breadth.link_compustat(f[keep], links).sort_values(["permno", "available", "datadate"])
    return out.drop_duplicates(["permno", "available"], keep="last").reset_index(drop=True)


def accounting_features(index: pd.MultiIndex, members: pd.DataFrame, sched: pd.DataFrame,
                        accounts: pd.DataFrame) -> pd.DataFrame:
    """Weekly ranks of the seven accounting features for the given (week, asset) rows; a missing value is the middle."""
    rows = pd.DataFrame({"week": index.get_level_values(0), "permno": index.get_level_values(1).astype(int)})
    rows = rows.merge(members[["week", "permno", "size"]], on=["week", "permno"], how="left")
    rows["signal"] = pd.DatetimeIndex(sched["signal"]).to_numpy()[rows["week"].to_numpy()]
    rows["row"] = np.arange(len(rows))
    merged = pd.merge_asof(rows.sort_values("signal"), accounts.sort_values("available"), left_on="signal",
                           right_on="available", by="permno", direction="backward").sort_values("row")
    fresh = merged["signal"] <= merged["datadate"] + pd.DateOffset(months=24)
    market = merged["size"].to_numpy() / 1000.0                 # CRSP thousands to Compustat millions
    raw = pd.DataFrame({"bm": merged["be"].to_numpy() / market, "ep": merged["ib"].to_numpy() / market,
                        "gp": merged["gp"].to_numpy(), "op": merged["op"].to_numpy(), "ag": merged["ag"].to_numpy(),
                        "accruals": merged["accruals"].to_numpy(), "nsi": merged["nsi"].to_numpy()}, index=index)
    raw = raw.where(pd.DataFrame({c: fresh.to_numpy() for c in raw.columns}, index=index)).replace([np.inf, -np.inf], np.nan)
    grouped = raw.groupby(level=0)
    return (((grouped.rank() - 0.5).div(grouped.transform("count")) - 0.5).fillna(0.0))


def stock_panel(members: pd.DataFrame, features: dict[str, pd.DataFrame], returns: pd.DataFrame,
                sched: pd.DataFrame) -> engine.Panel:
    """Ranks among stocks in the universe with every feature at the signal. A later missing return never removes a row."""
    signal = pd.DatetimeIndex(sched["signal"])
    names = list(features)
    in_universe = (members.assign(flag=True).pivot(index="week", columns="permno", values="flag")
                   .reindex(index=range(len(sched)), columns=returns.columns).notna())
    tables = {}
    for name in names:
        table = features[name].reindex(signal)
        table.index = range(len(sched))
        tables[name] = table.replace([np.inf, -np.inf], np.nan).where(in_universe)
    eligible = in_universe.copy()
    for table in tables.values():
        eligible &= table.notna()
    ranked = {name: engine.cs_rank(table.where(eligible)).stack() for name, table in tables.items()}
    X = pd.concat(ranked, axis=1)[names]
    X.index.names = ["week", "asset"]
    R = returns.stack(future_stack=True)
    R.index.names = ["week", "asset"]
    R = R.reindex(X.index)
    y = R.groupby(level="week").transform(lambda v: (v.rank() - 0.5) / v.notna().sum() - 0.5)
    return engine.Panel(sched=sched, X=X, ret=R, y=y, features=names)
