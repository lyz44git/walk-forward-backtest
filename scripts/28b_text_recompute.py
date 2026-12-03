"""Part 10: independent recomputation of the T1 and T2 point estimates (design/text_signal_plan.md, Outputs).

Separate code from scripts/28_text_tests.py for every step after the shared inputs (the CRSP files, the universe and costs
cached by `28_text_tests.py prepare`, and the filing signals): the latest filing of each stock is found by search, not
merge_asof; holding-month returns are compounded from daily total returns, not from a return index; quintiles are cut by
sorting; turnover and drift are computed here. Writes reports/text/recompute.csv.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from qmb import breadth_stage2 as s2  # noqa: E402

DATA = Path(os.environ["WRDS_DATA_DIR"])
EDGAR = Path(os.environ.get("EDGAR_DATA_DIR", "/Volumes/LaCie 3/edgar_data"))
WORK = DATA / "work" / "text"
OUT = ROOT / "reports" / "text"


def main() -> None:
    sched = pd.read_parquet(WORK / "sched.parquet")
    members = pd.read_parquet(WORK / "members.parquet")
    costs = pd.read_parquet(WORK / "costs.parquet")
    days = pd.DatetimeIndex(np.load(WORK / "days.npy"))
    test = sched.index[(sched.hold >= "2015-01") & (sched.hold <= "2025-12")]

    # filings by stock: link valid on the public day, usable from the next trading day
    rows = pd.read_parquet(EDGAR / "tf_rows.parquet")
    sig = pd.read_parquet(EDGAR / "signals.parquet")[["accession", "sim_word"]]
    links = pd.read_csv(EDGAR / "linked_ciks.csv")
    end = pd.to_datetime(links.linkenddt.replace("E", np.nan), errors="coerce").fillna(pd.Timestamp("2099-12-31"))
    f = rows.merge(sig, on="accession", how="left").merge(links.assign(linkenddt=end), on="cik")
    f = f[(f.public >= pd.to_datetime(f.linkdt)) & (f.public <= f.linkenddt)]
    pos = np.searchsorted(days.values, f.public.values.astype("datetime64[ns]"), side="right")
    f = f[pos < len(days)].assign(usable=days.values[pos[pos < len(days)]])
    by_stock = {int(p): g.sort_values("usable") for p, g in f.groupby("permno")}

    # daily total returns for compounding
    files = [x for x in sorted((DATA / "crsp_daily").glob("y[0-9]*.parquet")) if int(x.stem[1:]) >= 2014]
    panel = pd.concat([s2._map_year(pd.read_parquet(x, columns=s2.DAILY_READ)) for x in files], ignore_index=True)
    panel = panel.sort_values(["permno", "date"]).reset_index(drop=True)
    panel, _ = s2.attach_delisting(panel, s2.delisting_events(DATA))
    daily = {int(p): g.set_index("date")["tret"] for p, g in panel.groupby("permno")}

    def hold_return(permno, entry, exit_):
        r = daily.get(permno)
        if r is None or r.index[0] > entry or r.index[-1] < entry:
            return np.nan
        window = r[(r.index > entry) & (r.index <= exit_)]
        return float(np.prod(1.0 + window.fillna(0.0).to_numpy()) - 1.0)

    out, held = [], pd.Series(dtype=float)
    for t in test:
        signal, entry, exit_ = sched.loc[t, ["signal", "entry", "exit"]]
        m = members[members.week == t]
        score, size = {}, {}
        for permno, sz in zip(m.permno.astype(int), m["size"]):
            g = by_stock.get(permno)
            if g is None:
                continue
            k = np.searchsorted(g.usable.values, np.datetime64(signal), side="right") - 1
            if k < 0:
                continue
            last = g.iloc[k]
            if (signal - last.public).days <= 100 and pd.notna(last.sim_word):
                score[permno], size[permno] = last.sim_word, sz
        s = pd.Series(score)
        order = s.rank(method="first").sort_values()
        n = len(order)
        cut = [int(np.floor(n * q / 5)) for q in range(6)]
        top, bottom = order.index[cut[4]:], order.index[:cut[1]]
        w = pd.concat([pd.Series(size)[top] / pd.Series(size)[top].sum(),
                       -pd.Series(size)[bottom] / pd.Series(size)[bottom].sum()])
        r = pd.Series({p: hold_return(p, entry, exit_) for p in w.index})
        gross = float((w * r.fillna(0.0)).sum())
        names = held.index.union(w.index)
        trade = (w.reindex(names, fill_value=0) - held.reindex(names, fill_value=0)).abs()
        c = costs.loc[t].reindex(names.astype(str)).fillna(200.0).to_numpy() / 1e4
        cost = float((trade.to_numpy() * c).sum())
        borrow = float(-w[w < 0].sum()) * 50 / 1e4 / 12
        out.append({"hold": sched.loc[t, "hold"], "gross": gross, "net": gross - cost - borrow, "turnover": trade.sum()})
        grown = w * (1 + r.fillna(0.0))
        held = grown / (1 + gross) if 1 + gross > 0 else grown * 0
    df = pd.DataFrame(out)
    mine = pd.read_csv(OUT / "monthly_long_short.csv", index_col=0)
    mine = mine.loc[df.hold.astype(str)]
    summary = pd.DataFrame([{
        "statistic": "T1 mean monthly gross", "recomputed": df.gross.mean(), "tests_script": mine.word_vw_gross.mean()},
        {"statistic": "T2 net Sharpe", "recomputed": df.net.mean() / df.net.std(ddof=1) * np.sqrt(12),
         "tests_script": mine.word_vw_net.mean() / mine.word_vw_net.std(ddof=1) * np.sqrt(12)},
        {"statistic": "largest monthly gross difference", "recomputed": float(np.abs(df.gross.to_numpy() - mine.word_vw_gross.to_numpy()).max()),
         "tests_script": 0.0}])
    summary.to_csv(OUT / "recompute.csv", index=False, float_format="%.8f")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
