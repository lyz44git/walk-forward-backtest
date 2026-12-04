"""Part 10 (design/text_signal_plan.md; choices in design/deviations.md, items 39 to 45 and 50): step 0 and tests T1
to T5, with the tone-change book reported, not tested.

Run with a Python that reads the WRDS files. Licensed data and stock-level values stay outside the repository;
reports/text/ receives aggregates only.

Usage:
  WRDS_DATA_DIR=... python scripts/28_text_tests.py step0    # counts only; no return is read
  WRDS_DATA_DIR=... python scripts/28_text_tests.py tests    # the tests, run once
  WRDS_DATA_DIR=... python scripts/28_text_tests.py report   # the books by period, from the saved series
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from qmb import breadth, breadth_stage2 as s2, native  # noqa: E402

DATA = Path(os.environ["WRDS_DATA_DIR"])
EDGAR = Path(os.environ.get("EDGAR_DATA_DIR", "/Volumes/LaCie 3/edgar_data"))
WORK = DATA / "work" / "text"
OUT = ROOT / "reports" / "text"
FIRST_YEAR = 1994
TEST = (pd.Period("2015-01", "M"), pd.Period("2025-12", "M"))
EARLY = (pd.Period("1996-01", "M"), pd.Period("2014-12", "M"))
CARRY_DAYS, BLOCK, DRAWS, SEED = 100, 6, 50_000, 20261203
t0 = time.time()
log = lambda *a: print(f"[{time.time() - t0:6.0f}s]", *a, flush=True)


# ------------------------------------------------------------------ inputs
def monthly_schedule(days: pd.DatetimeIndex) -> pd.DataFrame:
    """Signal on the last trading day of a month; entry and exit on the first trading day of the next two months.
    The last month exits on the last trading day in the data."""
    d = pd.Series(days, index=days.to_period("M"))
    last, first = d.groupby(level=0).max(), d.groupby(level=0).min()
    months = last.index
    rows = []
    for m in months:
        if m + 1 not in first.index:
            break
        exit_ = first[m + 2] if m + 2 in first.index else days[-1]
        rows.append({"signal": last[m], "entry": first[m + 1], "exit": exit_, "hold": m + 1})
    return pd.DataFrame(rows)


def load_panel() -> pd.DataFrame:
    files = [f for f in sorted((DATA / "crsp_daily").glob("y[0-9]*.parquet")) if int(f.stem[1:]) >= FIRST_YEAR]
    panel = pd.concat([s2._map_year(pd.read_parquet(f, columns=s2.DAILY_READ)) for f in files], ignore_index=True)
    panel = panel.sort_values(["permno", "date"], kind="stable").reset_index(drop=True)
    panel, _ = s2.attach_delisting(panel, s2.delisting_events(DATA))
    return panel


def filings_by_stock(days: pd.DatetimeIndex) -> pd.DataFrame:
    """Every downloaded filing, on every stock linked to its CIK on the day it became public, with the first trading
    day it can be used and its signals (missing when it has no year-earlier filing)."""
    rows = pd.read_parquet(EDGAR / "tf_rows.parquet")
    sig = pd.read_parquet(EDGAR / "signals.parquet")
    keep = ["accession", "sim_word", "prior_row", "row"] + [c for c in ("sim_enc", "tone_change") if c in sig]
    f = rows.merge(sig[keep], on="accession", how="left")
    links = pd.read_csv(EDGAR / "linked_ciks.csv")
    links["linkdt"] = pd.to_datetime(links.linkdt)
    links["linkenddt"] = pd.to_datetime(links.linkenddt.replace("E", np.nan), errors="coerce").fillna(pd.Timestamp("2099-12-31"))
    f = f.merge(links[["cik", "permno", "linkdt", "linkenddt"]], on="cik")
    f = f[(f.public >= f.linkdt) & (f.public <= f.linkenddt)].drop(columns=["linkdt", "linkenddt"])
    f["permno"] = f.permno.astype("int64")
    idx = np.searchsorted(days.values, f.public.values.astype("datetime64[ns]"), side="right")
    f = f[idx < len(days)].copy()
    f["usable"] = days.values[idx[idx < len(days)]]
    f["row_self"] = rows.reset_index().set_index("accession").loc[f.accession, "index"].to_numpy()
    return f.sort_values("usable")


def signal_grid(members: pd.DataFrame, sched: pd.DataFrame, f: pd.DataFrame) -> pd.DataFrame:
    """Each universe stock at each signal date with its latest usable filing, kept if that filing has a signal and
    became public at most 100 calendar days earlier."""
    g = members.assign(date=sched.signal.to_numpy()[members.week.to_numpy()]).sort_values("date")
    g["permno"] = g.permno.astype("int64")
    m = pd.merge_asof(g, f, left_on="date", right_on="usable", by="permno", direction="backward")
    m["age"] = (m.date - m.public).dt.days
    m["has_filing"] = m.accession.notna() & (m.age <= CARRY_DAYS)
    m["valid"] = m.has_filing & m.sim_word.notna()
    return m


# ------------------------------------------------------------------ step 0
def step0() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    rows = pd.read_parquet(EDGAR / "tf_rows.parquet")
    sig = pd.read_parquet(EDGAR / "signals.parquet")
    manifest = pd.DataFrame([json.loads(x) for x in (EDGAR / "manifest.jsonl").read_text().splitlines() if x.strip()])
    listed = pd.read_parquet(EDGAR / "filing_list.parquet")
    by_year = rows.assign(year=rows.date_filed.dt.year).groupby(["year", "form"]).size().unstack(fill_value=0)
    by_year.to_csv(OUT / "step0_filings_by_year.csv")
    status = manifest.drop_duplicates("accession", keep="last").status.value_counts()
    gap = sig.gap_days.describe(percentiles=[0.01, 0.05, 0.5, 0.95, 0.99])
    days = pd.DatetimeIndex(np.load(WORK / "days.npy")) if (WORK / "days.npy").exists() else None
    out = {"filings_listed": int(len(listed)), "filings_downloaded_ok": int(len(rows)),
           "download_status": {k: int(v) for k, v in status.items()},
           "filings_with_year_earlier_pair": int(len(sig)), "pair_gap_days": {k: float(v) for k, v in gap.items()},
           "median_characters": float(rows.chars.median()), "share_under_5000_characters": float((rows.chars < 5000).mean())}
    if (EDGAR / "tone_rows.parquet").exists():
        share = pd.read_parquet(EDGAR / "tone_rows.parquet").negative_share
        out["negative_share_percentiles"] = {k: float(v) for k, v in share.quantile([0.01, 0.5, 0.99]).items()}
    if days is not None:
        members = pd.read_parquet(WORK / "members.parquet")
        sched = pd.read_parquet(WORK / "sched.parquet")
        grid = signal_grid(members, sched, filings_by_stock(days))
        grid["year"] = pd.PeriodIndex(sched.hold, freq="M").year.to_numpy()[grid.week.to_numpy()]  # hold is stored as text
        cov = grid.groupby("year").agg(stock_months=("valid", "size"), with_filing=("has_filing", "mean"),
                                                  with_signal=("valid", "mean"))
        cov.to_csv(OUT / "step0_coverage_by_year.csv")
        out["link_rate_universe_stocks_with_a_cik"] = float(
            members.permno.astype("int64").isin(pd.read_csv(EDGAR / "linked_ciks.csv").permno).mean())
    (OUT / "step0.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


def prepare() -> None:
    """Build and cache the CRSP inputs (no return is summarized here)."""
    WORK.mkdir(parents=True, exist_ok=True)
    panel = load_panel()
    days = pd.DatetimeIndex(np.sort(panel["date"].unique()))
    sched = monthly_schedule(days)
    sched = sched[sched.hold >= pd.Period("1996-01", "M")].reset_index(drop=True)
    members = s2.signal_universe(panel, sched)
    names = np.sort(members.permno.unique())
    fields = {c: s2.wide(panel, c, days, names) for c in ("tret", "bid", "ask", "high", "low", "close")}
    live, carried = s2.total_return_index(fields["tret"])
    monthly = s2.weekly_returns(live, carried, sched)
    positive = {c: fields[c].where(fields[c] > 0) for c in ("high", "low", "close")}
    quoted = breadth.quoted_spread(fields["bid"], fields["ask"]).reindex(pd.DatetimeIndex(sched.signal)).to_numpy()
    estimate = breadth.abdi_ranaldo(positive["high"], positive["low"], positive["close"]).reindex(
        pd.DatetimeIndex(sched.signal)).to_numpy()
    costs = pd.DataFrame(breadth.one_way_cost_bps(np.where(np.isnan(quoted), estimate, quoted)),
                         index=range(len(sched)), columns=names)
    np.save(WORK / "days.npy", days.values)
    sched.assign(hold=sched.hold.astype(str)).to_parquet(WORK / "sched.parquet", index=False)
    members.to_parquet(WORK / "members.parquet", index=False)
    monthly.columns = monthly.columns.astype(str)
    costs.columns = costs.columns.astype(str)
    monthly.to_parquet(WORK / "monthly_returns.parquet")
    costs.to_parquet(WORK / "costs.parquet")
    log("prepared", len(sched), "months", len(names), "stocks")


# ------------------------------------------------------------------ tests
def quintile_targets(score: pd.Series, size: pd.Series, value: bool = True) -> pd.Series:
    """Long the fifth with the highest similarity, short the lowest; 100% per leg, value- or equal-weighted."""
    score = score.dropna()
    if len(score) < 10:
        return pd.Series(dtype=float)
    q = pd.qcut(score.rank(method="first"), 5, labels=False)
    w = size.reindex(score.index) if value else pd.Series(1.0, index=score.index)
    long, short = w[q == 4], w[q == 0]
    return pd.concat([long / long.sum(), -short / short.sum()])


def run_book(grid, column, monthly, costs, value=True):
    targets = {}
    for week, g in grid[grid[column].notna()].groupby("week"):
        g = g.drop_duplicates("permno").set_index(g.drop_duplicates("permno").permno.astype(str))
        targets[week] = quintile_targets(g[column], g["size"], value)
    weeks = sorted(targets)
    book = breadth.account(targets, monthly.loc[weeks], costs.loc[weeks])
    book["borrow"] = book["borrow"] * breadth.WEEKS_PER_YEAR / 12      # deviations item 44
    book["net"] = book["gross"] - book["cost"] - book["borrow"]
    return book


def placebo_scores(grid: pd.DataFrame, X) -> pd.Series:
    """Similarity of each stock's current filing to the year-earlier filing of another firm drawn at random from the same
    size fifth and form type at the same signal date."""
    rng = np.random.default_rng(SEED)
    out = pd.Series(np.nan, index=grid.index)
    v = grid[grid.valid].copy()
    v["size5"] = v.groupby("week")["size"].transform(lambda s: pd.qcut(s.rank(method="first"), 5, labels=False))
    for _, cell in v.groupby(["week", "size5", "group"]):
        if len(cell) < 2:
            continue
        order = rng.permutation(len(cell))
        partner = np.roll(order, 1)
        same = cell.cik.to_numpy()[order] == cell.cik.to_numpy()[partner]
        if same.any():  # a firm with two share classes in one cell: shift once more
            partner = np.roll(order, 2)
        cur = cell.row_self.to_numpy()[order].astype(int)
        prior = cell.prior_row.to_numpy()[partner].astype(int)
        sims = np.asarray(X[cur].multiply(X[prior]).sum(axis=1)).ravel()
        sims[cell.cik.to_numpy()[order] == cell.cik.to_numpy()[partner]] = np.nan  # still the same firm: no placebo
        out.loc[cell.index[order]] = sims
    return out


def interval(stat_draws, level):
    a = (1 - level) / 2
    return float(np.quantile(stat_draws, a)), float(np.quantile(stat_draws, 1 - a))


def tests() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    days = pd.DatetimeIndex(np.load(WORK / "days.npy"))
    sched = pd.read_parquet(WORK / "sched.parquet")
    sched["hold"] = pd.PeriodIndex(sched.hold, freq="M")
    members = pd.read_parquet(WORK / "members.parquet")
    monthly = pd.read_parquet(WORK / "monthly_returns.parquet")
    costs = pd.read_parquet(WORK / "costs.parquet")
    grid = signal_grid(members, sched, filings_by_stock(days))
    X = sparse.load_npz(EDGAR / "tf_hashed.npz").tocsr()
    grid["placebo"] = placebo_scores(grid, X)
    grid["word"] = grid.sim_word.where(grid.valid)
    grid["enc"] = grid.sim_enc.where(grid.valid) if "sim_enc" in grid else np.nan
    # tone (deviations item 50): long the fifth whose negative-word share fell most, short the fifth where it rose most
    grid["tone"] = -grid.tone_change.where(grid.valid) if "tone_change" in grid else np.nan
    books = {"word_vw": run_book(grid, "word", monthly, costs), "word_ew": run_book(grid, "word", monthly, costs, False),
             "placebo_vw": run_book(grid, "placebo", monthly, costs)}
    if grid["enc"].notna().any():
        books["enc_vw"] = run_book(grid, "enc", monthly, costs)
    if grid["tone"].notna().any():
        books["tone_vw"] = run_book(grid, "tone", monthly, costs)
    hold = sched.hold
    series = pd.DataFrame({f"{k}_{c}": b[c] for k, b in books.items() for c in ("gross", "net", "turnover")})
    series.index = hold.to_numpy()[series.index]
    series.index = series.index.astype(str)
    series.to_csv(OUT / "monthly_long_short.csv", float_format="%.6f")

    def window(lo, hi):
        p = pd.PeriodIndex(series.index, freq="M")
        return series[(p >= lo) & (p <= hi)]

    test = window(*TEST)
    idx = native.bootstrap_indices(len(test), BLOCK, DRAWS, 0)
    mean_draws = lambda x: x.to_numpy()[idx].mean(axis=1)
    sharpe_draws = lambda x: (lambda s: s.mean(axis=1) / s.std(axis=1, ddof=1) * np.sqrt(12))(x.to_numpy()[idx])
    rows = []
    g = test["word_vw_gross"]
    t1 = mean_draws(g)
    lo, hi = interval(t1, 0.975)
    t1_pass = lo > 0
    rows.append({"test": "T1 primary: mean monthly gross long-short, word-count, value-weighted, 2015-2025",
                 "estimate": g.mean(), "ci_975_low": lo, "ci_975_high": hi, "months": len(g),
                 "reading": "passes" if t1_pass else "not detected"})
    n = test["word_vw_net"]
    sh = n.mean() / n.std(ddof=1) * np.sqrt(12)
    lo, hi = interval(sharpe_draws(n), 0.975)
    rows.append({"test": "T2 primary: net Sharpe ratio, same book", "estimate": sh, "ci_975_low": lo, "ci_975_high": hi,
                 "months": len(n), "reading": ("passes" if lo > 0 else "not detected") if t1_pass else "not read (T1 did not pass)"})
    if "enc_vw_gross" in test:
        d = test["enc_vw_gross"] - test["word_vw_gross"]
        lo, hi = interval(mean_draws(d), 0.95)
        rows.append({"test": "T3: encoder minus word-count, mean monthly gross", "estimate": d.mean(), "ci_95_low": lo,
                     "ci_95_high": hi, "months": len(d),
                     "reading": ("passes" if lo > 0 else "not detected") if t1_pass else "descriptive (T1 did not pass)"})
    early = window(*EARLY)["word_vw_gross"]
    idx_e = native.bootstrap_indices(len(early), BLOCK, DRAWS, 1)
    lo, hi = interval(early.to_numpy()[idx_e].mean(axis=1), 0.95)
    rows.append({"test": "T4: T1 statistic, 1996-2014 (published sample)", "estimate": early.mean(), "ci_95_low": lo,
                 "ci_95_high": hi, "months": len(early), "reading": "descriptive"})
    p = test["placebo_vw_gross"]
    lo, hi = interval(mean_draws(p), 0.95)
    rows.append({"test": "T5: placebo, T1 statistic", "estimate": p.mean(), "ci_95_low": lo, "ci_95_high": hi,
                 "months": len(p), "reading": "includes zero" if lo <= 0 <= hi else "excludes zero: pipeline check"})
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "tests.csv", index=False, float_format="%.6f")
    report()
    print(table.to_string(index=False))


def report() -> None:
    """The books by period, from the saved monthly series; no test is run (deviations item 52). A period is reported
    for a book only if the book has a value in at least 90% of its months: the encoder book starts in October 2014,
    since the encoder is computed only for filings needed by 2015-2025 signals."""
    series = pd.read_csv(OUT / "monthly_long_short.csv", index_col=0)
    p = pd.PeriodIndex(series.index, freq="M")
    reported = []
    for name in ("word_vw", "word_ew", "enc_vw", "tone_vw", "placebo_vw"):
        if f"{name}_gross" not in series:
            continue
        for label, (lo_, hi_) in {"2015-2025": TEST, "1996-2014": EARLY, "1996-2025": (EARLY[0], TEST[1])}.items():
            w = series[(p >= lo_) & (p <= hi_)]
            have = int(w[f"{name}_gross"].notna().sum())
            if have < 0.9 * len(w):
                continue
            reported.append({"book": name, "period": label, "mean_gross": w[f"{name}_gross"].mean(),
                             "mean_net": w[f"{name}_net"].mean(),
                             "net_sharpe": w[f"{name}_net"].mean() / w[f"{name}_net"].std(ddof=1) * np.sqrt(12),
                             "turnover_a_year": w[f"{name}_turnover"].mean() * 12, "months": have})
    pd.DataFrame(reported).to_csv(OUT / "reported.csv", index=False, float_format="%.6f")


if __name__ == "__main__":
    {"prepare": prepare, "step0": step0, "tests": tests, "report": report}[sys.argv[1]]()
