"""Part 10 (design/text_signal_plan.md): schedule, signal carry, targets and placebo of scripts/28_text_tests.py,
on synthetic data."""
import importlib.util
import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("WRDS_DATA_DIR", "/nonexistent")
spec = importlib.util.spec_from_file_location("tt", ROOT / "scripts" / "28_text_tests.py")
tt = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tt)


def test_monthly_schedule_signal_entry_exit():
    days = pd.bdate_range("2015-01-01", "2015-04-30")
    s = tt.monthly_schedule(days)
    assert s.signal.iloc[0] == pd.Timestamp("2015-01-30")
    assert s.entry.iloc[0] == pd.Timestamp("2015-02-02") and s.exit.iloc[0] == pd.Timestamp("2015-03-02")
    assert s.hold.iloc[0] == pd.Period("2015-02", "M")
    assert s.exit.iloc[-1] == days[-1]          # the last month exits on the last day in the data


def test_signal_grid_carries_latest_filing_for_100_days_only():
    sched = pd.DataFrame({"signal": pd.to_datetime(["2015-01-30", "2015-02-27", "2015-05-29"])})
    members = pd.DataFrame({"week": [0, 1, 2], "permno": [1, 1, 1], "size": [5.0, 5.0, 5.0]})
    f = pd.DataFrame({"permno": [1, 1], "usable": pd.to_datetime(["2015-01-05", "2015-02-10"]),
                      "public": pd.to_datetime(["2015-01-02", "2015-02-09"]), "accession": ["a", "b"],
                      "sim_word": [0.9, np.nan]})
    g = tt.signal_grid(members, sched, f).sort_values("date")
    assert g.valid.tolist() == [True, False, False]     # Feb: newer filing has no pair; May: older than 100 days
    assert g.has_filing.tolist() == [True, True, False]


def test_quintile_targets_value_weighted_legs():
    score = pd.Series(np.arange(10, dtype=float), index=[f"s{i}" for i in range(10)])
    size = pd.Series(np.arange(1, 11, dtype=float), index=score.index)
    t = tt.quintile_targets(score, size)
    assert np.isclose(t[t > 0].sum(), 1) and np.isclose(t[t < 0].sum(), -1)
    assert set(t[t > 0].index) == {"s8", "s9"} and set(t[t < 0].index) == {"s0", "s1"}
    assert np.isclose(t["s9"], 10 / 19)


def test_placebo_pairs_each_filing_with_another_firm():
    n = 20                                     # four stocks in each size fifth
    X = sparse.identity(n, format="csr", dtype=np.float32)
    grid = pd.DataFrame({"week": [0] * n, "size": np.arange(1.0, n + 1), "group": ["annual"] * n, "valid": [True] * n,
                         "cik": np.arange(100, 100 + n), "row_self": np.arange(n), "prior_row": np.arange(n)})
    p = tt.placebo_scores(grid, X)
    assert p.notna().all() and (p == 0).all()   # never the firm's own prior filing (that would give 1)


def test_report_counts_months_with_a_value_and_skips_thin_periods(tmp_path, monkeypatch):
    monkeypatch.setattr(tt, "OUT", tmp_path)
    months = pd.period_range("2013-01", "2015-12", freq="M").astype(str)
    late = np.where(months >= "2014-10", 0.01, np.nan)          # a book that starts in October 2014
    s = pd.DataFrame({"word_vw_gross": 0.01, "word_vw_net": np.linspace(0.0, 0.02, len(months)), "word_vw_turnover": 1.0,
                      "enc_vw_gross": late, "enc_vw_net": late, "enc_vw_turnover": late}, index=months)
    s.to_csv(tmp_path / "monthly_long_short.csv")
    tt.report()
    r = pd.read_csv(tmp_path / "reported.csv")
    word = r[r.book == "word_vw"].set_index("period")
    assert word.loc["1996-2014", "months"] == 24 and word.loc["2015-2025", "months"] == 12
    enc = r[r.book == "enc_vw"]
    assert enc.period.tolist() == ["2015-2025"] and enc.months.tolist() == [12]   # 3 of 24 early months: not reported


def test_size_labels_follow_week_and_stock():
    spec_g = importlib.util.spec_from_file_location("sg", ROOT / "scripts" / "28d_text_size_groups.py")
    sg = importlib.util.module_from_spec(spec_g)
    spec_g.loader.exec_module(sg)
    grid = pd.DataFrame({"week": [0, 0, 1, 1], "permno": [1, 2, 1, 3]}, index=[10, 11, 12, 13])
    groups = pd.DataFrame({"week": [0, 0, 1], "permno": [1, 2, 1], "group": ["big", "small", "small"]})
    lab = sg.label_size(grid, groups)
    assert lab.index.tolist() == [10, 11, 12, 13]
    assert lab.iloc[:3].tolist() == ["big", "small", "small"] and pd.isna(lab.iloc[3])   # stock 3 has no group in week 1
    assert set(sg.GROUPS.values()) == {"big", "small"}                                   # the universe excludes micro
