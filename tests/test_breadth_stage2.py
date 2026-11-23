"""Synthetic checks of the Stage 2 panel: delisting placement, weekly returns, size groups and accounting dates."""
import numpy as np
import pandas as pd

from qmb import breadth_stage2 as s2


def _panel():
    dates = pd.to_datetime(["2020-01-06", "2020-01-07", "2020-01-08"])
    return pd.DataFrame({"permno": [1, 1, 1, 2, 2], "date": [*dates, *dates[:2]], "ret": [0.0, 0.1, 0.0, 0.0, 0.1],
                         "exchcd": [1, 1, 1, 3, 3]})


def _events(delret):
    return pd.DataFrame({"permno": [2], "delistingdt": pd.to_datetime(["2020-01-08"]), "delret": [delret],
                         "dlstcd": [np.nan], "mapped": [500], "code": [500.0]})


def test_delisting_goes_on_last_row_on_or_before_its_date():
    out, info = s2.attach_delisting(_panel(), _events(-0.5))
    assert info["placed"] == 1 and info["on_same_day"] == 0
    assert np.isclose(out["tret"].iloc[4], 1.1 * 0.5 - 1.0)
    assert np.isclose(out["tret"].iloc[1], 0.1)


def test_missing_performance_return_uses_the_exchange_rule():
    out, info = s2.attach_delisting(_panel(), _events(np.nan))
    assert info["performance_return_missing_filled"] == 1
    assert np.isclose(out["tret"].iloc[4], 1.1 * 0.45 - 1.0)        # NASDAQ, -55%


def test_weekly_return_keeps_a_delisting_inside_the_week():
    days = pd.date_range("2020-01-06", periods=5, freq="B")
    r = pd.DataFrame({7: [0.0, 0.0, 0.1, -0.5, np.nan], 8: [0.0, np.nan, 0.1, 0.0, 0.0]}, index=days)
    live, carried = s2.total_return_index(r)
    assert np.isnan(live[7].iloc[4]) and np.isclose(carried[7].iloc[4], 0.55)
    assert np.isclose(live[8].iloc[1], 1.0)                         # a gap inside a stock's life counts as zero
    sched = pd.DataFrame({"signal": [days[0]], "entry": [days[1]], "exit": [days[4]]})
    assert np.isclose(s2.weekly_returns(live, carried, sched).loc[0, 7], 1.1 * 0.5 - 1.0)


def test_a_stock_gone_before_entry_has_no_weekly_return():
    days = pd.date_range("2020-01-06", periods=4, freq="B")
    live, carried = s2.total_return_index(pd.DataFrame({7: [0.0, np.nan, np.nan, np.nan], 8: [0.0] * 4}, index=days))
    sched = pd.DataFrame({"signal": [days[0]], "entry": [days[1]], "exit": [days[3]]})
    assert np.isnan(s2.weekly_returns(live, carried, sched).loc[0, 7])


def test_size_groups_use_nyse_breakpoints_and_the_price_screen():
    date = pd.Timestamp("2020-01-10")
    day = pd.DataFrame({"permno": range(1, 13), "date": date, "prc": [10.0] * 11 + [1.0],
                        "shrout": [*range(100, 1100, 100), 50, 100000], "shrcd": 11, "exchcd": [1] * 10 + [3, 3]})
    sched = pd.DataFrame({"signal": [date], "entry": [date], "exit": [date]})
    out = s2.signal_groups(day, sched).set_index("permno")
    assert 12 not in out.index                                      # below $5
    assert out.loc[11, "group"] == "micro" and out.loc[1, "group"] == "micro"
    assert out.loc[5, "group"] == "small" and out.loc[10, "group"] == "big"


def test_accounting_rank_is_point_in_time_and_missing_is_middle():
    sched = pd.DataFrame({"signal": pd.to_datetime(["2020-03-06", "2020-06-05"])})
    index = pd.MultiIndex.from_product([[0, 1], [1, 2]], names=["week", "asset"])
    members = pd.DataFrame({"week": [0, 0, 1, 1], "permno": [1, 2, 1, 2], "size": [1000.0] * 4})
    accounts = pd.DataFrame({"permno": [1, 2], "datadate": pd.to_datetime(["2019-12-31"] * 2),
                             "available": pd.to_datetime(["2020-04-01", "2020-04-01"]), "be": [1.0, 2.0],
                             "ib": [1.0, 2.0], "gp": [1.0, 2.0], "op": [1.0, 2.0], "ag": [1.0, 2.0],
                             "accruals": [1.0, 2.0], "nsi": [1.0, 2.0]})
    out = s2.accounting_features(index, members, sched, accounts)
    assert (out.loc[0] == 0).all().all()                            # not yet reported at the first signal
    assert out.loc[(1, 2), "bm"] > out.loc[(1, 1), "bm"]
