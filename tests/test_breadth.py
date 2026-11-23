"""Part 7, Stage 2 (design/breadth_plan.md): panel, universe, delisting, costs and accounting on synthetic data."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from qmb import breadth as br, engine  # noqa: E402


def test_panel_needs_every_column_and_unique_rows():
    with pytest.raises(ValueError, match="missing"):
        br.validate_panel(pd.DataFrame({"permno": [1]}))
    row = {c: 1 for c in br.DAILY_COLUMNS}
    with pytest.raises(ValueError, match="repeated"):
        br.validate_panel(pd.DataFrame([row, row]))


def test_delisting_returns():
    out = br.total_return([0.1, np.nan, 0.0, np.nan, 0.02], [np.nan, np.nan, np.nan, -0.5, np.nan],
                          [np.nan, 520, 574, 100, 100], [1, 1, 3, 1, 1])
    assert np.allclose(out[[0, 2, 3, 4]], [0.1, -0.55, -0.5, 0.02])
    assert np.isclose(out[1], -0.30)
    assert np.isnan(br.total_return([np.nan], [np.nan], [100], [1])[0])


def test_universe_rules():
    day = pd.DataFrame({"prc": [-50.0, 50, 50, 4, 50, 1, 2, 3], "shrout": [1e3, 1e3, 1e3, 1e5, 1e3, 1, 1, 1],
                        "shrcd": [11, 73, 10, 10, 10, 10, 10, 10], "exchcd": [1, 1, 3, 3, 4, 1, 1, 1]})
    assert br.universe(day).tolist() == [True, False, True, False, False, False, False, False]


def simulated(n=3000, half=0.002, vol=0.015, steps=390, seed=0):
    rng = np.random.default_rng(seed)
    path = np.cumsum(rng.normal(0, vol / np.sqrt(steps), n * steps)).reshape(n, steps)
    trades = np.exp(path) * (1 + half * rng.choice([-1, 1], (n, steps))) * 100
    return pd.Series(trades.max(axis=1)), pd.Series(trades.min(axis=1)), pd.Series(trades[:, -1])


def test_spread_estimators_use_only_the_past():
    high, low, close = simulated(300)
    bid, ask = close * 0.999, close * 1.001
    base = br.spread_estimate(bid, ask, high, low, close)
    range_base = br.abdi_ranaldo(high, low, close)
    h2, l2, c2, b2, a2 = high.copy(), low.copy(), close.copy(), bid.copy(), ask.copy()
    for series, factor in ((h2, 1.5), (l2, 0.5), (c2, 1.2), (b2, 0.7), (a2, 1.4)):
        series.iloc[201:] *= factor
    assert base.iloc[:201].equals(br.spread_estimate(b2, a2, h2, l2, c2).iloc[:201])
    assert range_base.iloc[:201].equals(br.abdi_ranaldo(h2, l2, c2).iloc[:201])


def test_range_estimator_recovers_a_wide_spread():
    half = br.abdi_ranaldo(*simulated(half=0.01)).mean() / 2
    assert abs(half - 0.01) < 0.001


def test_quoted_spread_is_preferred_and_bad_quotes_are_ignored():
    close = pd.Series(np.full(80, 100.0))
    bid, ask = close - 0.05, close + 0.05
    high, low = close * 1.02, close * 0.98
    assert np.isclose(br.spread_estimate(bid, ask, high, low, close).iloc[-1], 0.001)
    crossed = ask.copy()
    crossed.iloc[-1] = 99.0
    assert np.isclose(br.quoted_spread(bid, crossed).iloc[-1], 0.001)
    missing = pd.Series(np.nan, index=close.index)
    assert br.spread_estimate(missing, missing, high, low, close).notna().iloc[-1]


def test_cost_limits():
    assert br.one_way_cost_bps([0.0, 0.01, 1.0, np.nan]).tolist() == [1.0, 50.0, 200.0, 200.0]


def test_siccodes():
    text = """ 1 Agric  Agriculture
          0100-0199 Agricultural production - crops
 2 Food   Food Products
          2000-2009 Food and kindred products
"""
    ranges = br.parse_siccodes(text)
    assert ranges == [(100, 199, 1), (2000, 2009, 2)]
    assert br.assign_industry([150, 2005, 9999], ranges).tolist() == [1, 2, 49]


def test_value_weights_use_lagged_size_and_skip_missing():
    r = pd.DataFrame({1: [0.1], 2: [0.2], 3: [np.nan]})
    w = pd.DataFrame({1: [3.0], 2: [1.0], 3: [100.0]})
    out = br.value_weighted(r, w, pd.Series({1: 7, 2: 7, 3: 7}))
    assert np.isclose(out.loc[0, 7], 0.125)


def test_accounting_matches_the_part_1_engine():
    rng = np.random.default_rng(1)
    weeks = pd.RangeIndex(30, name="week")
    names = list(range(25))
    returns = pd.DataFrame(rng.normal(0, 0.02, (30, 25)), index=weeks, columns=names)
    score = pd.DataFrame(rng.normal(size=(30, 25)), index=weeks, columns=names)
    targets = {w: br.long_short_targets(score.loc[w]) for w in weeks}
    flat = pd.DataFrame(5.0, index=weeks, columns=names)
    ours = br.account(targets, returns, flat)
    pred = score.stack().rename_axis(["week", "asset"])
    ret = returns.stack().rename_axis(["week", "asset"])
    theirs = engine.portfolio(pred, ret)
    assert np.allclose(ours["gross"], theirs["ret_gross"], atol=1e-14)
    assert np.allclose(ours["turnover"], theirs["turnover"], atol=1e-12)
    assert np.allclose(ours["net"], engine.net_returns(theirs, 5.0), atol=1e-12)


def test_accounting_charges_each_stock_its_own_cost():
    weeks = pd.Index([0], name="week")
    returns = pd.DataFrame({1: [0.0], 2: [0.0]}, index=weeks)
    costs = pd.DataFrame({1: [10.0], 2: [100.0]}, index=weeks)
    out = br.account({0: pd.Series({1: 1.0, 2: -1.0})}, returns, costs)
    assert np.isclose(out.loc[0, "cost"], 0.011)


def test_a_stock_that_disappears_is_closed_at_the_cap():
    weeks = pd.Index([0, 1], name="week")
    returns = pd.DataFrame({1: [0.0, 0.0], 2: [0.0, np.nan], 3: [0.0, 0.0]}, index=weeks)
    costs = pd.DataFrame({1: [0.0, 0.0], 2: [0.0, np.nan], 3: [0.0, 0.0]}, index=weeks)
    targets = {0: pd.Series({1: 1.0, 2: -1.0}), 1: pd.Series({1: 1.0, 3: -1.0})}
    out = br.account(targets, returns, costs)
    assert np.isclose(out.loc[1, "cost"], 0.02)


def test_accounting_availability_and_links():
    out = br.available_from(["2020-02-10", None], ["2019-12-31", "2019-12-31"])
    assert out.tolist() == [pd.Timestamp("2020-02-11"), pd.Timestamp("2020-06-30")]
    accounts = pd.DataFrame({"gvkey": [1, 1, 1], "datadate": ["2000-12-31", "2005-12-31", "2010-12-31"]})
    links = pd.DataFrame({"gvkey": [1, 1], "permno": [10, 20], "linktype": ["LC", "NR"], "linkprim": ["P", "P"],
                          "linkdt": ["2001-01-01", "2000-01-01"], "linkenddt": ["2006-01-01", None]})
    merged = br.link_compustat(accounts, links)
    assert merged["datadate"].tolist() == ["2005-12-31"] and merged["permno"].tolist() == [10]
