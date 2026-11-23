"""Synthetic checks of the Stage 3 trading rule: ranks, the four-week signal, the band, flips and the trade log."""
import numpy as np
import pandas as pd

from qmb import breadth, breadth_stage3 as s3


def _series(rows):
    index = pd.MultiIndex.from_tuples([(w, a) for w, a, _ in rows], names=["week", "asset"])
    return pd.Series([v for _, _, v in rows], index=index, dtype=float)


def _week(week, values):
    return [(week, asset, value) for asset, value in values.items()]


def test_percentile_ranks_break_ties_by_asset_and_drop_missing():
    out = s3.percentile_ranks(_series(_week(0, {3: 1.0, 1: 1.0, 2: 0.0, 4: np.nan})))
    assert np.allclose(out.loc[0].sort_index().to_numpy(), [0.5, 1 / 6, 5 / 6])


def test_four_week_signal_needs_consecutive_weeks_and_a_gap_restarts():
    rows = [(w, 1, 0.1 * (w + 1)) for w in range(5)] + [(w, 2, 0.5) for w in (0, 1, 2, 4, 5, 6, 7)]
    out = s3.smoothed_signal(_series(rows), 4)
    assert np.isclose(out.loc[(3, 1)], 0.25) and np.isclose(out.loc[(4, 1)], 0.35)
    assert (2, 1) not in out.index
    assert (4, 2) not in out.index and (6, 2) not in out.index and (7, 2) in out.index


def test_stock_enters_at_buy_and_leaves_only_past_hold():
    ten = lambda top: {a: (100.0 if a == top else float(a)) for a in range(1, 11)}
    weeks = [*_week(0, ten(5)), *_week(1, {**ten(10), 5: 6.5}), *_week(2, {**ten(10), 5: 4.5})]
    out = s3.band_targets(_series(weeks), 0.1, 0.5, [0, 1, 2])
    assert 5 in out[0][out[0] > 0].index
    assert 5 in out[1][out[1] > 0].index and 10 in out[1][out[1] > 0].index
    assert 5 not in out[2][out[2] > 0].index


def test_a_held_stock_without_a_signal_is_sold():
    first = _week(0, {a: float(a) for a in range(1, 11)})
    second = _week(1, {a: float(a) for a in range(1, 10)})
    out = s3.band_targets(_series(first + second), 0.1, 0.5, [0, 1])
    assert 10 in out[0].index and 10 not in out[1].index


def test_narrow_band_equals_the_stage_2_quantile_book():
    rng = np.random.default_rng(0)
    rows = [(w, a, float(rng.normal())) for w in range(4) for a in range(1, 38)]
    score = _series(rows)
    out = s3.band_targets(s3.percentile_ranks(score), 0.2, 0.2, range(4))
    for w in range(4):
        expected = breadth.long_short_targets(score.loc[w])
        assert out[w].sort_index().equals(expected.sort_index()) or np.allclose(
            out[w].sort_index().to_numpy(), expected.sort_index().to_numpy())
        assert set(out[w].index) == set(expected.index)


def test_a_flip_is_charged_on_twice_the_weight():
    targets = {0: pd.Series({1: 1.0, 2: -1.0}), 1: pd.Series({1: -1.0, 2: 1.0})}
    returns = pd.DataFrame(0.0, index=[0, 1], columns=[1, 2])
    costs = pd.DataFrame(10.0, index=[0, 1], columns=[1, 2])
    book = breadth.account(targets, returns, costs)
    assert np.isclose(book.loc[1, "turnover"], 4.0) and np.isclose(book.loc[1, "cost"], 4.0 * 10 / 1e4)
    log = s3.classify_trades(s3.trade_log(targets, returns, costs))
    flips = log[log.week == 1]
    assert flips["enter_exit"].all() and np.isclose(flips["traded_long"].sum(), 2.0) and np.isclose(flips["traded_short"].sum(), 2.0)


def test_trade_log_matches_the_accounting():
    rng = np.random.default_rng(1)
    assets = list(range(1, 41))
    score = _series([(w, a, float(rng.normal())) for w in range(12) for a in assets])
    signal = s3.smoothed_signal(s3.percentile_ranks(score), 4)
    targets = s3.band_targets(signal, 0.1, 0.5, range(12))
    returns = pd.DataFrame(rng.normal(0, 0.03, (12, 40)), index=range(12), columns=assets)
    costs = pd.DataFrame(rng.uniform(1, 50, (12, 40)), index=range(12), columns=assets)
    book = breadth.account(targets, returns, costs)
    log = s3.classify_trades(s3.trade_log(targets, returns, costs))
    by_week = log.groupby("week")["traded"].sum().reindex(book.index, fill_value=0.0)
    charged = (log["traded"] * log["cost_bps"] / 1e4).groupby(log["week"]).sum().reindex(book.index, fill_value=0.0)
    assert np.allclose(by_week, book["turnover"], atol=1e-12) and np.allclose(charged, book["cost"], atol=1e-12)
    assert np.allclose(log["traded_long"] + log["traded_short"], log["traded"], atol=1e-12)


def test_break_even_and_reading():
    g, c, b = pd.Series([0.03, 0.01]), pd.Series([0.01, 0.01]), pd.Series([0.0, 0.0])
    assert np.isclose(s3.break_even_multiple(g, c, b), 2.0)
    assert (s3.reading(0.1, 0.2), s3.reading(-0.2, -0.1), s3.reading(-0.1, 0.1)) == ("positive", "negative", "includes zero")
