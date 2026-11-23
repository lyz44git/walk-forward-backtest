"""Part 7, Stage 1 (design/breadth_plan.md): eligibility, random portfolios, slope and weights on synthetic data."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from qmb import breadth_factors as bf  # noqa: E402


def panel(n_months=240, names=("A", "B"), start="2000-01"):
    index = pd.period_range(start, periods=n_months, freq="M")
    rng = np.random.default_rng(0)
    return pd.DataFrame(rng.normal(0.5, 3, (n_months, len(names))), index=index, columns=list(names))


def test_a_predictor_enters_the_january_after_publication():
    r = panel()
    out = bf.eligibility(r, pd.Series({"A": 2010, "B": 2005}))
    assert not out.loc["2010-12", "A"] and out.loc["2011-01", "A"]
    assert not out.loc["2005-12", "B"] and out.loc["2006-01", "B"]


def test_a_predictor_needs_sixty_earlier_months():
    r = panel()
    r.loc[:"2003-12", "B"] = np.nan                       # 24 months of history at January 2006
    out = bf.eligibility(r, pd.Series({"A": 2005, "B": 2005}))
    assert out["A"].any() and not out["B"].any()


def test_a_predictor_with_no_return_is_not_held():
    r = panel()
    r.loc["2012-03", "A"] = np.nan
    assert not bf.eligibility(r, pd.Series({"A": 2005, "B": 2005})).loc["2012-03", "A"]


def test_random_portfolio_holds_k_and_skips_ineligible():
    r = np.arange(1.0, 13.0).reshape(3, 4)
    e = np.array([[1, 1, 1, 1], [1, 0, 1, 1], [0, 0, 0, 1]], dtype=bool)
    out = bf.random_portfolios(r, e, 2, 50, seed=1)
    assert np.isclose(out[2], 12).all()
    full = bf.random_portfolios(r, e, 4, 1, seed=0)
    assert np.allclose(full[:, 0], [r[0].mean(), r[1][e[1]].mean(), 12])


def test_slope_is_one_half_for_independent_bets_and_zero_for_one_bet():
    rng = np.random.default_rng(0)
    x = rng.normal(0.2, 1, (6000, 64))
    ks = (1, 2, 4, 8, 16, 32)
    independent = [bf.annual_sharpe(x[:, :k].mean(axis=1)) for k in ks]
    assert abs(bf.log_slope(ks, independent) - 0.5) < 0.08
    common = x[:, :1] + 0.0 * x
    assert abs(bf.log_slope(ks, [bf.annual_sharpe(common[:, :k].mean(axis=1)) for k in ks])) < 1e-8
    assert np.isnan(bf.log_slope((1, 2), [0.5, -0.1]))


def test_tangency_matches_the_closed_form_when_interior():
    mu, cov = np.array([0.5, 0.4, 0.3]), np.diag([1.0, 2.0, 3.0])
    exact = np.linalg.solve(cov, mu)
    assert np.allclose(bf.tangency_long_only(mu, cov), exact / exact.sum(), atol=1e-5)
    w = bf.tangency_long_only(np.array([1.0, -1.0]), np.eye(2))
    assert np.allclose(w, [1, 0], atol=1e-5) and bf.tangency_long_only(np.array([-1.0, -2.0]), np.eye(2)) is None


def test_estimation_window_uses_only_the_past():
    r = np.ones((100, 3))
    r[:30, 1] = np.nan
    r[80, 2] = np.nan
    kept, begin = bf.estimation_window(r, 90, np.array([True, True, True]))
    assert kept.tolist() == [0, 1] and begin == 30
    changed = r.copy()
    changed[90:, :] = np.nan
    assert bf.estimation_window(changed, 90, np.array([True, True, True]))[1] == begin


def test_decay_table_splits_at_publication():
    r = panel(names=("A",))
    r.loc[:"2009-12", "A"] = 2.0
    r.loc["2010-01":, "A"] = 1.0
    row = bf.decay_table(r, pd.Series({"A": 2009})).iloc[0]
    assert row.mean_before == 2 and row.mean_after == 1 and row.months_before == 120


def test_part_7_numbers_quoted_in_the_readme():
    out = ROOT / "reports" / "breadth"
    slope = pd.read_csv(out / "s1_slope.csv").iloc[0]
    assert np.isclose(slope.slope, 0.36, atol=5e-3) and np.isclose(slope.ci_low, 0.29, atol=5e-3) and np.isclose(slope.ci_high, 0.42, atol=5e-3)
    assert slope.reading == "below 0.5" and slope.months == 300
    weights = pd.read_csv(out / "s2_weights.csv").iloc[0]
    assert np.isclose(weights.learned_sharpe, 2.51, atol=5e-3) and np.isclose(weights.equal_weight_sharpe, 1.02, atol=5e-3)
    assert np.isclose(weights.ci_low, 1.07, atol=5e-3) and np.isclose(weights.ci_high, 2.04, atol=5e-3)
    decay = pd.read_csv(out / "s3_decay.csv").iloc[0]
    assert decay.predictors == 162 and np.isclose(decay.ratio_of_averages, 0.50, atol=5e-3)
    audit = pd.read_csv(out / "s2_audit.csv").set_index("item")["value"]
    assert np.isclose(audit["learned_sharpe_weights_12_months_older"], 2.31, atol=5e-3)
    assert np.isclose(audit["value_weighted_only_learned_sharpe"], 0.69, atol=5e-3)
    assert np.isclose(audit["value_weighted_only_equal_weight_sharpe"], 0.44, atol=5e-3)
