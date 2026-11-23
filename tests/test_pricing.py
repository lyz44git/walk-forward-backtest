"""Part 9 (design/pricing_hedging_plan.md): pricing and hedging code against known results."""
from pathlib import Path
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from qmb import pricing as pr  # noqa: E402


def test_closed_form_known_value_and_parity():
    assert np.isclose(pr.bs_call(100, 100, 0.05, 0.2, 1), 10.450584, atol=1e-5)
    call, put = pr.bs_call(100, 110, 0.04, 0.2, 1), pr.bs_put(100, 110, 0.04, 0.2, 1)
    assert np.isclose(call - put, 100 - 110 * np.exp(-0.04))


def test_closed_form_greeks_match_numerical_derivatives():
    h = 1e-3
    price = lambda s=100, v=0.2: pr.bs_call(s, 95, 0.04, v, 0.5)  # noqa: E731
    assert np.isclose(pr.bs_delta(100, 95, 0.04, 0.2, 0.5), (price(100 + h) - price(100 - h)) / (2 * h), atol=1e-6)
    assert np.isclose(pr.bs_gamma(100, 95, 0.04, 0.2, 0.5), (price(100 + h) - 2 * price() + price(100 - h)) / h ** 2, atol=1e-4)
    assert np.isclose(pr.bs_vega(100, 95, 0.04, 0.2, 0.5), (price(v=0.2 + h) - price(v=0.2 - h)) / (2 * h), atol=1e-4)


def test_implied_vol_round_trip():
    assert np.isclose(pr.implied_vol(pr.bs_call(100, 110, 0.04, 0.31, 0.25), 100, 110, 0.04, 0.25), 0.31, atol=1e-8)


def test_monte_carlo_agrees_with_closed_form():
    out = pr.mc_black_scholes(100, 100, 0.04, 0.2, 1, paths=200_000)
    for name, exact in (("price", pr.bs_call), ("delta", pr.bs_delta), ("vega", pr.bs_vega), ("gamma", pr.bs_gamma)):
        value, se = out[name]
        assert abs(value - exact(100, 100, 0.04, 0.2, 1)) < 5 * se


def test_finite_differences_converge_at_second_order():
    exact = pr.bs_call(100, 100, 0.04, 0.2, 1)
    errors = [abs(pr.fd_black_scholes(100, 100, 0.04, 0.2, 1, n)["price"] - exact) for n in (100, 200, 400)]
    assert errors[1] < errors[0] / 3 and errors[2] < errors[1] / 3
    with pytest.raises(ValueError):
        pr.fd_black_scholes(100, 100, 0.04, 0.2, 1, 101)


def test_heston_collapses_to_black_scholes():
    p = pr.Heston(xi=1e-7)              # the gap to Black-Scholes is first order in xi
    for strike in (90, 100, 110):
        assert abs(pr.heston_call(100, strike, 0.04, 1, p) - pr.bs_call(100, strike, 0.04, 0.2, 1)) < 1e-6


def test_heston_put_call_consistency_and_skew():
    p = pr.Heston()
    vols = [pr.implied_vol(pr.heston_call(100, k, 0.04, 1, p), 100, k, 0.04, 1) for k in (90, 100, 110)]
    assert vols[0] > vols[1] > vols[2]                     # negative correlation gives a downward skew
    assert abs(pr.heston_call(100, 1e-3, 0.04, 1, p) - (100 - 1e-3 * np.exp(-0.04))) < 1e-5


def test_qe_scheme_moments():
    p = pr.Heston()
    rng = np.random.default_rng(0)
    v = np.full(400_000, p.v0 * 2)
    v1 = pr.qe_step(v, 0.1, p, rng)
    e = np.exp(-p.kappa * 0.1)
    assert (v1 >= 0).all() and abs(v1.mean() - (p.theta + (v[0] - p.theta) * e)) < 2e-4


def test_heston_terminal_is_a_martingale_after_discounting():
    ends = pr.mc_heston_terminal(100, 0.04, 1, pr.Heston(), paths=200_000)
    assert abs(ends.mean() * np.exp(-0.04) - 100) < 4 * ends.std() / np.sqrt(len(ends)) + 0.02


def test_hedge_error_is_centered_and_shrinks():
    coarse = pr.simulate_hedge(100, 100, 0.04, 0.2, 0.25, 13, paths=40_000)
    fine = pr.simulate_hedge(100, 100, 0.04, 0.2, 0.25, 104, paths=40_000)
    assert abs(coarse["error"].mean()) < 0.03 and fine["error"].std() < coarse["error"].std() / 2.5


def test_one_rebalance_accounting():
    out = pr.simulate_hedge(100, 100, 0.0, 0.2, 0.25, 1, paths=1000)
    assert (out["between_traded"] == 0).all()
    assert np.allclose(out["start_traded"], pr.bs_delta(100, 100, 0.0, 0.2, 0.25) * 100)


def test_costs_scale_with_rate_and_leland_is_monotone():
    assert pr.leland_number(2e-4, 0.2, 0.25, 63) == pytest.approx(2 * pr.leland_number(1e-4, 0.2, 0.25, 63))
    assert pr.leland_cost(100, 100, 0.04, 0.2, 0.25, 1e-4, 126) > pr.leland_cost(100, 100, 0.04, 0.2, 0.25, 1e-4, 63) > 0


def test_part_9_numbers_quoted_in_the_readme():
    import pandas as pd
    out = ROOT / "reports" / "pricing"
    checks = pd.read_csv(out / "checks.csv")
    assert len(checks) == 10 and int(checks["passed"].sum()) == 8
    failed = checks.loc[~checks["passed"], "worst_value"].to_numpy()
    assert np.isclose(failed[0], 2.27e-4, atol=1e-6) and np.isclose(failed[1], 1.105e-3, atol=1e-5)
    fine = pd.read_csv(out / "fd_refinement.csv").set_index("steps")
    assert not fine.loc[800, "price_within_limit"] and not fine.loc[800, "greek_within_limit"]
    assert fine.loc[1600, "price_within_limit"] and fine.loc[1600, "greek_within_limit"]
    assert np.isclose(fine.loc[1600, "worst_price_error"], 5.7e-5, atol=1e-6) and np.isclose(fine.loc[1600, "worst_greek_error"], 2.6e-4, atol=5e-6)
    hedge = pd.read_csv(out / "hedge_discrete.csv").set_index("rebalances")
    assert np.isclose(hedge.loc[13, "sd_share_of_premium"], 0.206, atol=5e-4)
    assert np.isclose(hedge.loc[504, "sd_share_of_premium"], 0.034, atol=5e-4)
    wrong = pd.read_csv(out / "hedge_wrong_model.csv").set_index("rebalances")
    assert np.isclose(wrong.loc[13, "heston_error_sd"], 1.37, atol=5e-3) and np.isclose(wrong.loc[504, "heston_error_sd"], 1.00, atol=5e-3)
    premium = pd.read_csv(out / "variance_premium.csv").set_index("period").loc["all"]
    assert premium.months == 405 and np.isclose(premium["mean"], 96.7, atol=0.05)
    assert np.isclose(premium.ci_low, 44.5, atol=0.05) and np.isclose(premium.ci_high, 143.7, atol=0.05)
