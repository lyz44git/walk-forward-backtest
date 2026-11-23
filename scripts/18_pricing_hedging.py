"""Part 9, sections A and B (design/pricing_hedging_plan.md): pricing checks and discrete hedging. No market data.

Outputs (reports/pricing/):
  bs_prices.csv       closed form, Monte Carlo and finite differences for the six contracts
  bs_convergence.csv  finite-difference error and observed order by grid
  bs_greeks.csv       delta, gamma and vega by method
  heston.csv          characteristic-function and Monte Carlo prices, implied volatilities
  hedge_discrete.csv  hedging error by number of rebalances, against the formula
  hedge_costs.csv     costs and error after costs in the two cost scenarios, against Leland (1985)
  hedge_wrong_model.csv  the Black-Scholes hedge under Heston prices
  checks.csv          every check fixed in the plan, passed or failed
"""
from pathlib import Path
import os
import sys

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_name] = "1"

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from qmb import pricing as pr  # noqa: E402

OUT = ROOT / "reports" / "pricing"
S, R, SIGMA = 100.0, 0.04, 0.20
STRIKES, MATURITIES = (90.0, 100.0, 110.0), (0.25, 1.0)
GRIDS = (100, 200, 400, 800)
VEGA_BUMP = 1e-3
HEDGE_K, HEDGE_T = 100.0, 0.25
REBALANCES = (13, 26, 63, 126, 252, 504)
COSTS = {"measured_0.6bp": 0.6e-4, "assumed_5bp": 5e-4}
EXACT = {"delta": pr.bs_delta, "gamma": pr.bs_gamma, "vega": pr.bs_vega}


def check(rows, name, value, limit, passed):
    rows.append({"check": name, "worst_value": float(value), "limit": limit, "passed": bool(passed)})


def part_a(checks):
    prices, convergence, greeks = [], [], []
    for T in MATURITIES:
        for K in STRIKES:
            exact = float(pr.bs_call(S, K, R, SIGMA, T))
            mc = pr.mc_black_scholes(S, K, R, SIGMA, T)
            L = pr.fd_half_width(S, K, R, SIGMA, T)
            fd = {n: pr.fd_black_scholes(S, K, R, SIGMA, T, n, half_width=L) for n in GRIDS}
            errors = {n: abs(v["price"] - exact) for n, v in fd.items()}
            for a, b in zip(GRIDS[:-1], GRIDS[1:]):
                convergence.append({"K": K, "T": T, "coarse": a, "fine": b, "coarse_error": errors[a], "fine_error": errors[b],
                                    "order": float(np.log2(errors[a] / errors[b]))})
            prices.append({"K": K, "T": T, "closed_form": exact, "mc": mc["price"][0], "mc_se": mc["price"][1],
                           "mc_z": (mc["price"][0] - exact) / mc["price"][1], "fd_800": fd[800]["price"], "fd_error_800": errors[800]})
            up = pr.fd_black_scholes(S, K, R, SIGMA + VEGA_BUMP, T, 800, half_width=L)["price"]
            down = pr.fd_black_scholes(S, K, R, SIGMA - VEGA_BUMP, T, 800, half_width=L)["price"]
            fd_greek = {"delta": fd[800]["delta"], "gamma": fd[800]["gamma"], "vega": (up - down) / (2 * VEGA_BUMP)}
            for name, formula in EXACT.items():
                reference = float(formula(S, K, R, SIGMA, T))
                value, se = mc[name]
                greeks.append({"K": K, "T": T, "greek": name, "closed_form": reference, "fd": fd_greek[name],
                               "fd_error": abs(fd_greek[name] - reference), "mc": value, "mc_se": se, "mc_z": (value - reference) / se})
    prices, convergence, greeks = pd.DataFrame(prices), pd.DataFrame(convergence), pd.DataFrame(greeks)
    prices.to_csv(OUT / "bs_prices.csv", index=False)
    convergence.to_csv(OUT / "bs_convergence.csv", index=False)
    greeks.to_csv(OUT / "bs_greeks.csv", index=False)
    z = prices["mc_z"].abs().max()
    check(checks, "A. Black-Scholes price: Monte Carlo within 4 se", z, 4, z <= 4)
    check(checks, "A. Black-Scholes price: finite-difference error at 800 steps", prices["fd_error_800"].max(), 1e-4,
          prices["fd_error_800"].max() < 1e-4)
    check(checks, "A. Black-Scholes price: lowest observed order between grids", convergence["order"].min(), 1.8,
          convergence["order"].min() >= 1.8)
    check(checks, "A. Greeks: largest finite-difference error", greeks["fd_error"].max(), 1e-3, greeks["fd_error"].max() <= 1e-3)
    z = greeks["mc_z"].abs().max()
    check(checks, "A. Greeks: Monte Carlo within 4 se", z, 4, z <= 4)

    p, rows = pr.Heston(), []
    small = pr.Heston(xi=1e-7)
    collapse = max(abs(pr.heston_call(S, K, R, T, small) - pr.bs_call(S, K, R, SIGMA, T)) for T in MATURITIES for K in STRIKES)
    check(checks, "A. Heston: characteristic function collapses to Black-Scholes", collapse, 1e-6, collapse <= 1e-6)
    for T in MATURITIES:
        ends = pr.mc_heston_terminal(S, R, T, p)
        for K in STRIKES:
            reference = pr.heston_call(S, K, R, T, p)
            payoff = np.exp(-R * T) * np.maximum(ends - K, 0.0)
            value, se = float(payoff.mean()), float(payoff.std(ddof=1) / np.sqrt(len(payoff)))
            rows.append({"K": K, "T": T, "characteristic_function": reference, "mc": value, "mc_se": se, "mc_z": (value - reference) / se,
                         "implied_vol": pr.implied_vol(reference, S, K, R, T)})
    rows = pd.DataFrame(rows)
    rows.to_csv(OUT / "heston.csv", index=False)
    z = rows["mc_z"].abs().max()
    check(checks, "A. Heston: Monte Carlo within 4 se", z, 4, z <= 4)


def part_b(checks):
    discrete, costs, wrong = [], [], []
    heston = pr.Heston()
    for N in REBALANCES:
        run = pr.simulate_hedge(S, HEDGE_K, R, SIGMA, HEDGE_T, N)
        sd = float(run["error"].std(ddof=1))
        discrete.append({"rebalances": N, "error_mean": float(run["error"].mean()), "error_sd": sd,
                         "formula_sd": pr.discrete_hedge_sd(S, HEDGE_K, R, SIGMA, HEDGE_T, N),
                         "sd_share_of_premium": sd / run["premium"]})
        all_traded = run["start_traded"] + run["between_traded"] + run["end_traded"]
        for label, k in COSTS.items():
            between = float(k * run["between_traded"].mean())
            leland = pr.leland_cost(S, HEDGE_K, R, SIGMA, HEDGE_T, k, N)
            number = pr.leland_number(k, SIGMA, HEDGE_T, N)
            net = run["error"] - k * all_traded
            costs.append({"scenario": label, "cost_bps": k * 1e4, "rebalances": N, "mean_cost_between": between,
                          "mean_cost_all_trades": float(k * all_traded.mean()), "leland_cost": leland, "leland_number": number,
                          "gap_to_leland": abs(between - leland) / leland, "cost_share_of_premium": float(k * all_traded.mean()) / run["premium"],
                          "net_error_sd": float(net.std(ddof=1)), "net_sd_share_of_premium": float(net.std(ddof=1)) / run["premium"]})
        other = pr.simulate_hedge(S, HEDGE_K, R, SIGMA, HEDGE_T, N, heston=heston, max_dt=HEDGE_T / 504)
        wrong.append({"rebalances": N, "bs_error_mean": float(run["error"].mean()), "bs_error_sd": sd,
                      "heston_error_mean": float(other["error"].mean()), "heston_error_sd": float(other["error"].std(ddof=1))})
    discrete, costs = pd.DataFrame(discrete), pd.DataFrame(costs)
    discrete.to_csv(OUT / "hedge_discrete.csv", index=False)
    costs.to_csv(OUT / "hedge_costs.csv", index=False)
    pd.DataFrame(wrong).to_csv(OUT / "hedge_wrong_model.csv", index=False)
    slope = float(np.polyfit(np.log(discrete["rebalances"]), np.log(discrete["error_sd"]), 1)[0])
    check(checks, "B1. Slope of log hedge-error sd on log rebalances", slope, "-0.55 to -0.45", -0.55 <= slope <= -0.45)
    row = discrete[discrete["rebalances"] == 63].iloc[0]
    gap = abs(row["error_sd"] / row["formula_sd"] - 1)
    check(checks, "B1. Level at 63 rebalances against the formula", gap, 0.10, gap <= 0.10)
    eligible = costs[costs["leland_number"] < 1]
    check(checks, "B2. Mean rebalancing cost against Leland, where his number is below one", eligible["gap_to_leland"].max(), 0.15,
          eligible["gap_to_leland"].max() <= 0.15)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    checks = []
    part_a(checks)
    part_b(checks)
    frame = pd.DataFrame(checks)
    frame.to_csv(OUT / "checks.csv", index=False)
    pd.set_option("display.width", 200, "display.max_colwidth", 80)
    print(frame.to_string(index=False))


if __name__ == "__main__":
    main()
