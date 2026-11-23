"""Part 9, follow-up added after the checks were run (design/deviations.md, Part 9, item 9).

The plan's finite-difference checks failed on its finest grid (800 steps). This script repeats them on 1,600 and 3,200 steps,
same method and same limits. `reports/pricing/checks.csv` is not changed. Output: reports/pricing/fd_refinement.csv.
"""
from pathlib import Path
import sys

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from qmb import pricing as pr  # noqa: E402

S, R, SIGMA, BUMP = 100.0, 0.04, 0.20, 1e-3
rows = []
for steps in (800, 1600, 3200):
    worst_price = worst_greek = 0.0
    for T in (0.25, 1.0):
        for K in (90.0, 100.0, 110.0):
            L = pr.fd_half_width(S, K, R, SIGMA, T)
            fd = pr.fd_black_scholes(S, K, R, SIGMA, T, steps, half_width=L)
            up = pr.fd_black_scholes(S, K, R, SIGMA + BUMP, T, steps, half_width=L)["price"]
            down = pr.fd_black_scholes(S, K, R, SIGMA - BUMP, T, steps, half_width=L)["price"]
            worst_price = max(worst_price, abs(fd["price"] - pr.bs_call(S, K, R, SIGMA, T)))
            worst_greek = max(worst_greek, abs(fd["delta"] - pr.bs_delta(S, K, R, SIGMA, T)),
                              abs(fd["gamma"] - pr.bs_gamma(S, K, R, SIGMA, T)),
                              abs((up - down) / (2 * BUMP) - pr.bs_vega(S, K, R, SIGMA, T)))
    rows.append({"steps": steps, "worst_price_error": worst_price, "price_limit": 1e-4, "price_within_limit": worst_price < 1e-4,
                 "worst_greek_error": worst_greek, "greek_limit": 1e-3, "greek_within_limit": worst_greek <= 1e-3})
out = pd.DataFrame(rows)
out.to_csv(ROOT / "reports" / "pricing" / "fd_refinement.csv", index=False)
print(out.to_string(index=False))
