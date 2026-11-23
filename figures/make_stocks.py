"""Figure at the top of the README: individual stocks, what trading costs take and what the tests can tell (Part 7).

Usage: python figures/make_stocks.py   (writes figures/stocks.png)
Inputs: reports/breadth/stage3_books.csv, reports/breadth/stage3_tests.csv (scripts/25_breadth_stage3.py)
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
INK, AXIS, GREY = "#111111", "#333333", "#6e6e6e"
GROSS, COST = "#0072B2", "#D55E00"


def main():
    plt.rcParams.update({
        "font.family": ["Arial", "Helvetica Neue", "DejaVu Sans"], "font.size": 7, "axes.labelsize": 7,
        "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "text.color": INK, "axes.labelcolor": INK,
        "axes.edgecolor": AXIS, "xtick.color": AXIS, "ytick.color": AXIS, "axes.linewidth": 0.5,
        "xtick.major.width": 0.5, "ytick.major.width": 0.5, "xtick.major.size": 2.2, "ytick.major.size": 2.2,
        "axes.spines.top": False, "axes.spines.right": False, "figure.facecolor": "white",
        "savefig.facecolor": "white"})
    books = pd.read_csv(ROOT / "reports" / "breadth" / "stage3_books.csv")
    books = books[books.arm.isin(["ridge", "lgbm"])].groupby(["period", "rule"])[
        ["gross_bps_week", "spread_bps_week", "net_bps_week"]].mean()
    tests = pd.read_csv(ROOT / "reports" / "breadth" / "stage3_tests.csv")

    fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 3.0), gridspec_kw={"wspace": 0.38, "width_ratios": [1.25, 1]})

    cells = [("1975-2000", "20/20 weekly", "weekly\n20/20"), ("1975-2000", "primary", "slow\n10/50"),
             ("2001-2025", "20/20 weekly", "weekly\n20/20"), ("2001-2025", "primary", "slow\n10/50")]
    x = np.array([0.0, 1.0, 2.6, 3.6])
    for xi, (period, rule, _) in zip(x, cells):
        row = books.loc[(period, rule)]
        a.bar(xi - 0.2, row.gross_bps_week, 0.36, color=GROSS, lw=0)
        a.bar(xi + 0.2, row.spread_bps_week, 0.36, color=COST, lw=0)
        a.text(xi - 0.2, row.gross_bps_week + 1.5, f"{row.gross_bps_week:.0f}", ha="center", va="bottom", fontsize=6.3)
        a.text(xi + 0.2, row.spread_bps_week + 1.5, f"{row.spread_bps_week:.0f}", ha="center", va="bottom", fontsize=6.3)
        a.text(xi, -19, f"net {row.net_bps_week:+.0f}", ha="center", va="top", fontsize=6.3, color=GREY)
    a.set_xticks(x); a.set_xticklabels([c[2] for c in cells])
    a.tick_params(axis="x", length=0)
    a.text(0.5, 100, "1975–2000", ha="center", fontsize=6.8); a.text(3.1, 100, "2001–2025", ha="center", fontsize=6.8)
    a.set_ylim(0, 105); a.set_xlim(-0.6, 4.2)
    a.set_ylabel("Basis points per week")
    a.text(0.62, 78, "return before costs", color=GROSS, fontsize=6.5, ha="left")
    a.text(0.62, 71, "spread cost", color=COST, fontsize=6.5, ha="left")
    a.text(-0.13, 1.07, "a", transform=a.transAxes, fontsize=8, fontweight="bold", va="baseline")
    a.text(-0.07, 1.07, "Trading slowly saves the cost and gives up the return", transform=a.transAxes, fontsize=7.5, va="baseline")

    labels = ["Slow rule minus\nweekly rebalancing", "Slow rule,\nnet Sharpe ratio", "Models minus\n12-1 momentum"]
    y = np.array([2.0, 1.0, 0.0])
    for yi, (_, r) in zip(y, tests.iterrows()):
        b.plot([r.ci98_33_low, r.ci98_33_high], [yi, yi], color=GREY, lw=0.8, solid_capstyle="butt")
        b.plot([r.ci95_low, r.ci95_high], [yi, yi], color=INK, lw=2.2, solid_capstyle="butt")
        b.plot(r.stat, yi, "o", color="white", mec=INK, mew=1.0, ms=4.5, zorder=3)
        b.text(r.ci98_33_high + 0.03, yi, f"{r.stat:+.2f}", va="center", fontsize=6.5)
    b.axvline(0, color=AXIS, lw=0.5, ls=(0, (2, 2)))
    b.set_yticks(y); b.set_yticklabels(labels); b.tick_params(axis="y", length=0)
    b.set_ylim(-0.6, 2.6); b.set_xlim(-0.45, 0.8)
    b.spines["left"].set_visible(False)
    b.set_xlabel("Net Sharpe ratio (difference), 2001–2025")
    b.text(-0.42, 1.07, "b", transform=b.transAxes, fontsize=8, fontweight="bold", va="baseline")
    b.text(-0.36, 1.07, "After costs, no test separates from zero", transform=b.transAxes, fontsize=7.5, va="baseline")

    fig.savefig(ROOT / "figures" / "stocks.png", dpi=300, bbox_inches="tight")


if __name__ == "__main__":
    main()
