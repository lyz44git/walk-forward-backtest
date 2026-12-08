# It predicts. It doesn't pay.

**Is a weekly machine-learning forecast of stock returns worth anything once it has to pay to trade?**

On U.S. common stocks, 1975–2025, ridge and LightGBM rank next-week returns better than every shuffled-label placebo
(rank IC 0.042–0.048; the largest of 20 ridge and 3 LightGBM shuffles is 0.0033). Rebalanced every week, the LightGBM
long-short portfolio has a Sharpe ratio of 1.98 before costs and −1.16 after the baseline spread and borrow costs, and 0.38
with the spread charge halved. Its ranking has a mean weekly rank correlation of 0.65 with one-week reversal, which published
work reads as a return to providing liquidity. In large stocks since 2001, on a sample already examined, a slower rule fixed in
advance cuts the spread cost from 14 to 3 bps a week and the return before costs from 17 to 8. The mean of the two models' net
Sharpe ratios is 0.15 (98⅓% interval −0.30 to 0.60), and its gain over weekly rebalancing, 0.07, is not distinguishable from
zero. This repository records that study, from 49 industry portfolios and 30 ETFs to 13,000 stocks, to tick data and to the text
of 264,000 company filings, with every plan written before its numbers. No result here is a deployable strategy.

[![tests](https://github.com/lyz44git/walk-forward-backtest/actions/workflows/tests.yml/badge.svg)](https://github.com/lyz44git/walk-forward-backtest/actions/workflows/tests.yml)

**Stage 3:** [plan](design/breadth_stage3_plan.md) · [primary results](reports/breadth/stage3_tests.csv) ·
[code](scripts/25_breadth_stage3.py) · [independent recomputation](scripts/25b_breadth_stage3_recompute.py).
**Companion study:** [a hedged Treasury butterfly and its carry](https://github.com/lyz44git/treasury-curve-carry), which
tests whether carry improves on the historical mean after hedging level and slope risk.

<img src="figures/stocks.png" alt="Two panels. Left: for large U.S. stocks, return before costs and spread cost in basis points per week under weekly rebalancing and under a slow buy-and-hold rule, for 1975 to 2000 and 2001 to 2025; the slow rule lowers both. Right: three net Sharpe ratio statistics for 2001 to 2025 with 95% and 98.3% intervals, all of which include zero." width="100%">

**Individual stocks | What costs take, and what the tests can tell.** **a**, Mean over ridge and LightGBM of the weekly return before costs and of the spread cost, in large stocks (above the NYSE median), under weekly rebalancing into the top and bottom 20% and under the slow rule of Stage 3 (four-week signal, buy at 10%, hold to 50%); the net return, after spread and borrow costs, is printed below. 1975–2000 is descriptive. **b**, The three Stage 3 statistics with paired stationary-bootstrap intervals (thick 95%, thin 98⅓%; 50,000 draws); T2 is a level, T1 and T3 are differences. Source: `reports/breadth/stage3_books.csv`, `stage3_tests.csv`.

## The chain of evidence

| | Question | What was measured | Where |
|---|---|---|---|
| 1 | Is the signal real? | Rank IC 0.042–0.048 on stocks and 0.039–0.040 on industries, above every shuffled-label placebo | [Part 1](docs/industries_and_etfs.md#part-1-results-reportsmain_resultscsv-reportsdecisioncsv), [Part 7, Stage 2](#stage-2-individual-stocks-with-costs) |
| 2 | What is it? | On stocks, a mean weekly rank correlation of 0.65 with one-week reversal; on industries, mostly momentum | [Stage 2](#stage-2-individual-stocks-with-costs), [Part 3](docs/industries_and_etfs.md#part-3-where-the-cost-drag-comes-from-reportsdiagnostics-reportshorizon) |
| 3 | Does it survive the spread? | Stocks, weekly: LightGBM Sharpe 1.98 before costs and −1.16 after, at 116 times turnover a year; 0.38 with the spread charge halved | [Stage 2](#stage-2-individual-stocks-with-costs) |
| 4 | Does trading slowly rescue it? | Spread cost 14 → 3 bps a week, return before costs 17 → 8; mean net Sharpe 0.15 (−0.30 to 0.60), a gain of 0.07 over weekly rebalancing that is not distinguishable from zero | [Stage 3](#stage-3-the-same-forecasts-traded-slowly), [Part 2](docs/industries_and_etfs.md#part-2-rebalancing-rules-reportsrebalancing) |
| 5 | How does the result vary by era? | Large stocks, weekly: Sharpe before costs 2.7–3.5 in 1975–2000 and 0.5–0.6 in 2001–2025, while the spread cost fell from 85–90 to 13–14 bps a week | [Stage 3](#stage-3-the-same-forecasts-traded-slowly) |
| 6 | Where is the predictability? | Before costs the small and micro-cap books score higher than the large-cap book (LightGBM 2.16 and 2.14 against 1.68); after costs the micro-cap book is lowest (−4.20 against −0.20) | [Stage 2](#stage-2-individual-stocks-with-costs) |
| 7 | What does a wider cross-section add? | Log-log slope of the Sharpe ratio on breadth 0.25–0.36, below the 0.5 of independent bets | [Limits](docs/industries_and_etfs.md#what-stands-between-this-signal-and-a-strategy), [Stage 1](#part-7-what-breadth-is-worth-reportsbreadth) |
| 8 | And on the other side of the spread? | A simulated passive quote loses in all seven scenarios; 10 ms of latency cuts fills from 54 to 32 million shares | [Part 6](#part-6-what-the-etfs-cost-to-trade-reportstick), [Part 8](#part-8-would-the-quote-have-been-filled-reportsmarket_making) |
| 9 | What does transferring risk cost? | Hedging error falls with the square root of rebalancing frequency (slope −0.49); implied variance exceeds realized by 96.7 squared volatility points (44.5 to 143.7) | [Part 9](#part-9-is-the-price-right-and-what-does-the-hedge-cost-reportspricing) |
| 10 | Does a published text signal outlast its publication? | Firms whose 10-K and 10-Q text changed least minus those whose text changed most: 0.41% a month before costs in 1996–2014 (0.12 to 0.73) and 0.31% in 2015–2025 (−0.16 to 0.78), not detected | [Part 10](#part-10-text-changes-in-10-k-and-10-q-filings-reportstext) |

[How this compares with published work](#how-this-compares-with-published-work) · [What this study does not have](#what-this-study-does-not-have) · [Verification and reproduction](docs/reproduce.md) · [The first study, Parts 1 to 4](docs/industries_and_etfs.md)

**How the parts fit.** *Signal*: Parts 1 and 4, and the placebo of Part 7. *Cost and speed*: Parts 2, 3, 5, 6 and 6b, and Stage 3 of
Part 7. *Breadth and era*: the limits analysis of the first study and Stages 1 and 2 of Part 7. *The other side of the trade*:
Parts 8 and 9. *Text*: Part 10. Parts 1 to 4 are on [their own page](docs/industries_and_etfs.md).

## The first study: 49 industries and 30 ETFs

The project began on 49 U.S. industry portfolios and 30 ETFs. On the industries, over 2,672 out-of-sample weeks, ridge and
LightGBM rank next-week returns better than every shuffled-label placebo (rank IC 0.039–0.040) and earn Sharpe ratios of
0.55–0.66 before costs, against 0.49 for 12-1 momentum. At an assumed 5 bps one-way the order reverses: 0.31–0.34 against
0.38. Three pre-specified attempts to close the gap (rebalancing rules including a reinforcement-learning policy, longer label
horizons, features beyond past prices) left it where it was. The design, results, figures and limits of Parts 1 to 4 are on
[their own page](docs/industries_and_etfs.md).

## Part 5. Portfolio construction with a risk model (`reports/optimizer/`)

Parts 1 and 2 trade an equal-weight top-and-bottom-20% book. Part 5 asks whether a mean-variance optimizer on the
same predictions earns a higher net Sharpe ratio than full rebalancing to that book. The plan is
[`design/portfolio_optimizer_plan.md`](design/portfolio_optimizer_plan.md) (SHA-256 `bfc704053e22…`), committed
before any optimizer return was computed; the test spans had already been used by Parts 1 to 4, so this is a
further analysis of spans already looked at.

- **Method.** Each week, from the drifted holdings d, maximize α′h − (γ/2) h′Σh − κ‖h − d‖₁ subject to
  sum(h) = 0 and ‖h‖₁ ≤ 2, solved with CVXPY and the Clarabel interior-point solver. Σ is the Ledoit–Wolf
  shrinkage of the 52 weekly returns completed by the signal date; α = IC × σ × z (Grinold and Kahn), with z the
  standardized prediction and IC its training-span mean. γ ∈ {1, 3, 10, 30, 100} and κ = m × cost with
  m ∈ {0, 1, 2, 4} are chosen on the training span by net Sharpe among points whose mean short notional is
  0.90–1.10, as in Part 2. Cases, spans, costs and accounting are those of Part 2.

| Test span, 5 bps | Selected γ, m | Net Sharpe, full → optimizer | Volatility a year | Turnover a year |
|---|---|---|---|---|
| Industries, LightGBM | 30, 2 | 0.10 → 0.32 | 15.8% → 10.9% | 72 → 36 |
| Industries, ridge | 30, 2 | 0.10 → 0.34 | 16.9% → 10.0% | 64 → 17 |
| Industries, 12-1 momentum | 30, 1 | 0.24 → 0.39 | 18.7% → 9.8% | 27 → 9 |
| ETFs, LightGBM | 3, 4 | 0.56 → −0.24 | 15.3% → 10.2% | 98 → 2.5 |
| ETFs, ridge | 1, 1 | 0.44 → 0.41 | 17.6% → 23.9% | 92 → 36 |
| ETFs, 12-1 momentum | 10, 4 | 0.26 → 0.18 | 18.7% → 12.3% | 30 → 2.6 |

| Mean difference over the three signals, 5 bps | Optimizer − full | 95% CI |
|---|---|---|
| **Industries (primary)** | **+0.21** | **−0.04 to +0.44** |
| **ETFs (primary)** | **−0.30** | **−0.66 to +0.05** |

Under the reading rule: no detectable difference on either dataset.

1. **The sign splits by dataset.** The difference is positive for all three industry signals and negative for all
   three ETF signals, and neither primary interval excludes zero.
2. **What changes is risk and turnover.** On industries the optimizer cuts volatility from 16–19% to 10–11% a year
   and turnover by 50–73%.
3. **On ETFs the selected penalty nearly freezes the book.** For LightGBM and momentum the training span chose
   m = 4, and test-span turnover fell to 2.5–2.6 a year: the book stays close to its starting target and drifts.
   Its mean short notional (0.97–0.98) passes the exposure screen, so the plan's screen does not catch a book
   that the predictions no longer steer. This is reported, not corrected after the fact.
4. **Costs and the penalty.** At 10 bps the industry difference is +0.28 (+0.03 to +0.52), the only interval
   above zero; it is secondary and not promoted. Without the turnover penalty (m = 0) the industry difference at
   5 bps is −0.04 (−0.26 to +0.19); at zero cost, where the penalty has no effect, it is +0.13 (−0.09 to +0.36).
5. **Against the Part 2 rules** (5 bps, the published weekly series): +0.12 to +0.22 on industries and −0.14 to
   −0.29 on ETFs, every interval including zero.
6. **Solver.** No solve ended other than optimal; the largest violation of the budget or gross constraint is
   8.5e-12. Mean shrinkage intensity is 0.12 on industries and 0.15 on ETFs.

## Part 6. What the ETFs cost to trade (`reports/tick/`)

Parts 1 to 5 charge the ETFs an assumed 5 bps per unit of one-way turnover. Part 6 measures the cost of a small
marketable order from NASDAQ TotalView-ITCH 5.0 messages for two full days, 8 and 9 December 2025. A C++ parser
([`native/itch_book.cpp`](native/itch_book.cpp)) reads every message of the day (650 and 590 million), rebuilds
NASDAQ's displayed order book for the 30 ETFs, and signs each execution by the side of the resting order it hit.
A day takes about 40 seconds; the second day was streamed from NASDAQ and never stored. The plan is
[`design/tick_costs_plan.md`](design/tick_costs_plan.md) (SHA-256 `abb7522b3c7a…`), committed before any order,
quote or trade was read.

| 30 ETFs, NASDAQ, 9:30–16:00 | 8 Dec 2025 | 9 Dec 2025 |
|---|---|---|
| **Effective half-spread, mean over ETFs (primary)** | **0.61 bps** | **0.58 bps** |
| Median (range) over ETFs | 0.50 (0.08–1.70) | 0.50 (0.08–1.25) |
| Quoted half-spread, whole session / first five minutes | 0.68 / 0.98 | 0.68 / 1.27 |
| Midpoint move with the order after 1 / 5 minutes | 0.98 / 0.97 | 0.89 / 0.84 |
| Realized half-spread after 5 minutes | −0.37 | −0.25 |
| Share of volume executed against non-displayed orders | 20% | 18% |

Under the reading rule fixed in advance: below 2 bps on both days, so the 5 bps assumption overstates the cost of a
small marketable order on NASDAQ on these days, and the ETF results are read at the 0 to 2 bps end of the grid.

1. **The cost is a fraction of the assumption.** No ETF reaches 2 bps on either day; the widest is DBC (1.70 bps on
   8 December), and SPY and QQQ cost 0.08–0.10 bps.
2. **The open is wider.** In the first five minutes the quoted half-spread averages 0.98–1.27 bps and exceeds 2 bps
   for DBC, MDY, VGK, IYR and XLV on at least one day. The backtest trades at the open.
3. **The price keeps moving with the order.** Within five minutes the midpoint moves 0.84–0.97 bps in the direction
   of the incoming order, more than the half-spread it paid, so the liquidity provider's realized spread is
   negative. For an order larger than the displayed depth (median $207,000 at NASDAQ's best bid, smallest
   $23,000), this movement rather than the spread would set the cost; it is not measured here.
4. **What it means for the ETF results.** On the Part 1 cost grid (810 weeks), the ETF models' net Sharpe ratios
   are 0.39–0.54 for LightGBM and 0.33–0.45 for ridge at 2 and 0 bps, against 0.21–0.24 for 12-1 momentum; at 5 bps
   all three are 0.15–0.16. This is a reading of the published grid, not a new test: at 5 bps the ETF intervals are
   about one Sharpe unit wide (LightGBM −0.35 to +0.62), and the two measured days are from 2025, when spreads were narrower than in the
   early years of the sample. No number in Parts 1 to 5 is changed.
5. **Not measured.** The opening auction on the primary listing exchange (most of these ETFs list on NYSE Arca),
   orders larger than the displayed depth, and any other day.

### Part 6b: three further days, and large stocks (`reports/tick6b/`)

Part 6 rests on two days and on ETFs. Part 6b runs the same parser and measures, unchanged, on the next three sessions
in NASDAQ's sample directory that this project had not read, 16, 17 and 18 December 2025 (855, 941 and 875 million
messages), and adds the 100 largest U.S. common stocks, to set the measured cost of a small marketable order beside the
half-spread that the stock books of Part 7 charge. The plan is
[`design/tick_costs_extension_plan.md`](design/tick_costs_extension_plan.md) (SHA-256 `20f28e95424f…`), committed before
any of these days was downloaded.

| 30 ETFs, NASDAQ, 9:30–16:00 | 16 Dec 2025 | 17 Dec 2025 | 18 Dec 2025 |
|---|---|---|---|
| **Effective half-spread, mean over ETFs (E1)** | **0.57 bps** | **0.62 bps** | **0.63 bps** |
| Median (range) over ETFs | 0.52 (0.09–1.19) | 0.53 (0.09–1.65) | 0.53 (0.08–2.13) |
| Quoted half-spread, whole session / first five minutes | 0.72 / 1.29 | 0.72 / 1.43 | 0.70 / 1.21 |
| Midpoint move with the order after 1 / 5 minutes | 0.93 / 0.94 | 0.94 / 0.91 | 0.98 / 0.83 |
| Realized half-spread after 5 minutes | −0.35 | −0.29 | −0.20 |

| 98 large stocks, mean over stocks, bps | 16 Dec 2025 | 17 Dec 2025 | 18 Dec 2025 |
|---|---|---|---|
| Effective half-spread measured from ITCH | 1.59 | 1.62 | 1.64 |
| Cost-model value: half the 21-day mean CRSP closing quoted spread | 1.29 | 1.29 | 1.29 |
| **Difference, ITCH minus cost model (E2), with 95% CI over stocks** | **+0.30 (0.15 to 0.46)** | **+0.34 (0.19 to 0.48)** | **+0.35 (0.20 to 0.51)** |
| Midpoint move with the order after 5 minutes | 2.21 | 2.07 | 2.37 |

1. **The ETF result holds on three more days (E1).** The mean is below 2 bps on all three, so over five days it is
   0.57–0.63 bps. One ETF on one day is above 2 bps (DBC, 2.13 bps on 18 December); the rule is on the mean.
2. **For the largest stocks the cost model is not conservative (E2).** The measured half-spread exceeds the cost-model
   value by 0.30–0.35 bps, with every interval above zero. The plan's rule had two statements, "conservative" and
   "within 25%". The first fails, and the second did not say which value is the base: the gap is inside 25% on all three
   days against the ITCH mean and outside it on two days against the cost-model mean. Neither statement is made
   ([`design/deviations.md`](design/deviations.md), item 48).
3. **What that does and does not touch.** These are the 98 largest stocks, where the charge is about 1.3 bps. The Stage 3
   books hold stocks above the NYSE median and were charged 6.2 bps on their traded weight; those stocks were not measured
   here. As in Part 6, the midpoint moves by more than the half-spread within five minutes.
4. **98, not 100.** Both Berkshire Hathaway share classes passed the plan's ticker screen and are not NASDAQ symbols, so
   they are left out under the plan's not-found rule (item 47). Per-stock values are not published, because the cost-model
   side derives from licensed data; only means over stocks are.
5. **Not measured**, as in Part 6: auctions, orders larger than the displayed depth, other venues. No number in Parts 1
   to 9 is changed.

## Part 7. What breadth is worth (`reports/breadth/`)

Parts 1 to 6 found that Sharpe ratios on 49 industries grow with the number of assets at about half the rate of independent
bets. Part 7 asks what a wider cross-section adds. The plan is [`design/breadth_plan.md`](design/breadth_plan.md)
(SHA-256 `a72c23ca…`), committed before any of its data were read. **Stage 1**, below, uses public long-short returns of
published predictors, before costs. **Stage 2**, further below, uses individual stocks with stock-level costs, from CRSP and Compustat.

**Data.** 165 predictors in the "clear" category of [Open Source Asset Pricing](https://www.openassetpricing.com/) (Chen and
Zimmermann, October 2026 release, CC BY 4.0; not redistributed here). A predictor enters in the January after its paper's
publication year, with at least 60 months of earlier returns, so nothing is used before it was public. The sample is the
300 months from January 2001, the first month with 32 eligible predictors, to December 2025.

| Predictors held (random draws, median of 1,000) | 1 | 2 | 4 | 8 | 16 | 32 | all (about 122) |
|---|---|---|---|---|---|---|---|
| Sharpe ratio before costs | 0.27 | 0.39 | 0.51 | 0.67 | 0.80 | 0.93 | 1.02 |

1. **Published signals are not independent bets.** The log-log slope of the Sharpe ratio on the number of predictors, from 1 to
   32, is **0.36 (95% CI 0.29 to 0.42)**. Under the rule fixed in advance it falls short of the 0.5 of independent bets.
   It is still steeper than the 0.25 to 0.29 measured across the 49 industries in the limits analysis, which is a different
   object and is not tested against it.
2. **Published signals decay.** Across 162 predictors with at least 60 months on each side, the mean monthly return after
   publication is **50%** of the mean before it (0.32% against 0.64%; median ratio 45%). McLean and Pontiff (2016) report a
   decline of about 58% relative to the original samples, measured differently.
3. **Learned weights pass their rule, and the audit limits what that means.** Long-only mean-variance weights, estimated on past
   data only, reach a Sharpe ratio of **2.51 against 1.02** for equal weights (difference 1.50, 95% CI 1.07 to 2.04). A gap this
   large called for a check, added after the result was seen ([`scripts/21b_breadth_audit.py`](scripts/21b_breadth_audit.py)):
   - Weights made 12 months older still give 2.31. Both books hold only predictors with a reported return in the holding month,
     and the learned weights also need 60 gap-free months, so the two books can hold different predictors; the effect of
     either rule is not measured.
   - It is before costs, and 94% of the weight is in predictors built as equal-weighted portfolios of stocks, where small stocks
     count as much as large ones and trading costs are highest.
   - On the 22 value-weighted predictors alone, the Sharpe ratio is **0.69 against 0.44**.

   This is a statement about gross returns of research portfolios. It is not evidence of a tradable strategy: Chen and Velikov
   (2023) find that, across 204 anomalies, the average expected return is about 4 bps a month after effective spreads,
   post-publication decay and the modern era of trading.

### Stage 2: individual stocks, with costs

**Data.** CRSP daily stock files and Compustat through WRDS, used for academic research. These licensed data are not in this
repository; only code and aggregate tables are. The file has 81.9 million stock-days and 31,018 stocks from 1969 to 2025. After
the plan's screens, 13,042 stocks enter the universe. The panel has 5.29 million stock-weeks, and the out-of-sample period is 2,634
weeks from July 1975 to December 2025. Delisting returns are included. Mapping choices fixed before the fit are items 18 to 28 of
[`design/deviations.md`](design/deviations.md).

| Test under the plan | Difference in Sharpe ratio | 95% CI | Reading |
|---|---|---|---|
| H1 breadth: stocks minus industries, gross | +1.11 | 0.74 to 1.50 | passes |
| H2 cost: stocks minus momentum, net | −1.27 | −1.74 to −0.84 | fails |
| H3 information: adding accounting data, net | +0.24 | 0.16 to 0.33 | not read, because H2 failed |

1. **The forecasts carry information.** Mean weekly rank IC is 0.042 for ridge and 0.048 for LightGBM, against at most 0.003 for
   any shuffled-label placebo.
2. **Costs remove it.** LightGBM has a gross Sharpe ratio of 1.98 and a net Sharpe ratio of −1.16. Momentum has 0.57 and −0.11.
   LightGBM turns over about 116 times a year against 31 for momentum, and pays about 42% a year in costs against 12%.
3. **The gross result looks largely like short-term reversal.** The LightGBM score has a mean weekly rank correlation of 0.65 with
   one-week reversal, and the weekly gross returns of the two books are correlated 0.51. Holding the same positions one week later
   cuts its gross Sharpe ratio from 4.33 to 1.55 for 1975 to 2000 and from 0.62 to 0.42 for 2001 to 2025. These are measures of
   similarity and decay; they do not attribute the profit to liquidity provision.
4. **The H1 pass comes mainly from the early period.** Stocks minus industries is 2.55 (1.66 to 3.43) for 1975 to 2000 and 0.29
   (−0.04 to 0.61) for 2001 to 2025, so it is not established after 2001. Valuing positions at quote midpoints leaves the gross
   result unchanged from 1993. NYSE quotes are absent before then, so closing-price bounce is not ruled out for 1975 to 1992;
   Kaul and Nimalendran (1990, *Journal of Financial Economics*) find that bid-ask errors account for much of the short-run
   reversal in NASDAQ prices.

Items 3 and 4 come from an audit added after the results were seen and are descriptive
([`scripts/24b_breadth_stage2_audit.py`](scripts/24b_breadth_stage2_audit.py)). No result here is a deployable strategy.

### Stage 3: the same forecasts, traded slowly

Stage 2 rebalanced fully every week. Stage 3 holds the forecasts fixed and changes only how they are traded. Its plan is
[`design/breadth_stage3_plan.md`](design/breadth_stage3_plan.md) (SHA-256 `c7523c7c…`), written after the Stage 2 results were
seen and before any Stage 3 number was computed. It is a prespecified comparison on a sample already examined, not an
independent confirmation.

**Rule, fixed in advance and not tuned.** Large stocks (above the NYSE median). The signal is the mean of a stock's weekly
percentile rank over four consecutive weeks. A stock is bought in the top 10% and held until it leaves the top 50%; shorts mirror
this. The baseline is weekly rebalancing into the top and bottom 20% of the same stocks. Statistics use the 1,303 weeks from
January 2001 to December 2025. Before any test was read, the code reproduced the Stage 2 weekly returns, costs and turnover with
a largest difference of 8.9e-16.

| Test (mean of ridge and LightGBM, net of costs) | Statistic | 95% interval | 98⅓% interval | Reading |
|---|---|---|---|---|
| T1: slow rule minus weekly rebalancing, Sharpe ratio | +0.07 | −0.19 to 0.33 | −0.25 to 0.39 | includes zero |
| T2: mean of the two models' Sharpe ratios under the slow rule | +0.15 | −0.22 to 0.52 | −0.30 to 0.60 | includes zero |
| T3: T2 minus 12-1 momentum under the same rule | +0.08 | −0.27 to 0.41 | −0.35 to 0.49 | includes zero |

| Per week, 2001–2025 | Return before costs (bps) | Spread cost (bps) | Net return (bps) | Turnover a year | Net Sharpe |
|---|---|---|---|---|---|
| Ridge, weekly 20/20 | 16.2 | 14.2 | 1.1 | 119 | 0.03 |
| Ridge, slow rule | 7.3 | 2.3 | 4.0 | 19 | 0.13 |
| LightGBM, weekly 20/20 | 17.7 | 13.4 | 3.4 | 113 | 0.11 |
| LightGBM, slow rule | 8.6 | 2.7 | 4.9 | 22 | 0.16 |

1. **The saving in cost is matched by the loss in return.** The slow rule removes about 80% of the spread cost and more than
   half of the return before costs. The net return rises by 1.5 to 2.9 bps a week; the prespecified change in net Sharpe
   ratio (T1) is 0.07, with an interval that includes zero.
2. **In large stocks since 2001, weekly rebalancing was not losing.** Its net Sharpe ratio is 0.03 and 0.11. The Stage 2 loss
   comes from the years before 2001, when the same book paid 85 to 90 bps a week in spreads against 59 to 72 earned, and from
   smaller stocks.
3. **The models are not shown to be ahead of simple signals.** Under the same rule one-week reversal has a net Sharpe ratio of
   0.17 and 12-1 momentum 0.07, against 0.13 and 0.16 for the models. Only the comparison with momentum (T3) is a test, and its
   interval includes zero; the reversal figure is descriptive. In this universe the rank IC is 0.018 to 0.020 for the one-week
   signal and 0.016 to 0.017 for the four-week signal.
4. **The sample cannot tell a small positive return from none.** With 1,303 weeks the standard error of a Sharpe ratio is
   about 0.20, so a true value of 0.4 would be called positive about one time in three. An interval that includes zero is not
   evidence of no return; values up to 0.60 are compatible with the data.

**Reported, not tested** (`reports/breadth/stage3_*.csv`). All 36 cells of the grid of entry, exit, signal length and universe
are listed; the mean net Sharpe ratio of the two models is positive in 35 and ranges from −0.08 to 0.24, and no cell replaces
the rule above. The break-even multiple of the spread cost is 2.7 to 2.8. On the 97% of traded weight with a closing quote on
the entry day, the quoted half-spread that day was 6.1 bps against 6.2 charged. For a book of $100 million a leg the median
order is 0.03% of the stock's daily dollar volume and the 95th percentile 1.1% to 1.3%; capacity was not estimated. With entry one trading day later the net Sharpe ratios are 0.09 and 0.13.
Net alpha against market, size, value and momentum is 3.8% a year (t 2.0) for ridge and 3.5% (t 1.7) for LightGBM; this
regression is not one of the plan's tests. Costs are quoted half-spreads and an assumed borrow fee, with no market impact.

## Part 8. Would the quote have been filled (`reports/market_making/`)

Part 6 measured what an incoming order pays. Part 8 takes the other side: a 100-share limit order that joins the **back of the
queue** at NASDAQ's best bid or ask. A C++ simulator ([`native/mm_sim.cpp`](native/mm_sim.cpp)) replays every ITCH message and
tracks which displayed orders are ahead of the simulated one by order reference. It is filled only when an order behind it, or at
a worse price, is executed. Latency is 1 ms, the position limit is 500 shares, and positions are closed at 15:55. The plan is
[`design/market_making_plan.md`](design/market_making_plan.md) (SHA-256 `6142bd33…`), committed before the test days were read.

**Data.** 8 and 9 December 2025, already seen in Part 6, were used only to build and debug. The test ran once on **10, 11 and 12
December 2025**, which this project had never parsed: 29 of the 30 ETFs (SHY had too few fills on the development days), 815,148
simulated fills. On all five days an independent ledger rebuilt from the list of fills matches the simulator's cash, position and
share totals to the cent.

| Five-minute measures, bps, mean over 29 ETFs | Fills at the back of the queue | All displayed executions at the best price |
|---|---|---|
| Move against the resting order | 0.99 | 1.04 |
| **Realized half-spread** | **−0.33** | **−0.37** |

| Test (fixed in advance) | Estimate | 95% CI | Reading |
|---|---|---|---|
| **Realized half-spread, fills minus all executions** | **+0.04 bps** | **−0.03 to +0.11** | **No additional adverse selection detected over three test days** |

1. **The expected penalty for being last in the queue is not detected.** The plan expected fills at the back to do worse than the
   average execution. The estimate has the other sign and its interval includes zero. The sign is positive in all seven
   scenarios of latency and hidden liquidity (+0.02 to +0.13), and for 20 of the 29 ETFs. Three days from one week cannot
   establish more than that.
2. **Resting orders lose after the price move, on either measure.** Both realized half-spreads are negative: within five minutes
   the midpoint moves by more than the half-spread earned.
3. **Latency matters more than the fill rule.** From 0 to 10 ms, filled shares fall from 54.2 to 31.8 million and the loss per dollar
   traded rises from 0.06 to 0.14 bps. Changing the treatment of hidden liquidity moves filled shares by about 4%.
4. **Leaning against inventory.** Quoting one tick behind on the side that would add to the position cuts the mean absolute position
   by 80% (254 to 50 shares) and the standard deviation of the half-hourly result by 32%, at the cost of 39% fewer filled shares.
   A lower position is what the rule does by construction; the estimate of interest is that cost.
5. **No scenario makes money.** The result is negative in all seven, with and without the assumed fee schedule (a rebate of
   $0.0020 a share for adding liquidity and a fee of $0.0030 for the closing trade). NASDAQ's actual tiers are not modeled.

**What this cannot show.** The simulated order does not affect anyone else's behavior, sees one venue, is small, and covers one week.
It is a measurement of queue position and selection, not a trading result.

## Part 9. Is the price right, and what does the hedge cost (`reports/pricing/`)

Parts 1 to 6 trade the ETFs. Part 9 prices and hedges an option on one. Sections A and B use no market data: each is
checked against a known result, with a tolerance fixed in advance. Section C is the one empirical test. The plan is
[`design/pricing_hedging_plan.md`](design/pricing_hedging_plan.md) (SHA-256 `8041e881…`), committed before any of its code
was run. Code: [`src/qmb/pricing.py`](src/qmb/pricing.py).

**A. Three methods, one price.** Six European calls (strikes 90, 100, 110; maturities 0.25 and 1 year).

| Check, fixed in advance | Worst value | Limit | Result |
|---|---|---|---|
| Black-Scholes: Monte Carlo (1,000,000 paths) against the closed form | 1.3 standard errors | 4 | Pass |
| Black-Scholes: finite-difference price error on the 800-step grid | 2.3e-4 | 1e-4 | **Fail** |
| Black-Scholes: observed order of convergence between grids | 1.995 | at least 1.8 | Pass |
| Delta, gamma, vega: finite differences against the closed form | 1.1e-3 | 1e-3 | **Fail** |
| Delta, gamma, vega: Monte Carlo against the closed form | 2.5 standard errors | 4 | Pass |
| Heston: characteristic function collapses to Black-Scholes | 1.8e-7 | 1e-6 | Pass |
| Heston: quadratic-exponential Monte Carlo against the characteristic function | 0.7 standard errors | 4 | Pass |

The two failures are discretization error on a grid too coarse for the tolerance chosen: the error falls at order 2.00, and
the limits were not changed afterwards. A follow-up added after these results repeats both checks on finer grids with the
same limits: at 1,600 steps the worst price error is 5.7e-5 and the worst Greek error 2.6e-4, both within the limits
([`reports/pricing/fd_refinement.csv`](reports/pricing/fd_refinement.csv)). The Heston limit check also failed on the first run, because of a defect in the
code (numpy's complex `log1p` loses small real parts); it was fixed, and the Heston prices moved by at most 1e-12
([`design/deviations.md`](design/deviations.md)). With the plan's parameters, Heston gives an implied volatility of 23.1%,
19.3% and 15.8% across the three strikes at three months.

**B. What the hedge leaves behind.** Short a three-month at-the-money call, delta-hedged N times, 200,000 paths.

| Rebalances over the option's life | 13 | 26 | 63 | 126 | 252 | 504 |
|---|---|---|---|---|---|---|
| Hedge error, sd as % of premium | 20.6 | 14.8 | 9.6 | 6.8 | 4.8 | 3.4 |
| Cost of all trades at 0.6 bps, % of premium | 0.3 | 0.4 | 0.5 | 0.6 | 0.8 | 1.1 |
| Cost of all trades at 5 bps, % of premium | 2.5 | 3.0 | 4.0 | 5.2 | 6.8 | 9.1 |
| Error sd after 5 bps costs, % of premium | 20.8 | 14.9 | 9.8 | 7.1 | 5.4 | 4.6 |
| Error sd if prices follow Heston, same hedge | 1.37 | 1.20 | 1.08 | 1.04 | 1.01 | 1.00 |
| Error sd under Black-Scholes, same units | 0.92 | 0.66 | 0.43 | 0.31 | 0.22 | 0.15 |

1. **The error follows theory.** Its standard deviation falls at a log-log slope of −0.49 (limit −0.55 to −0.45) and is within
   2.4% of the Boyle-Emanuel formula at 63 rebalances. The cost of rebalancing is within 4.9% of Leland (1985) at every point.
2. **Costs do not set the hedging frequency on this grid.** At 0.6 and at 5 bps, the standard deviation after costs is still
   falling at 504 rebalances, while the mean cost keeps rising: more hedging buys less risk at a higher price.
3. **The wrong model sets a floor.** If prices follow Heston and the hedge assumes constant volatility, hedging 39 times more
   often lowers the error's standard deviation from 1.37 to 1.00, against 0.92 to 0.15 when the model is right. Trading more
   does not remove volatility risk.
4. **Limits.** The 0.6 bps is the half-spread of the ETFs on two days (Part 6). It applies to the underlying; the spread of the
   option itself is not measured here.

**C. Implied against realized variance.** At each month-end from January 1993 to September 2026 (405 months): the squared VIX
minus the realized variance of SPY over the next calendar month, in squared volatility points.

| Period | Months | Mean | 95% CI | Median | Months with a loss to the seller |
|---|---|---|---|---|---|
| **All (primary)** | **405** | **96.7** | **44.5 to 143.7** | 116.3 | 15.6% |
| Through December 2008 | 192 | 74.0 | −37.8 to 149.8 | 105.6 | 15.6% |
| After December 2008 | 213 | 117.1 | 49.0 to 184.6 | 121.2 | 15.5% |

Under the reading rule fixed in advance, **implied variance exceeded realized variance on average**, as in Carr and Wu (2009)
and Bollerslev, Tauchen and Zhou (2009). The premium comes with severe tails: positions opened at the end of February 2020
and September 2008 lost 6,282 and 6,007, about 65 and 62 times the average monthly gain. This is the payoff of an idealized
variance swap struck at the squared VIX, before any cost. No option quote, spread, margin or early exercise enters, so it
is not the return of selling options.

## Part 10. Text changes in 10-K and 10-Q filings (`reports/text/`)

Parts 1 to 9 use prices and accounts. Part 10 reads text. Cohen, Malloy and Nguyen (2020, *Journal of Finance*, "Lazy
Prices") report that firms whose annual and quarterly reports change little from the year before earn more than firms whose
reports change a lot; their working paper's sample ends in 2014. Part 7 found that published predictors keep about half of
their return after publication. Part 10 asks whether this one is still there from January 2015 to December 2025, on the
Stage 2 universe and with its costs. The plan is [`design/text_signal_plan.md`](design/text_signal_plan.md) (SHA-256
`819e6da514f8…`), committed before any filing was downloaded; later choices are items 39 to 46 and 49 to 53 of
[`design/deviations.md`](design/deviations.md), each recorded before the step it affects unless the item says otherwise.
Neither that paper nor Loughran and McDonald (2011) is replicated: universe, breakpoints and measures differ.

**Data.** Filings come from SEC EDGAR (public domain), fetched within its fair-access limits with a declared research
contact. Of 265,755 10-K and 10-Q filings of 8,351 firms linked to the Stage 2 universe, 1995 to 2025, 264,468 main
documents were downloaded and kept after cleaning (exhibits, tables and XBRL removed; documents under 5,000 characters
dropped), and 224,361 have the same firm's same form filed about a year earlier (median gap 364 days). 98.5% of universe
stocks link to a CIK, and from 2015 to 2025 a signal is available for 82–92% of eligible stock-months. Filing text is not
redistributed here. Returns and costs are the Stage 2 files (CRSP through WRDS), unchanged.

**Signals, fixed in advance.** *Word-count similarity* (primary): the cosine between the term-count vectors of a filing
and the one a year earlier. *Encoder similarity*: the cosine between the two filings' mean embeddings of 256-token pieces,
from the frozen open model `all-MiniLM-L6-v2` at a pinned revision. *Tone change*: the change in the share of
Loughran-McDonald negative words. *Placebo*: the word-count similarity against the year-earlier filing of a different firm,
drawn at random from the same size fifth and form type. At each month end, stocks with a price of at least $5 and a market
value above the NYSE 20th percentile are sorted into fifths; the book is long the fifth whose text changed least and short
the fifth whose text changed most, value-weighted, and held for a month.

**Order of work.** Step 0 (counts, coverage, the gap between paired filings, filings read by hand) ran before any return
was joined. It found that 55,382 filings dated before mid-2000 had been saved as a page of SEC navigation text, which
made every pair among them look unchanged; they were fetched again from the full submission, and 55,379 were recovered
(item 51). The tests were then run once. Intervals are paired stationary bootstrap, mean block six months, 50,000 draws.

| Test | Estimate | Interval | Reading |
|---|---|---|---|
| **T1 (primary): mean monthly return before costs, long minus short, 2015–2025 (132 months)** | **+0.31%** | **97.5%: −0.16% to +0.78%** | **Not detected after publication** |
| **T2 (primary): net Sharpe ratio of the same book** | +0.37 | 97.5%: −0.34 to +1.07 | Not read, because T1 did not pass |
| T3: encoder similarity minus word-count similarity, mean monthly return | −0.37% | 95%: −0.60% to −0.14% | Descriptive |
| T4: the T1 statistic in 1996–2014, the published sample (228 months) | +0.41% | 95%: +0.12% to +0.73% | Descriptive |
| T5: the T1 statistic for the placebo | +0.20% | 95%: −0.24% to +0.62% | Includes zero, as the plan requires |

1. **After publication the difference is not detected.** The estimate for 2015–2025 is 0.31% a month, three quarters of
   the 0.41% of 1996–2014, and its interval includes both zero and 0.41%. Under the plan this is "not detected after
   publication", not evidence of no effect: with 132 months the standard error of an annualized Sharpe ratio is about
   0.30, and the plan stated before the data that a true value of 0.5 would be detected about two times in five.
2. **On the published sample the direction is there, and costs take most of it.** From 1996 to 2014 the book earns 0.41%
   a month before costs (0.12% to 0.73%) and 0.11% after spread and borrow costs, a net Sharpe ratio of 0.14. This is
   descriptive, and far below the up to 188 bps a month of abnormal return in the paper, which is measured differently.
3. **The encoder ranks worse than counting words.** Its book earns −0.06% a month before costs in 2015–2025, and the
   difference from the word-count book is −0.37% (−0.60% to −0.14%). The reading is descriptive because T1 did not pass.
   The encoder is not fine-tuned and its training data may include filings from the test period.
4. **The placebo passes its check.** Its interval includes zero, so the pipeline was not flagged. Its point estimate,
   0.20%, is not small beside T1's 0.31%; the two are not compared by a test.
5. **Tone change shows nothing in the expected direction.** Long the firms whose negative-word share fell most, the book
   returns −0.19% a month before costs in 2015–2025 and −0.03% in 1996–2014. It is reported without a test, and the word
   list includes words added up to 2014 (item 50).
6. **Independent recomputation.** Separate code gives 0.306% for T1 against 0.309%, and 0.365 for T2 against 0.371
   ([`scripts/28b_text_recompute.py`](scripts/28b_text_recompute.py)). The gap comes from two conventions the plan does
   not fix (which fifth a boundary stock falls in, and which filing is used when a 10-K and a 10-Q become public on the
   same day); neither changes a reading (item 52).
7. **The optimizer addendum, descriptive.** The Part 5 optimizer on the word-count signal, with its settings chosen on
   1996–2014, selects the lowest risk aversion and no cost penalty. Its 2015–2025 book is concentrated (the largest
   position averages 66% of capital): volatility 42% a year against 8% for the fifths, and a net Sharpe ratio of 0.15
   against 0.37. This is reported, not corrected after the fact.

**Reported, not tested** ([`reports/text/reported.csv`](reports/text/reported.csv)). After costs the value-weighted book
earns 0.25% a month in 2015–2025, with turnover of 12 times a year. Equal-weighted, the book earns 0.34% a month before
costs and 0.24% after in 2015–2025, and 0.30% before and −0.16% after in 1996–2014. Pooled over 1996–2025 the
value-weighted book earns 0.37% before costs and 0.16% after, a net Sharpe ratio of 0.22.

**By size group, added after the results were known** ([`reports/text/size_groups.csv`](reports/text/size_groups.csv)).
The plan says results by size group are reported; they were first left out (item 53) and then produced with a split fixed
before any of them was computed (item 54): the universe is cut at the NYSE median, and the same value-weighted book is
formed within each half. Descriptive; no test is run again.

| Value-weighted book, mean monthly return | Large: above the NYSE median | Small: NYSE 20th percentile to median |
|---|---|---|
| 1996–2014, before costs (95% interval) | 0.32% (0.02% to 0.63%) | 0.29% (−0.07% to 0.67%) |
| 1996–2014, after costs; net Sharpe ratio | 0.03%; 0.04 | −0.27%; −0.35 |
| 2015–2025, before costs (95% interval) | 0.18% (−0.27% to 0.62%) | 0.34% (−0.27% to 0.90%) |
| 2015–2025, after costs; net Sharpe ratio | 0.12%; 0.18 | 0.22%; 0.26 |
| Median stocks per leg; turnover a year | 166; 12–15 | 153; 15–18 |

On the published sample both halves point the same way as the whole book, and the large half's interval is the only one
above zero; after costs nothing is left in either half. After publication neither half is distinguishable from zero.

**What this cannot show.** It is one signal family on one universe, tested once. A firm whose CIK changed is linked only
through its current one, acceptance times before 2002 are dates without a time, and the costs have no market impact. No
result here is a deployable strategy.

## How this compares with published work

Each line sets a number measured here beside a published result. The samples, horizons and methods differ, so the comparison
is of economic interpretation, the statistics are on different scales, and nothing here replicates those papers.

| Measured here | Published |
|---|---|
| Price-based models rank stock returns (rank IC 0.042–0.048) | Gu, Kelly and Xiu (2020, *Review of Financial Studies*): monthly machine-learning models on many characteristics agree on the same dominant signals, variations on momentum, liquidity and volatility |
| The stock ranking is close to one-week reversal | Nagel (2012, *RFS*) uses reversal strategies as a proxy for the returns of liquidity providers |
| Weekly trading: Sharpe 1.98 before costs, −1.16 after | Avramov, Chordia and Goyal (2006, *Journal of Finance*): reversal profits are largest in high-turnover, low-liquidity stocks and smaller than likely transaction costs |
| Trading slowly saves the cost and gives up the return | Novy-Marx and Velikov (2016, *RFS*): few anomalies with monthly turnover above 50% keep a significant net spread, and a buy/hold spread is the most effective mitigation. Gârleanu and Pedersen (2013, *JF*): the optimal policy trades partially toward its aim and gives more weight to signals that decay slowly |
| Large stocks: Sharpe before costs 2.7–3.5 before 2001, 0.5–0.6 after | Chordia, Subrahmanyam and Tong (2014, *Journal of Accounting and Economics*): returns to a portfolio of prominent anomalies roughly halved after decimalization. The change here is in the same direction and is not attributed to decimalization |
| 162 published predictors keep 50% of their mean return after publication | McLean and Pontiff (2016, *JF*): returns of 97 predictors are about 58% lower after publication than in the original samples |
| Before costs the small and micro-cap books score higher than the large-cap book; after costs the micro-cap book is worst | Hou, Xue and Zhang (2020, *RFS*): with NYSE breakpoints and value weights 65% of 452 anomalies fail the 1.96 hurdle, and 96% of those built on trading frictions. Avramov, Cheng and Metzker (2023, *Management Science*): the profits of their deep-learning portfolios come mainly from stocks that are hard to arbitrage and fall further with trading costs |
| Net Sharpe 0.15, not distinguishable from zero | Chen and Velikov (2023, *Journal of Financial and Quantitative Analysis*): across 204 anomalies, the average expected return is about 4 bps a month after effective spreads, post-publication decay and the modern era of trading |
| Firms whose filing text changed least minus most: 0.41% a month before costs in 1996–2014; 0.31% in 2015–2025, not detected | Cohen, Malloy and Nguyen (2020, *JF*): a portfolio short firms that change their 10-K and 10-Q text and long those that do not earns up to 188 bps a month in abnormal returns |
| A passive quote loses more with 10 ms of latency | Baron, Brogaard, Hagströmer and Kirilenko (2019, *JFQA*): differences in relative latency explain much of the difference in performance among high-frequency traders |

## What this study does not have

These are inputs this study lacks. They are listed as limits of the evidence, with the source of each statement.

| Input | Here | Elsewhere | Source |
|---|---|---|---|
| Execution | Every trade pays half the quoted spread at the close | Frazzini, Israel and Moskowitz (working paper, *Trading Costs*) estimate, from about $1.7 trillion of one institutional manager's live trades, mostly in large stocks and executed patiently, costs well below those implied by academic cost models | Literature |
| Side of the spread | Pays it | A market maker earns it, and depends on speed and fees | Part 8; Baron et al. (2019) |
| Information | Daily prices, annual or quarterly accounts and, in Part 10, the text of annual and quarterly filings | Intraday data, analyst forecasts and other data not in prices | Literature; in Stages 2 and 3 the accounting features move the net Sharpe ratio up, descriptively |
| Number of signals | One forecast, traded alone | Many signals combined, so that trades offset | Stage 1: the Sharpe ratio rises from 0.80 to 0.93 between 16 and 32 predictors |
| Cost in the model | Forecast first, trade second | Trading cost inside the objective (Jensen, Kelly, Malamud and Pedersen, *RFS*) | Literature |
| Borrow | A flat 50 bps a year, with availability not checked | Stock-by-stock borrow quotes | Assumption |
| Feedback | One 25-year history with low power | Daily results across many live positions | The power calculation of Stage 3 |

Capacity was not estimated. At $100 million a leg the median order is 0.03% of a stock's daily dollar volume and the 95th
percentile 1.1% to 1.3%, and the cost model has no market impact.

## Verification and reproduction

The tests, the independent recomputations, the Linux recomputation and the commands that rebuild each part are on
[their own page](docs/reproduce.md). Stages 2 and 3 of Part 7, the stock side of Part 6b and
Part 10 need a WRDS subscription to rebuild; their aggregate tables are in `reports/breadth/`, `reports/tick6b/` and
`reports/text/`.

## Limitations

- **Execution and borrow.** Stock costs are quoted half-spreads, with a range-based estimate where quotes are missing, and a
  flat 50 bps a year of borrow. There is no market impact and no check that a short could be borrowed. The ETF costs of
  Parts 1 to 5 are an assumed level; Parts 6 and 6b measure small orders on NASDAQ on five days. On the 98 largest stocks
  the measured half-spread was 0.30–0.35 bps above the cost model on three days (Part 6b).
- **Samples already examined.** Stage 3, the second rebalancing design (Part 2) and the optimizer (Part 5) were planned after
  earlier results on the same weeks were known. They are prespecified comparisons, not independent confirmation. Part 10
  reads text for the first time, on returns already examined in Part 7.
- **Tick data.** Parts 6, 6b and 8 use one venue and eight days of December 2025, and the simulated quote does not change anyone
  else's behavior.
- **The first study.** The ETF universe is today's surviving funds, and the industry files are not point-in-time
  ([details](docs/industries_and_etfs.md#limitations-of-the-first-study)).

## License

Code is released under the MIT License (see `LICENSE`). Yahoo Finance, Kenneth French and NASDAQ data are not
covered and are not redistributed here. SEC EDGAR filings are public; their text is not redistributed here. The
Loughran-McDonald Master Dictionary (Notre Dame SRAF, free for academic research) is not part of this repository.

**WRDS.** Wharton Research Data Services (WRDS) was used in preparing this repository's Part 7 (Stages 2 and 3), Part 6b and Part 10 studies. This service and the
data available thereon constitute valuable intellectual property and trade secrets of WRDS and/or its third-party suppliers.
CRSP and Compustat data are used for academic research only and are not redistributed here.

**Use.** This is a non-commercial research project. The data and all derived outputs in this repository are used
for research only.

## Notes

Developed with an AI-assisted coding workflow. The research questions, analysis plans and interpretation of results
were led by the author.
