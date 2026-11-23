# It predicts. It doesn't pay.

**Is a weekly machine-learning forecast of stock returns worth anything once it has to pay to trade?**

On U.S. common stocks, 1975–2025, ridge and LightGBM rank next-week returns better than every shuffled-label placebo
(rank IC 0.042–0.048, against at most 0.003). Traded every week, the LightGBM long-short portfolio has a Sharpe ratio of
1.98 before costs and −1.16 after quoted half-spreads. Most of the forecast is one-week reversal, which published work reads as
the return to providing liquidity. In large stocks since 2001, trading slowly cuts the spread cost from 14 to 3 bps a week and
the return before costs from 17 to 8, and the net Sharpe ratio is 0.15 (98⅓% interval −0.30 to 0.60). This repository is the
record of that study: weekly equity signals under trading costs, from 49 industry portfolios and 30 ETFs to 13,000 stocks and to
tick data, with every plan written before its numbers. No result here is a deployable strategy.

[![tests](https://github.com/lyz44git/walk-forward-backtest/actions/workflows/tests.yml/badge.svg)](https://github.com/lyz44git/walk-forward-backtest/actions/workflows/tests.yml)

<img src="figures/stocks.png" alt="Two panels. Left: for large U.S. stocks, return before costs and spread cost in basis points per week under weekly rebalancing and under a slow buy-and-hold rule, for 1975 to 2000 and 2001 to 2025; the slow rule lowers both. Right: three net Sharpe ratio statistics for 2001 to 2025 with 95% and 98.3% intervals, all of which include zero." width="100%">

**Individual stocks | What costs take, and what the tests can tell.** **a**, Mean over ridge and LightGBM of the weekly return before costs and of the spread cost, in large stocks (above the NYSE median), under weekly rebalancing into the top and bottom 20% and under the slow rule of Stage 3 (four-week signal, buy at 10%, hold to 50%); the net return, after spread and borrow costs, is printed below. 1975–2000 is descriptive. **b**, The three Stage 3 statistics with paired stationary-bootstrap intervals (thick 95%, thin 98⅓%; 50,000 draws). Source: `reports/breadth/stage3_books.csv`, `stage3_tests.csv`.

## The chain of evidence

| | Question | What was measured | Where |
|---|---|---|---|
| 1 | Is the signal real? | Rank IC 0.042–0.048 on stocks and 0.039–0.040 on industries, above every placebo | [Part 1](#part-1-results-reportsmain_resultscsv-reportsdecisioncsv), [Part 7, Stage 2](#stage-2-individual-stocks-with-costs) |
| 2 | What is it? | Mostly one-week reversal on stocks (rank correlation 0.65) and mostly momentum on industries | [Stage 2](#stage-2-individual-stocks-with-costs), [Part 3](#part-3-where-the-cost-drag-comes-from-reportsdiagnostics-reportshorizon) |
| 3 | Does it survive the spread? | Stocks, weekly: Sharpe 1.98 before costs, −1.16 after, at 116 times turnover a year | [Stage 2](#stage-2-individual-stocks-with-costs) |
| 4 | Does trading slowly rescue it? | Spread cost 14 → 3 bps a week, return before costs 17 → 8; net Sharpe 0.15 (−0.30 to 0.60) | [Stage 3](#stage-3-the-same-forecasts-traded-slowly), [Part 2](#part-2-rebalancing-rules-reportsrebalancing) |
| 5 | Why is it weaker after 2001? | Large stocks, weekly: Sharpe before costs 2.7–3.5 in 1975–2000 and 0.5–0.6 in 2001–2025; published predictors keep 50% of their return after publication | [Stage 3](#stage-3-the-same-forecasts-traded-slowly), [Stage 1](#part-7-what-breadth-is-worth-reportsbreadth) |
| 6 | Where is the predictability? | Before costs it is largest in the smallest stocks, where it costs most: LightGBM: micro 2.14 before and −4.20 after, big 1.68 and −0.20 | [Stage 2](#stage-2-individual-stocks-with-costs) |
| 7 | What does a wider cross-section add? | Log-log slope of the Sharpe ratio on breadth 0.25–0.36, below the 0.5 of independent bets | [Limits](#what-stands-between-this-signal-and-a-strategy), [Stage 1](#part-7-what-breadth-is-worth-reportsbreadth) |
| 8 | And on the other side of the spread? | A simulated passive quote loses in all seven scenarios; 10 ms of latency cuts fills from 54 to 32 million shares | [Part 6](#part-6-what-the-etfs-cost-to-trade-reportstick), [Part 8](#part-8-would-the-quote-have-been-filled-reportsmarket_making) |
| 9 | What does transferring risk cost? | Hedging error falls with the square root of rebalancing frequency (slope −0.49); implied variance exceeds realized by 96.7 (44.5 to 143.7) | [Part 9](#part-9-is-the-price-right-and-what-does-the-hedge-cost-reportspricing) |

[How this compares with published work](#how-this-compares-with-published-work) · [What this study does not have](#what-this-study-does-not-have) · [Verification](#verification) · [Reproduce](#reproduce)

**How the parts fit.** *Signal*: Parts 1 and 4, and the placebo of Part 7. *Cost and speed*: Parts 2, 3, 5 and 6, and Stage 3 of
Part 7. *Breadth and era*: the limits below and Stages 1 and 2 of Part 7. *The other side of the trade*: Parts 8 and 9.

## The first study: 49 industries and 30 ETFs

**Can a weekly machine-learning forecast of equity returns beat plain momentum once it has to pay to trade?**

On 49 U.S. industry portfolios, over 2,672 out-of-sample weeks, ridge and LightGBM rank next-week returns better
than every shuffled-label placebo (rank IC 0.039–0.040). Before costs their long-short portfolios earn Sharpe
ratios of 0.55–0.66, against 0.49 for 12-1 momentum. At 5 bps one-way the order reverses: 0.31–0.34 against 0.38.
Three pre-specified attempts to close the gap (rebalancing rules including a reinforcement-learning policy, longer
label horizons, features beyond past prices) left it where it was. This repository is the record of that study:
weekly equity signals under trading costs, on 30 ETFs and 49 industry portfolios, with every plan written before
its numbers.

<img src="figures/limits.png" alt="Two panels: net Sharpe ratio against one-way trading cost for LightGBM, ridge and 12-1 momentum on 49 industry portfolios, with the models ahead below about 2.4 to 4.0 basis points and momentum ahead above; and Sharpe ratio before costs against the number of industries in the cross-section, rising more slowly than it would for independent bets." width="100%">

**What limits the signal.** **a**, Net Sharpe ratio on 49 industry portfolios at each cost level of the Part 1 grid; the shaded band marks where each model's line crosses momentum's (linear interpolation between grid points). **b**, Sharpe ratio before costs when the same predictions are traded on random subsets of the industries (median of 200 subsets, band from the 10th to the 90th percentile); the number after each label is the log-log slope, and the dashed line shows the slope of 0.5 that independent bets would give. Both panels are descriptive and were added after all results were known ([`scripts/14_limits.py`](scripts/14_limits.py), [`figures/make_limits.py`](figures/make_limits.py)).

## What stands between this signal and a strategy

The forecast is real and the portfolio is not worth trading. Three measured quantities account for the difference,
and none of them is the choice of model.

1. **Trading cost.** The models turn their portfolios over 63–77 times a year, momentum 26 times. Interpolating the
   cost grid, ridge matches momentum at 2.4 bps one-way and LightGBM at 4.0 bps; below that the models lead, above
   it momentum does. The 5 bps used throughout is an assumed level, not an estimate from execution data, so the
   ranking of the models against momentum depends on a number this study cannot measure.
2. **Breadth.** Traded on 8 industries instead of 49, the same predictions give a Sharpe ratio before costs of
   0.37–0.40 instead of 0.55–0.66: a log-log slope of 0.25–0.29, about half the 0.5 that independent bets would
   give. Forty-nine portfolios of the same stock market are far fewer than 49 separate bets, and doubling their
   number from 24 to 49 adds 10–17% to the Sharpe ratio.
3. **Information.** Built on past prices, the models are mostly momentum: their alpha falls from about 7% a year
   (t 3.7–3.9) to 1.1–1.5% (t 0.9–1.3) once the momentum portfolio of the same universe is controlled for. Seven
   public features beyond prices change the net Sharpe ratio by +0.02 (95% CI −0.05 to +0.09).

Swapping ridge for LightGBM changes the net Sharpe ratio by 0.03. What would move the result is a wider cross-section of
single securities, point-in-time information that is not already in prices, and measured rather than assumed
execution costs. Those are inputs, not modeling choices, and they are outside what public data provide.

<img src="figures/overview.png" alt="Two panels: rolling five-year net Sharpe ratio of 12-1 momentum, ridge and LightGBM on 49 industry portfolios, which move closely together; and the change in net Sharpe ratio from each modification tested in Parts 2 to 4, with 95% intervals that almost all include zero." width="100%">

**Overview | The baseline through time, and every change tested against it.** **a**, Net Sharpe ratio over the previous 260 weeks of the Part 1 long-short portfolios on 49 industry portfolios, after 5 bps costs. **b**, Change in net Sharpe ratio at 5 bps from each modification, with paired stationary-bootstrap 95% intervals (mean block 8 weeks): Part 2 rules against full weekly rebalancing, averaged over 12-1 momentum, ridge and LightGBM, on that part's test span; Part 3 label horizons against the one-week label and Part 4 feature sets against price features, averaged over ridge and LightGBM, on the full out-of-sample span. Drawn by [`figures/make_overview.py`](figures/make_overview.py).

<img src="figures/figure1.png" alt="Four-panel figure: cumulative net returns on industry portfolios with ETFs inset; real rank IC against placebo distributions; net Sharpe ratios with intervals; net Sharpe on ETFs against trading cost." width="100%">

**Figure 1 | Headline results.** **a**, Value of 1 invested in each long-short signal after costs, out of sample, on 49 industry portfolios (log scale); the dashed line splits the sample into halves, labeled with the LightGBM net Sharpe ratio in each. Inset: the same on 30 ETFs. **b**, Mean weekly rank IC of ridge models trained on shuffled targets (100 seeds per dataset) against the real IC (vertical lines), which exceeds every placebo seed. **c**, Net Sharpe ratio with stationary block-bootstrap 95% intervals. Every ETF interval spans zero, so no signal passes the rule fixed in advance on both datasets. **d**, Net Sharpe ratio on ETFs as the assumed one-way trading cost rises from 0 to 10 bps; the reported results use 5 bps. Drawn by [`figures/make_figure1.py`](figures/make_figure1.py) from `reports/`.

> **Takeaways.**
> 1. **Prediction.** Ridge and LightGBM rank next-week returns out of sample (rank IC 0.033–0.040, above every
>    shuffled-target placebo seed). After 5 bps costs they do no better than plain 12-1 momentum, and on tradable
>    ETFs no net Sharpe ratio is distinguishable from zero. Under the pass rule fixed in advance, nothing passes.
> 2. **Rebalancing.** Trading less does not rescue the result at 5 bps. Four simple rules and a PPO policy cut
>    turnover by 31–70% at the same exposure, but give up about as much return before costs as they save in costs:
>    no rule's net Sharpe differs detectably from full rebalancing. The simple rules pay off only at higher
>    costs (10 bps, industry portfolios: +0.11 to +0.19 net Sharpe), and the learned policy never beats them.
> 3. **Why.** The models are mostly momentum. On the industry portfolios their alpha of about 7% a year against
>    market, size and value (t 3.7–3.9) falls to 1.1–1.5% (t 0.9–1.3) once the 12-1 momentum portfolio of the same
>    universe is added. What they add is a faster component that costs 2–3 times momentum's turnover: their
>    breakeven cost is 7–12 bps against 14–29 bps for momentum. Fitting the models to 4- or 13-week returns does
>    not help either. The decision this supports: on price-only features, trade momentum, not the models.
> 4. **New information.** Seven features that are not functions of the assets' own past prices (industry
>    book-to-market, firm size, firm counts and breadth; ETF carry), fixed before the data were read, do not
>    change this: net Sharpe moves by +0.03 on ETFs (95% CI −0.12 to +0.19) and +0.02 on industries (−0.05 to
>    +0.09), and the alpha left after momentum stays within noise.

[Reproduce the results](#reproduce) · [Prediction design](#part-1-design) · [Rebalancing design](design/rebalancing_v2_plan.md) · [Diagnostics and label-horizon design](design/label_horizon_plan.md) · [Non-price feature design](design/nonprice_features_plan.md)

**Question.** Do simple price-based features predict next-week relative returns, out of sample and after
trading costs? The same pipeline is run on two public datasets:

- **30 liquid U.S.-listed ETFs** (Yahoo Finance; equity indices, sectors, international, bonds, commodities).
  Out of sample 2011-04 to 2026-10, 810 weeks, entering at the next day's open.
- **49 U.S. industry portfolios** (Kenneth French data library, value-weighted, CRSP-based). Out of sample
  1975-07 to 2026-09, 2,672 weeks, entering at the next day's close.

The design (features, models, hyperparameters, costs, metrics and a pass/fail rule) was written to
`design/preregistration.json` before any out-of-sample number was computed. This is a self-written plan, not
an external registry. A first run was stopped part-way, and five changes were made after a code audit; all
of them are logged, with reasons, in `design/deviations.md`. Models, costs and the pass/fail rule never
changed.

## Part 1. Design

| Element | Choice |
|---|---|
| Rebalance | Weekly. The signal uses the close of the last trading day of the week. |
| Execution | ETFs: enter at the next day's open, exit at the open after the next signal (dividend-adjusted opens). Industries: enter at the next day's close (one-day lag). |
| Features (as of the signal date) | Returns over 5/21/63/126 days, 12-1 momentum, 21/63-day volatility, gap to the 200-day mean, 63-day drawdown, and (ETFs only) a dollar-volume surge. Each is ranked across assets every week. |
| Signals | 12-1 momentum and 1-week reversal (no fitting); ridge (alpha 1); LightGBM (300 trees, 7 leaves, fixed in advance) |
| Training | Expanding window, refit every 4 weeks. Purged: a week is used only after its holding period has ended, plus a 1-week embargo. Initial span 156 / 260 weeks. |
| Portfolio | Long the top 20%, short the bottom 20%, equal weight, 100% per leg; weights drift between rebalances |
| Costs | 5 bps one-way × turnover, plus 50 bps/yr borrow on the short side (grid: 0/2/5/10 bps) |
| Inference | Newey-West t for the mean rank IC; stationary block-bootstrap 95% CI for Sharpe; deflated Sharpe (N = 4); alpha vs the equal-weight universe's excess return |
| Pass rule (fixed in advance) | On both datasets: mean IC > 0 with t > 2, and the net Sharpe CI excludes 0 |

## Part 1. Results (`reports/main_results.csv`, `reports/decision.csv`)

| Dataset | Signal | Mean IC (NW t) | Sharpe before costs | Sharpe after costs (95% CI) | Turnover / yr |
|---|---|---|---|---|---|
| ETFs | 12-1 momentum | 0.035 (2.6) | 0.27 | 0.16 (−0.37, 0.65) | 29× |
| ETFs | Ridge | 0.033 (2.7) | 0.48 | 0.15 (−0.32, 0.59) | 94× |
| ETFs | LightGBM | 0.037 (3.6) | 0.58 | 0.15 (−0.35, 0.62) | 105× |
| ETFs | 1-week reversal | 0.016 (1.4) | 0.31 | −0.16 (−0.54, 0.23) | 159× |
| Industries | 12-1 momentum | 0.038 (6.8) | 0.49 | 0.38 (0.11, 0.65) | 26× |
| Industries | Ridge | 0.039 (7.6) | 0.55 | 0.31 (0.02, 0.60) | 63× |
| Industries | LightGBM | 0.040 (8.6) | 0.66 | 0.34 (0.05, 0.62) | 77× |
| Industries | 1-week reversal | 0.008 (1.8) | 0.25 | −0.36 (−0.64, −0.09) | 159× |

**What this shows**

1. **The prediction signal is real.** Ridge and LightGBM have a significant out-of-sample rank IC on both
   datasets. In a placebo test (training targets shuffled within each week, with a fresh shuffle at every
   refit) the real IC is above every placebo seed: ridge 100 of 100 seeds, LightGBM 10 of 10
   (`reports/placebo_summary.csv`, `fig2`). The placebo also shows that the Newey-West t over-rejects on the short
   ETF sample (|t| > 2 in 20% of LightGBM and 6% of ridge placebo seeds), so the ETF t-statistics of 2.6–3.6 are
   weaker evidence than they look.
2. **It survives costs only on the industry portfolios, which cannot be traded directly** (their 5 bps cost
   is an assumption).
   - Industries: model net Sharpe 0.31–0.34 (12-1 momentum 0.38), with CIs above zero, and an intercept of
     about 6% a year against the equal-weight universe's excess return (t 3.0–3.3; one benchmark, no
     momentum-factor control).
   - With features lagged one more week, the industry models' CIs include zero.
   - ETFs: net Sharpe is 0.15, and every CI spans zero. LightGBM's before-cost Sharpe of 0.58 is used up by
     about 100× annual turnover.
3. **The models do not beat plain 12-1 momentum after costs.** They rank slightly better (higher IC), but
   they trade two to three times as much.
4. **Verdict under the pass rule fixed in advance: no signal passes on both datasets.** The result is reported as not robust.
   Deflated Sharpe probabilities are 0.33–0.52.
5. **The edge decays.**
   - Industries: model net Sharpe is 0.6–0.7 in 1975–2001 and 0.09 in 2001–2026 (`reports/halves.csv`).
   - 1-week reversal loses money after costs on both datasets.

**Robustness** (`reports/robustness.csv`, `reports/cost_grid.csv`)
- **Features lagged one extra week:** the momentum and model ICs barely change (the signals are slow);
  reversal disappears. On industries the ridge and LightGBM net Sharpe CIs now include zero (lower bounds −0.03 and
  −0.02); on ETFs LightGBM's net Sharpe turns negative (−0.11).
- **ETFs entered at the next close instead of the next open:** the ICs barely change, but LightGBM's net Sharpe
  turns negative (−0.09); momentum and ridge stay near 0.15–0.19, with CIs spanning zero as before.
- **Costs:**
  - At 10 bps the ETF models turn negative.
  - Industry momentum keeps a net Sharpe of 0.30.

<img src="figures/figure5.png" alt="Heatmaps of the net return of each long-short portfolio by calendar year for 49 industry portfolios and 30 ETFs, and drawdown curves of 12-1 momentum, ridge and LightGBM on the industry portfolios." width="100%">

**Figure 5 | Year by year, and drawdowns.** **a**, Compounded net return (5 bps) of each long-short portfolio over the weeks whose signal date falls in each calendar year; the colour scale saturates at ±30%, and the first and last year of each dataset are partial. **b**, Drawdown from the previous peak of the net long-short portfolios on 49 industry portfolios; the deepest values are those in `reports/main_results.csv`. The one-week reversal is left out of **b** because its drawdown (−96%) would compress the other three. Drawn by [`figures/make_figure5.py`](figures/make_figure5.py) from `reports/ls_weekly.csv`.

## Part 2. Rebalancing rules (`reports/rebalancing/`)

Part 1 leaves a question: the models lose half or more of their Sharpe ratio to costs, because they turn the book
over 63–105 times a year. Part 2 holds the signals, trading dates and cost model of Part 1 fixed and
changes only how the weekly target is traded. The plan, [`design/rebalancing_v2_plan.md`](design/rebalancing_v2_plan.md),
was committed before any number below was computed.

<img src="figures/figure2.png" alt="Left: net Sharpe ratio of each rebalancing rule minus full rebalancing, with 95% intervals, at 5 and 10 bps, for ETFs and industry portfolios, with annual turnover next to each rule. Right: mean net Sharpe ratio of each rule against the one-way trading cost." width="100%">

**Figure 2 | What trading less is worth.** Left, net Sharpe ratio of each rule minus full rebalancing, averaged over the three signals (12-1 momentum, ridge, LightGBM), with paired stationary-bootstrap 95% intervals at 5 bps (filled) and 10 bps (open); annual turnover at 5 bps and its change from full rebalancing are on the right of each row. Right, mean net Sharpe ratio against the assumed one-way cost; rule parameters are re-selected on the training span at each cost, and the PPO policy is the one trained at 5 bps. Drawn by [`figures/make_figure2.py`](figures/make_figure2.py) from `reports/rebalancing/`.

| Element | Choice |
|---|---|
| Cases | 2 datasets × 3 signals, with the Part 1 walk-forward predictions and targets |
| Spans | ETFs: select 2012-04 to 2018-12, test 2019-01 to 2026-10 (408 weeks). Industries: select 1976-07 to 2000-12, test 2001-01 to 2026-09 (1,342 weeks) |
| Full rebalancing | Trade to the target every week (the Part 1 portfolio) |
| Partial adjustment | Trade a fixed fraction of the gap between holdings and target |
| No-trade band | Per asset, trade only to the edge of a band around its target weight |
| Rank buffer | A held name stays in its leg while it ranks inside a wider quantile; vacancies go to the best-ranked names |
| Signal smoothing | Exponentially weighted mean of past weekly predictions, then the usual top and bottom 20% |
| PPO policy | Actor-critic with a Beta policy over the adjustment fraction, 9 state features known at the signal date, written in PyTorch; 5 seeds, trained on the selection span only, with gradients averaged across 8 processes (`torch.distributed`) |
| Selection | Each rule's one parameter is chosen by net Sharpe on the selection span, among values that keep the short-leg notional within 0.90–1.10 of target |
| Estimand | Per dataset: mean over the three signals of net Sharpe (rule) − net Sharpe (full), with a stationary bootstrap that resamples the same weeks for every series (mean block 8 weeks, 2,000 draws) |
| Reading rule (fixed in advance) | A rule recovers performance only if its interval is above zero on both datasets |

Test-span results at 5 bps, averaged over the three signals (`rules_results.csv`, `rules_pooled.csv`):

| Dataset | Rule | Turnover / yr | Return before costs | Costs | Net Sharpe | Difference from full, 5 bps (95% CI) | Difference from full, 10 bps (95% CI) |
|---|---|---|---|---|---|---|---|
| ETFs | Full rebalancing | 73× | 11.3% | 4.2% | 0.42 | — | — |
| ETFs | Partial adjustment | 30× | 7.8% | 2.0% | 0.39 | −0.03 (−0.18, +0.14) | +0.09 (−0.08, +0.27) |
| ETFs | No-trade band | 49× | 9.3% | 3.0% | 0.39 | −0.03 (−0.14, +0.09) | +0.04 (−0.07, +0.16) |
| ETFs | Rank buffer | 27× | 8.5% | 1.9% | 0.41 | −0.02 (−0.22, +0.20) | +0.12 (−0.10, +0.35) |
| ETFs | Signal smoothing | 43× | 7.3% | 2.7% | 0.27 | −0.15 (−0.35, +0.05) | +0.05 (−0.20, +0.32) |
| ETFs | PPO policy | 22× | 5.5% | 1.6% | 0.26 | −0.17 (−0.39, +0.07) | −0.02 (−0.24, +0.22) |
| Industries | Full rebalancing | 55× | 5.8% | 3.2% | 0.14 | — | — |
| Industries | Partial adjustment | 34× | 4.8% | 2.2% | 0.15 | +0.01 (−0.04, +0.06) | +0.11 (+0.02, +0.20) |
| Industries | No-trade band | 28× | 5.4% | 2.0% | 0.23 | +0.09 (−0.01, +0.19) | +0.19 (+0.07, +0.30) |
| Industries | Rank buffer | 20× | 4.7% | 1.5% | 0.19 | +0.04 (−0.05, +0.15) | +0.15 (+0.06, +0.26) |
| Industries | Signal smoothing | 28× | 5.0% | 1.9% | 0.17 | +0.03 (−0.05, +0.12) | +0.15 (+0.03, +0.27) |
| Industries | PPO policy | 38× | 4.6% | 2.4% | 0.13 | −0.01 (−0.07, +0.04) | +0.03 (−0.03, +0.09) |

**What this shows**

1. **Every rule trades much less at the same exposure.** Turnover falls by 33–70% on ETFs and 31–63% on
   industries, with the short leg between 0.90 and 1.11 of target on the test span.
2. **At 5 bps the saving is offset by lost return.** On ETFs the rank buffer saves 2.3 points of costs a year
   and gives up 2.8 points of return before costs. No interval excludes zero on either dataset; under the
   reading rule, no rule recovers performance. Part 3 looks at where the lost return comes from.
3. **The value of trading less rises with the cost.** At 10 bps all four simple rules beat full rebalancing on
   the industry portfolios (+0.11 to +0.19, intervals above zero); the ETF intervals still include zero. The cost
   grid is a pre-specified sensitivity, not the headline.
4. **The learned policy adds nothing over the simple rules.** Averaged over signals, PPO is below every
   simple rule on both datasets; on industries it is worse than the no-trade band (−0.10, interval −0.19 to −0.02). The cost drag in Part 1 is
   not something a trading rule removes.
5. **Block length does not matter.** With mean blocks of 4 and 16 weeks every 5 bps conclusion is unchanged.

**How this design came about.** A first design ([`design/rebalancing_v1_preregistration.md`](design/rebalancing_v1_preregistration.md),
results in `reports/rebalancing/v1/`) compared full rebalancing, partial adjustment, a no-trade band and PPO, with
PPO meeting its improvement rule in 0 of 18 comparisons. A check of its weekly output showed that selecting the band
width by Sharpe alone admitted a degenerate rule: a band as wide as a position never opens one, and the selected ETF
LightGBM band held 3% of its target exposure, with a return of exactly zero in 359 of 408 weeks. The second design
adds the exposure constraint, two rules that stay fully invested by construction, a pooled estimand and paired
intervals. It was written after the first test-span results were known, so it is a second iteration on a span that
had been looked at once.

**Distributed training.** The same PPO script runs in one process or under `torchrun`. On one machine, one seed
of one case took 91 s in one process and 56 s in eight, with identical parameters, weekly actions and test metrics
(`v1/timing.csv`, `v1/distributed_parity.csv`).

## Part 3. Where the cost drag comes from (`reports/diagnostics/`, `reports/horizon/`)

Part 2 was first read as evidence that the forecasts are short-lived, so that a position that is not refreshed
loses its edge. That reading was an inference, and the plan for this part
([`design/label_horizon_plan.md`](design/label_horizon_plan.md), committed before any number below) stated what
would contradict it. The diagnostics did contradict it, and the explanation was changed.

<img src="figures/figure3.png" alt="Left: mean rank IC of each signal with the one-week return up to 12 weeks later. Middle and right: annual turnover and net Sharpe ratio of ridge and LightGBM fitted to 1-, 4- and 13-week returns, with 12-1 momentum as a dashed reference." width="100%">

**Figure 3 | Decay and label horizon.** Left, mean rank IC of the week-t prediction with the one-week return j weeks later, for the Part 1 predictions. Middle and right, annual turnover and net Sharpe ratio at 5 bps when ridge and LightGBM are fitted to 1-, 4- and 13-week forward returns (1 week is Part 1); the dashed line is 12-1 momentum. Full out-of-sample span of Part 1. Drawn by [`figures/make_figure3.py`](figures/make_figure3.py).

**Step A. Diagnostics of the Part 1 predictions** (no refitting; `scripts/11_signal_diagnostics.py`)

| Diagnostic | ETFs | Industries |
|---|---|---|
| Rank IC at lag 0 → 1 → 12 weeks, ridge | 0.033 → 0.023 → 0.022 | 0.039 → 0.036 → 0.022 |
| Rank IC at lag 0 → 1 → 12 weeks, LightGBM | 0.037 → 0.026 → 0.027 | 0.040 → 0.033 → 0.020 |
| Rank IC at lag 0 → 1 → 12 weeks, 12-1 momentum | 0.035 → 0.036 → 0.032 | 0.038 → 0.037 → 0.030 |
| One-week rank autocorrelation of predictions: models / momentum | 0.58–0.67 / 0.96 | 0.74–0.84 / 0.97 |
| Quintile returns in order (adjacent pairs out of 4) | 3–4 | 4 |
| Breakeven one-way cost, full sample: models / momentum | 6.9–7.5 bps / 14.1 bps | 10.9–12.1 bps / 29.4 bps |
| Alpha vs market, size, value: models (per year, Newey-West t) | −3.0% to −3.2% (t −0.8 to −1.1) | 6.8% to 7.1% (t 3.7 to 3.9) |
| Alpha after adding same-universe 12-1 momentum | −3.1% to −3.3% (t −1.1 to −1.2) | 1.1% to 1.5% (t 0.9 to 1.3) |
| Loading on same-universe momentum (R²) | 0.20–0.47 (0.32–0.46) | 0.65–0.73 (0.66–0.69) |

1. **The predictions are not short-lived.** A 12-week-old model prediction keeps 50–74% of the IC of a fresh
   one. The short-lived part is the step from lag 0 to lag 1 (7–30% of the IC); after that the decay is slow.
2. **The models are mostly momentum plus a fast component.** On industries, a regression on the factors
   and the same-universe momentum portfolio explains two thirds of the variance of the model portfolios, and the alpha left after it is not distinguishable
   from zero. Model rankings reshuffle far more from week to week than momentum's (autocorrelation 0.58–0.84
   against 0.96–0.97), which is where the extra turnover comes from.
3. **This is what Part 2 measured.** A rule that trades less keeps the persistent, momentum-like part and drops
   the fast part; at 5 bps the fast part earns about what it costs to trade.
4. **The ETF long-short portfolios carry market exposure.** Their market beta is 0.35–0.44 (long equities, short
   bonds and commodities much of the time), and their alpha is negative and not significant. The Part 1 ETF
   Sharpe ratios are therefore not market-neutral numbers.

**Step B. Longer label horizons** (`scripts/12_label_horizon.py`; the one-week run reproduces Part 1 exactly)

| Dataset | Label | Rank IC vs one-week return (ridge / LightGBM) | Turnover / yr | Net Sharpe at 5 bps | Mean difference from 1 week (95% CI) |
|---|---|---|---|---|---|
| ETFs | 1 week | 0.033 / 0.037 | 94× / 105× | 0.15 / 0.15 | — |
| ETFs | 4 weeks | 0.026 / 0.036 | 70× / 74× | −0.02 / 0.04 | −0.14 (−0.44, +0.18) |
| ETFs | 13 weeks | 0.010 / 0.031 | 76× / 65× | −0.33 / −0.04 | −0.33 (−0.73, +0.08) |
| Industries | 1 week | 0.039 / 0.040 | 63× / 77× | 0.31 / 0.34 | — |
| Industries | 4 weeks | 0.035 / 0.035 | 61× / 69× | 0.22 / 0.30 | −0.06 (−0.17, +0.04) |
| Industries | 13 weeks | 0.034 / 0.034 | 49× / 52× | 0.18 / 0.22 | −0.12 (−0.27, +0.02) |

Under the reading rule fixed in advance, a longer label does not keep more net performance: both primary
intervals (4 weeks) include zero and both point estimates are negative. With a 4-week label turnover falls by 4–30%,
still more than twice momentum's, and the IC against the one-week return falls with it. The conclusions are the same with mean
blocks of 4 and 16 weeks and on the Part 2 test span alone (`horizon_pooled.csv`).

**What the three parts say together.** The price-based models rank returns out of sample, but what they add to
12-1 momentum is a fast component that does not pay for its turnover, and three ways of slowing them down
(rebalancing rules, a learned policy, longer labels) leave net performance statistically unchanged or lower.
On these features and universes the supported choice is plain momentum; a better result would need information
that momentum does not already contain, not a different model or trading rule on the same prices. Part 4 tests
one set of such information.

## Part 4. Features beyond past prices (`reports/nonprice/`)

**Question.** Does information that is not a function of the assets' own past prices add to the price-based
models? The feature list, availability dates, estimand and reading rule were written to
[`design/nonprice_features_plan.md`](design/nonprice_features_plan.md) and committed before the new data were
downloaded. The test weeks are the Part 1 weeks, so the price-based results on them were already known; the
new columns had not been looked at.

| Dataset | Feature | Definition | Used from |
|---|---|---|---|
| Industries | `log_bm` | log of sum of book equity / sum of market equity, annual | July of the year, for 12 months |
| Industries | `log_bm_timely` | `log_bm` minus the industry's log return since the previous December | same |
| Industries | `log_size` | log of average firm size, monthly | after the end of the following month |
| Industries | `firm_growth_12m` | 12-month change in the log number of firms | same |
| Industries | `breadth_63d` | 63-day equal-weighted minus value-weighted return | signal date |
| ETFs | `carry_12m` | cash distributions over the last 252 trading days / price | signal date |
| ETFs | `carry_12m_in_class` | `carry_12m` minus the mean of its asset class | signal date |

The industry fields come from the monthly file of the same Kenneth French library; carry comes from the Yahoo
files already used. A missing value is set to the middle rank, so the fitted and tested rows are exactly the
Part 1 rows (the price-only refit reproduces the Part 1 weekly returns to 1e-10). Every feature passed the
coverage rule: at most 0.4% of rows are missing (`coverage.csv`).

<img src="figures/figure4.png" alt="Two panels: the change in net Sharpe ratio from adding the new features, with intervals that include zero on both datasets; and the alpha after momentum with and without the new features, all intervals including zero." width="100%">

**Figure 4 | Adding features beyond past prices.** **a**, Net Sharpe ratio at 5 bps of the model with price and
new features minus the model with price features only, with paired stationary-bootstrap 95% intervals.
**b**, Annual alpha of the net long-short return after market, size, value and the 12-1 momentum portfolio of
the same universe, with Newey-West 95% intervals; open markers use price features only, filled markers add the
new features. Drawn by [`figures/make_figure4.py`](figures/make_figure4.py).

| Dataset | Features | Rank IC (ridge / LightGBM) | Turnover / yr | Net Sharpe at 5 bps | Alpha after momentum, % / yr (t) |
|---|---|---|---|---|---|
| ETFs | Price | 0.033 / 0.037 | 94× / 105× | 0.15 / 0.15 | −3.1 (−1.1) / −3.3 (−1.2) |
| ETFs | Price + new | 0.029 / 0.044 | 90× / 99× | 0.15 / 0.21 | −3.7 (−1.3) / −3.1 (−1.0) |
| ETFs | New only | −0.005 / 0.029 | 19× / 45× | −0.06 / 0.03 | −2.4 (−0.8) / −3.6 (−1.2) |
| Industries | Price | 0.039 / 0.040 | 63× / 77× | 0.31 / 0.34 | 1.1 (0.9) / 1.5 (1.3) |
| Industries | Price + new | 0.039 / 0.041 | 64× / 72× | 0.32 / 0.36 | 0.7 (0.6) / 1.5 (1.4) |
| Industries | New only | 0.015 / 0.014 | 27× / 49× | 0.07 / −0.12 | −2.5 (−2.2) / −3.7 (−3.2) |

**Primary estimand** (mean over ridge and LightGBM of the net Sharpe difference, price + new minus price, 5 bps,
`pooled.csv`): ETFs **+0.03** (95% CI −0.12 to +0.19); industries **+0.02** (−0.05 to +0.09).

Under the reading rule fixed in advance, the new information does not add to the price-based models on either
dataset, and there is no edge beyond momentum: no alpha after the momentum control has a t-statistic above 1.5.

What the secondary numbers show:

1. **The new features carry little on their own.** Sorting on any single one gives a weekly rank IC between
   −0.006 and +0.003 and a net Sharpe between −0.16 and +0.07, with every interval including zero
   (`results.csv`). Models fitted to the new features alone are below the price models on industries (mean
   difference −0.34, CI −0.56 to −0.13) and not distinguishable on ETFs (−0.16, −0.63 to +0.30).
2. **What the new-only industry models do predict is again momentum.** Their returns correlate 0.68–0.77 with
   the momentum portfolio, because `log_bm_timely` and `breadth_63d` contain recent returns; after the momentum
   control their alpha is negative.
3. **The models use the features, without a gain.** LightGBM gives the new features 26% of total gain on
   industries and 16% on ETFs; the ridge slopes on `log_bm_timely`, `breadth_63d` and `carry_12m` keep one sign in
   91–100% of refits (`feature_weights.csv`).
4. **Placebo.** With the new features reassigned across assets within each week, the Sharpe difference is
   −0.01 on average for ridge on industries (20 seeds, −0.04 to +0.04) and −0.06 on ETFs (−0.16 to +0.01). For
   LightGBM it is −0.03 on industries and −0.28 on ETFs (3 seeds each): on the small ETF panel, uninformative
   columns by themselves lower the tree model's result, so the placebo is not centred on zero there as the plan
   expected. The real features sit above these placebo values but, as the primary intervals show, not above
   the price-only models.
5. **Timing check.** Lagging the annual field a further 12 months and the monthly fields a further 3 months
   gives −0.02 (−0.10 to +0.05) on industries.
6. **Stability.** The primary difference is inside its interval at 0, 2, 5 and 10 bps, with mean blocks of 4
   and 16 weeks, and in both halves of the industry sample. On ETFs it is +0.19 (−0.02 to +0.41) in the first
   half and −0.08 (−0.28 to +0.14) in the second; LightGBM alone is above zero in the first half (+0.38, +0.04
   to +0.72), and the sign reverses in the second.

**What the four parts say together.** Neither a different trading rule, a different label, nor publicly
available industry fundamentals and ETF carry moves these models away from 12-1 momentum after costs. On
portfolios this coarse and at a weekly horizon, the cross-section of public information is small; the test of
the pipeline on finer data (single stocks with point-in-time fundamentals) is outside what public sources allow.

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
   - It is not look-ahead: weights made 12 months older still give 2.31.
   - It is before costs, and 94% of the weight is in predictors built as equal-weighted portfolios of stocks, where small stocks
     count as much as large ones and trading costs are highest.
   - On the 22 value-weighted predictors alone, the Sharpe ratio is **0.69 against 0.44**.

   This is a statement about gross returns of research portfolios. It is not evidence of a tradable strategy: Chen and Velikov
   (2023) find that the average anomaly's expected return is about 4 bps a month after effective spreads and
   post-publication decay.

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
3. **Most of the gross result is short-term reversal.** The LightGBM score has a mean weekly rank correlation of 0.65 with one-week
   reversal. Holding the same positions one week later cuts its gross Sharpe ratio from 4.33 to 1.55 for 1975 to 2000 and from 0.62
   to 0.42 for 2001 to 2025.
4. **The H1 pass comes mainly from the early period.** Stocks minus industries is 2.55 (1.66 to 3.43) for 1975 to 2000 and 0.29
   (−0.04 to 0.61) for 2001 to 2025, so it is not established after 2001. Valuing positions at quote midpoints leaves the gross
   result unchanged from 1993. NYSE quotes are absent before then, so closing-price bounce is not ruled out for 1975 to 1992.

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
| T2: Sharpe ratio under the slow rule | +0.15 | −0.22 to 0.52 | −0.30 to 0.60 | includes zero |
| T3: T2 minus 12-1 momentum under the same rule | +0.08 | −0.27 to 0.41 | −0.35 to 0.49 | includes zero |

| Per week, 2001–2025 | Return before costs (bps) | Spread cost (bps) | Net return (bps) | Turnover a year | Net Sharpe |
|---|---|---|---|---|---|
| Ridge, weekly 20/20 | 16.2 | 14.2 | 1.1 | 119 | 0.03 |
| Ridge, slow rule | 7.3 | 2.3 | 4.0 | 19 | 0.13 |
| LightGBM, weekly 20/20 | 17.7 | 13.4 | 3.4 | 113 | 0.11 |
| LightGBM, slow rule | 8.6 | 2.7 | 4.9 | 22 | 0.16 |

1. **The saving in cost is matched by the loss in return.** The slow rule removes about 80% of the spread cost and more than
   half of the return before costs. The net return rises by 1.5 to 2.9 bps a week, and that difference is not distinguishable
   from zero.
2. **In large stocks since 2001, weekly rebalancing was not losing.** Its net Sharpe ratio is 0.03 and 0.11. The Stage 2 loss
   comes from the years before 2001, when the same book paid 85 to 90 bps a week in spreads against 59 to 72 earned, and from
   smaller stocks.
3. **The models are not ahead of simple signals.** Under the same rule one-week reversal has a net Sharpe ratio of 0.17 and
   12-1 momentum 0.07, against 0.13 and 0.16 for the models. In this universe the rank IC is 0.018 to 0.020 for the one-week
   signal and 0.016 to 0.017 for the four-week signal.
4. **The sample cannot tell a small positive return from none.** With 1,303 weeks the standard error of a Sharpe ratio is
   about 0.20, so a true value of 0.4 would be called positive about one time in three. An interval that includes zero is not
   evidence of no return; values up to 0.60 are compatible with the data.

**Reported, not tested** (`reports/breadth/stage3_*.csv`). All 36 cells of the grid of entry, exit, signal length and universe
are listed; the mean net Sharpe ratio of the two models is positive in 35 and ranges from −0.08 to 0.24, and no cell replaces
the rule above. The break-even multiple of the spread cost is 2.7 to 2.8. On the 97% of traded weight with a closing quote on
the entry day, the quoted half-spread that day was 6.1 bps against 6.2 charged. For a book of $100 million a leg the median
order is 0.03% of the stock's daily dollar volume. With entry one trading day later the net Sharpe ratios are 0.09 and 0.13.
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
| **Realized half-spread, fills minus all executions** | **+0.04 bps** | **−0.03 to +0.11** | **Not more adversely selected** |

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

## How this compares with published work

Each line sets a number measured here beside a published result. The samples, horizons and methods differ, so the comparison
is of direction and size, and nothing here replicates those papers.

| Measured here | Published |
|---|---|
| The stock models are mostly one-week reversal | Nagel (2012, *Review of Financial Studies*) uses reversal strategies as a proxy for the returns of liquidity providers. Gu, Kelly and Xiu (2020, *RFS*) find that machine-learning methods agree on the same dominant signals: variations on momentum, liquidity and volatility |
| Weekly trading: Sharpe 1.98 before costs, −1.16 after | Avramov, Chordia and Goyal (2006, *Journal of Finance*): reversal profits are largest in high-turnover, low-liquidity stocks and smaller than likely transaction costs |
| Trading slowly saves the cost and gives up the return | Novy-Marx and Velikov (2016, *RFS*): few anomalies with monthly turnover above 50% keep a significant net spread, and a buy/hold spread is the most effective mitigation. Gârleanu and Pedersen (2013, *JF*): the optimal policy trades partially toward its aim and gives more weight to signals that decay slowly |
| Large stocks: Sharpe before costs 2.7–3.5 before 2001, 0.5–0.6 after | Chordia, Subrahmanyam and Tong (2014, *Journal of Accounting and Economics*): returns to prominent anomalies roughly halved after decimalization |
| Published predictors keep 50% of their return | McLean and Pontiff (2016, *JF*): a decline of about 58% after publication |
| Before costs the smallest stocks look best; after costs they are worst | Hou, Xue and Zhang (2020, *RFS*): with NYSE breakpoints and value weights 65% of 452 anomalies fail the 1.96 hurdle, and 96% of those built on trading frictions. Avramov, Cheng and Metzker (2023, *Management Science*): machine-learning profits come mainly from stocks that are hard to arbitrage and fall further with trading costs |
| Net Sharpe 0.15, not distinguishable from zero | Chen and Velikov (2023, *Journal of Financial and Quantitative Analysis*): the average anomaly earns about 4 bps a month after effective spreads and post-publication decay. Harvey, Liu and Zhu (2016, *RFS*): a new factor should clear a t-ratio of 3.0 |
| A passive quote loses more with 10 ms of latency | Baron, Brogaard, Hagströmer and Kirilenko (2019, *JFQA*): differences in relative latency explain much of the difference in performance among high-frequency traders |

**One reading, not tested here.** Reversal (Part 7), passive quoting (Part 8) and selling variance (Part 9) are three ways of
selling liquidity or insurance: a premium on average and large losses in stress. Nagel (2012) finds that the return to
reversal rises with the VIX.

## What this study does not have

These are inputs this study lacks. They are listed as limits of the evidence, with the source of each statement.

| Input | Here | Elsewhere | Source |
|---|---|---|---|
| Execution | Every trade pays half the quoted spread at the close | Frazzini, Israel and Moskowitz (working paper) estimate, from about $1.7 trillion of live institutional trades in large liquid stocks, costs an order of magnitude below those of academic cost models | Literature |
| Side of the spread | Pays it | A market maker earns it, and depends on speed and fees | Part 8; Baron et al. (2019) |
| Information | Daily prices and annual or quarterly accounts | Intraday data, analyst forecasts and other data not in prices | Literature; in Stages 2 and 3 the accounting features move the net Sharpe ratio up, descriptively |
| Number of signals | One forecast, traded alone | Many signals combined, so that trades offset | Stage 1: the Sharpe ratio rises from 0.80 to 0.93 between 16 and 32 predictors |
| Cost in the model | Forecast first, trade second | Trading cost inside the objective (Jensen, Kelly, Malamud and Pedersen, *RFS*) | Literature |
| Borrow | A flat 50 bps a year, with availability not checked | Stock-by-stock borrow quotes | Assumption |
| Feedback | One 25-year history with low power | Daily results across many live positions | The power calculation of Stage 3 |

Capital is not among them. At $100 million a leg the median order is 0.03% of a stock's daily dollar volume, so for a small
book the binding inputs are information and execution, not capacity.

## Verification

- **Stage 3:** the three test statistics were recomputed with separate dense-array code that shares no function with the rule or
  the accounting, and agree to the five decimals stored (`scripts/25b_breadth_stage3_recompute.py`). The week-by-week identity of
  the return and cost decomposition holds to 4.4e-16.

- **Linux recomputation:** Parts 7, 8 and 9 were rerun in a Linux container on the same arm64 machine. Of 97 report files, 85 are
  byte-identical, ten differ by at most 8.4e-11, and two differ only in recorded run time (`design/deviations.md`, item 33).
  With Stage 3 added, the full suite there has 133 tests passing and 4 skipped.
- **Tests:** 30 pytest tests on synthetic data (`tests/`), plus 27 for the C++ kernels, 8 for the Part 5
  optimizer and 8 for the Part 6 parser, described below. Eight check the engine: features use no future
  prices, the target spans exactly entry → exit, purging works, pure noise gives no skill, a planted lagged
  signal is found, and the long-short accounting is correct. Ten check the rebalancing rules: cost and
  borrow accounting, that the neutral parameter of each rule returns the Part 1 targets, that both legs stay
  full and disjoint, that a rule cannot see later predictions, and that the degenerate band is caught. Seven check the
  label horizon: the target spans entry to the exit of the last label week, predictions do not move when every
  price after the signal date is rewritten, and a purge that ignored the label length is shown to leak. Five
  check the non-price features: annual and monthly values are not used before their availability dates, a
  missing value is neutral and removes no row, and logging the refits does not change predictions. Nine
  more run when the data or cached targets are present: full rebalancing reproduces `reports/ls_weekly.csv`
  to 1e-12 for all six cases, the PPO state uses only completed weeks, and the book-to-market and carry
  features match a direct calculation from the raw files.
- **Regeneration:** after the rebalancing code was merged, the Part 1 weekly returns and all five first-design
  result files were regenerated byte for byte.
- **Code review:** a structured review by lens (timing and look-ahead, walk-forward, accounting, statistics,
  data) found two material errors, both fixed before the reported run: a placebo that reused one permutation
  across refits and an alpha regression that did not subtract the risk-free rate. Three lower-priority issues were
  also fixed. All five changes are in `design/deviations.md`.
- **Independent recomputation:** `scripts/06_recompute_check.py` recomputes the mean IC, Newey-West t, hit rate,
  gross and net Sharpe, net return and turnover for all eight dataset-signal pairs from the saved weekly series,
  with formulas written separately from the package. The largest difference from the reported values is 1.4e-14
  (`reports/recompute_check.csv`). It also redraws the Sharpe bootstrap with 20 seeds: whether the CI excludes
  zero does not depend on the seed for any signal (`reports/bootstrap_seed_sensitivity.csv`).
- **Data quality:** `reports/data_quality.json` covers calendar gaps, split and dividend adjustments, and
  large moves; every outlier traced to a real market event.
- **C++ kernels:** two interpreted loops of the project, the index walk of the stationary bootstrap and the
  week-by-week accounting of the rebalancing rules, are also written in C++17 (`native/qmb_kernels.cpp`, called
  from NumPy through `ctypes` in `src/qmb/native.py`). The Python code stays the reference, and the bootstrap's
  random numbers are still drawn by NumPy in the same order, so both versions resample the same weeks. The kernels
  reproduce the eight published Sharpe intervals to 2.2e-15 and the weekly accounting of full rebalancing, partial
  adjustment and the no-trade band on all six test spans to 8.9e-16 (252,000 values, `reports/native/parity.csv`).
  On the machine that produced `reports/native/timing.csv` they run 13 to 52 times faster. They are compiled without
  `-ffast-math` and with `-ffp-contract=off`, and `tests/test_native.py` adds 27 tests that run in continuous
  integration.
- **Optimizer:** `tests/test_optimizer.py` checks that the Ledoit–Wolf estimate equals scikit-learn's to 1e-15,
  that every solution meets the constraints, that with negligible risk aversion the book is the best and worst
  name and with high risk aversion the closed-form mean-variance portfolio, that a higher penalty trades less,
  that Σ and α use only weeks completed by the signal date, and that the accounting and the selection rule follow
  the plan. `scripts/16_portfolio_optimizer.py` stops unless its full-rebalancing series equals Part 2's published
  one to 1e-12, and draws its bootstrap paths with the C++ index kernel.
- **Breadth:** `tests/test_breadth.py` (13 tests) covers the stock panel, delisting, universe, spread estimators and stock-level
  accounting for Stage 2, whose accounting matches `engine.portfolio`. `tests/test_breadth_factors.py` (9 tests) covers eligibility by
  publication date, random portfolios, the slope of independent and of identical bets, and the long-only weights.
- **Slow trading (Stage 3):** `tests/test_breadth_stage3.py` has 8 tests: ranks and ties, the four-week signal and its restart
  after a gap, entry at the buy threshold and exit only past the hold threshold, the sale of a stock without a signal, equality with
  the Stage 2 book when the band is closed, a flip charged on twice the weight, and a trade log that matches the accounting.
- **Market-making simulator:** `tests/test_market_making.py` has 11 tests on message streams built by hand: orders ahead and behind,
  partial fills, replaced orders, executions through the price, latency, the position limit, hidden liquidity, shaded quotes and the
  measures. On each real day an independent ledger reconciles the simulator's cash, position and shares to the cent.
- **Pricing and hedging:** `tests/test_pricing.py` has 13 tests: known values, parity, Greeks against numerical derivatives,
  Monte Carlo and finite differences against the closed form, the Heston limit and skew, the variance scheme's moments and
  the hedge accounting. The numbers quoted for Part 9 are checked against `reports/pricing/`.
- **ITCH parser:** `tests/test_itch.py` builds message streams byte by byte from the ITCH 5.0 specification and
  checks the book, the signs, the time-weighted spread and depth, the one-second midpoint grid, a locked book, the
  failure checks and the cost arithmetic. On both sample days every message the parser reads had its specified
  length, every execute, cancel, delete and replace matched an earlier order, no price level went negative, and
  the book never crossed (`reports/tick/checks.csv`).

## Limitations

- **Survivorship and selection bias.** The ETF universe is today's 30 surviving funds; no fund can drop out.
- **Execution.** Prices are Yahoo's consolidated opens. Some crisis-day opens may not have been tradable at
  size. Industry portfolios are not tradable, so their costs are hypothetical.
- **No capacity or market-impact model.** Part 6 measures the cost of small marketable orders on NASDAQ on two
  days only. Borrow cost is a flat 50 bps a year.
- **Weekly horizon, coarse information.** The only non-price inputs are industry-level book-to-market, size
  and firm counts and ETF distributions (Part 4). No firm-level fundamentals, options or intraday data.
- **Vintage of the industry fields.** The Kenneth French files are the current vintage, not point-in-time;
  the availability lags of Part 4 reduce but do not remove revisions and backfilled book values.

## Reproduce

```bash
pip install -r requirements.txt
python3 scripts/01_download.py      # Yahoo (yfinance) + Ken French files into data/raw (git-ignored)
python3 scripts/02_check_data.py
python3 native/build.py             # optional: C++ kernels (any C++17 compiler); tests build them if absent
python3 -m pytest tests -q
python3 scripts/03_backtest.py      # ~35 min on a 32-core machine
python3 scripts/04_placebo.py && python3 scripts/04_placebo.py --summary
python3 scripts/05_figures.py
python3 scripts/06_recompute_check.py   # reads reports/ only

# Part 2
python3 scripts/07_build_targets.py     # weekly targets of the six cases into tmp/rebalance
pip install -r requirements-ppo.txt     # PyTorch, only for the PPO policy
scripts/run_ppo.sh single 2>&1 | tee tmp/rebalance/ppo_single.log    # timing check: one process
scripts/run_ppo.sh matched 2>&1 | tee tmp/rebalance/ppo_matched.log  # timing check: eight processes
scripts/run_ppo.sh main                 # 5 seeds x 6 cases, 8 processes
python3 scripts/09_rebalancing_rules.py # all rules, cost grid, paired intervals (about 30 s)
python3 scripts/10_ppo_v1_evaluate.py   # first-design tables, parity check and timing
python3 figures/make_figure2.py

# Part 3
python3 scripts/11_signal_diagnostics.py                     # decay, quintiles, breakeven cost, attribution
for h in 1 4 13; do for s in ridge lgbm; do for d in etf french; do
  python3 scripts/12_label_horizon.py fit --dataset $d --signal $s --horizon $h   # LightGBM on industries: ~16 min each
done; done; done
python3 scripts/12_label_horizon.py summarize
python3 figures/make_figure3.py

# Part 4
scripts/run_nonprice.sh                 # coverage, all fits, summary (about 1.5 h; LightGBM on industries dominates)
python3 figures/make_figure4.py
python3 figures/make_overview.py
python3 figures/make_figure5.py

# Limits (descriptive)
python3 scripts/14_limits.py
python3 figures/make_limits.py

# C++ kernels: parity with the Python reference and timing on this machine
python3 scripts/15_native_kernels.py

# Part 5 (needs the Part 2 targets in tmp/rebalance)
python3 scripts/16_portfolio_optimizer.py  # six cases in parallel, about 5 min on 6 cores

# Part 6: streams about 17 GB of NASDAQ ITCH files through the C++ parser; nothing is stored
python3 native/build.py
python3 scripts/17_tick_costs.py

# Part 7, Stage 1: downloads the public predictor returns
python3 scripts/21_breadth_factors.py --step0 && python3 scripts/21_breadth_factors.py
python3 scripts/21b_breadth_audit.py

# Part 7, Stage 2: needs your own WRDS subscription; data stay in WRDS_DATA_DIR, outside the repository
WRDS_USERNAME=<your_username> WRDS_DATA_DIR=<folder> python3 scripts/22_wrds_download.py
WRDS_DATA_DIR=<folder> python3 scripts/23_breadth_step0.py
WRDS_DATA_DIR=<folder> python3 scripts/24_breadth_stage2.py
WRDS_DATA_DIR=<folder> python3 scripts/24b_breadth_stage2_audit.py
WRDS_DATA_DIR=<folder> python3 scripts/25_breadth_stage3.py --check     # reproduces Stage 2; no Stage 3 statistic
WRDS_DATA_DIR=<folder> python3 scripts/25_breadth_stage3.py --run       # refuses to run twice
WRDS_DATA_DIR=<folder> python3 scripts/25b_breadth_stage3_recompute.py
python3 figures/make_stocks.py

# Part 8: streams five ITCH days (about 50 GB) through the C++ simulator; nothing is stored
python3 scripts/20_market_making.py --step0
python3 scripts/20_market_making.py --test

# Part 9: pricing and hedging checks (no data), then the VIX test (downloads the public Cboe history)
python3 scripts/18_pricing_hedging.py
python3 scripts/18b_fd_refinement.py   # follow-up: the two finite-difference checks on finer grids
python3 scripts/19_variance_premium.py --step0 && python3 scripts/19_variance_premium.py
```

Raw data are not redistributed: Yahoo data are for personal use, the Ken French files can be downloaded
from the library, and the NASDAQ ITCH sample files are read from NASDAQ's site; only per-ETF aggregates are kept.

To run the tests in a Linux container:

```bash
docker build -t walk-forward-backtest .
docker run --rm walk-forward-backtest
```

`./reproduce.sh` runs the same steps without Docker (`test` or `check`).

## License

Code is released under the MIT License (see `LICENSE`). Yahoo Finance, Kenneth French and NASDAQ data are not
covered and are not redistributed here.

**WRDS.** Wharton Research Data Services (WRDS) was used in preparing this repository's Part 7, Stage 2 and Stage 3 studies. This service and the
data available thereon constitute valuable intellectual property and trade secrets of WRDS and/or its third-party suppliers.
CRSP and Compustat data are used for academic research only and are not redistributed here.

**Use.** This is a non-commercial research project. The data and all derived outputs in this repository are used
for research only.

## Notes

Developed with an AI-assisted coding workflow. The research questions, analysis plans and interpretation of results
were led by the author.

## Layout

```
design/             preregistration.json and deviations.md (Part 1); rebalancing_v2_plan.md, rebalancing_v1_* (Part 2);
                    label_horizon_plan.md (Part 3); nonprice_features_plan.md (Part 4); portfolio_optimizer_plan.md (Part 5);
                    tick_costs_plan.md (Part 6); breadth_plan.md and breadth_stage3_plan.md (Part 7); the plans of Parts 8 and 9
src/qmb/            data.py (loaders), engine.py (schedule, features, walk-forward, portfolios), stats.py (metrics),
                    nonprice.py (Part 4 features), attribution.py (factor regressions); breadth.py, breadth_factors.py,
                    breadth_stage2.py, breadth_stage3.py (Part 7); pricing.py (Part 9)
src/qmb/rebalance/  cases.py (targets), env.py (accounting, simulator), rules.py (rank buffer, smoothing), ppo.py, splits.py,
                    optimizer.py (Part 5: Ledoit–Wolf, weekly convex problem)
native/             qmb_kernels.cpp (stationary bootstrap, portfolio accounting; C++17, C ABI), build.py; bindings in src/qmb/native.py;
                    itch_book.cpp (Part 6: NASDAQ ITCH 5.0 parser and order book); mm_sim.cpp (Part 8: market-making simulator)
scripts/            01 download · 02 data checks · 03 backtests + robustness · 04 placebo · 05 figures · 06 recompute check
                    07 targets · 08 PPO training · 09 rebalancing rules · 10 first-design evaluation
                    11 signal diagnostics · 12 label horizons · 13 non-price features · 14 limits
                    15 C++ kernels: parity and timing · 16 portfolio optimizer (Part 5) · 17 tick costs (Part 6)
                    18, 18b pricing and hedging · 19 variance premium (Part 9) · 20 market making (Part 8)
                    21, 21b published predictors · 22 WRDS download · 23, 24, 24b stocks · 25, 25b slow trading (Part 7)
tests/              synthetic-data tests of the engine and the rebalancing rules; test_native.py checks the C++ kernels;
                    test_optimizer.py checks the Part 5 optimizer; test_itch.py the Part 6 parser; test_breadth*.py Part 7;
                    test_market_making.py Part 8; test_pricing.py Part 9
reports/            result tables (CSV/JSON) and figures; reports/rebalancing/ (Part 2); reports/diagnostics/, reports/horizon/ (Part 3);
                    reports/optimizer/ (Part 5); reports/tick/ (Part 6); reports/breadth/ (Part 7); reports/market_making/ (Part 8);
                    reports/pricing/ (Part 9)
data/, tmp/         raw and clean data, caches, logs (git-ignored)
```
