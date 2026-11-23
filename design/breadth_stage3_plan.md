# Part 7, Stage 3: the same forecasts, traded with turnover control

Written on 2026-11-23, after the Stage 2 results and before any Stage 3 number was computed. Committed and hashed before the
Stage 3 code was run.

## What has already been seen

Stage 2 traded weekly forecasts by full rebalancing into the top and bottom 20%. In the Stage 2 universe the forecasts carry
ranking information (rank IC 0.042 to 0.048, above every placebo) and the book loses after costs (LightGBM gross Sharpe 1.98,
net −1.16, turnover about 116 times a year). The LightGBM score is highly rank-correlated with one-week reversal (0.65).

Stage 3 uses the same data. These Stage 2 outputs were seen before this plan was written and shaped it: net Sharpe by decade,
by size group (big −0.20, small −1.87), the half-cost scenario, the one-week-delay check and the gross result by era. Stage 3
is a prespecified comparison on a sample already examined, not an independent confirmation. Every setting below is fixed
before any Stage 3 result is computed, and none is tuned.

## Question

Among U.S. common stocks above the NYSE median size breakpoint in 2001 to 2025, how did the prespecified smoothing and buy/hold
rule change gross returns, trading costs and net Sharpe ratios relative to weekly 20/20 rebalancing of the same saved
forecasts? Under the Stage 2 cost assumptions, was the mean of the two model-specific net Sharpe ratios positive, and did it
exceed the net Sharpe ratio of 12-1 momentum traded by the same rule?

## Inputs, unchanged from Stage 2

- **Forecasts.** The saved out-of-sample predictions of the price-only ridge and LightGBM arms. No model is refit.
- **Timing.** The list is set after the close of the signal day. Trades are at the close of the next trading day. A position
  earns the return from that close to the next week's entry close; the return between signal and entry belongs to the old book.
- **Accounting.** `breadth.account`, unchanged: trades are the difference between the new target and the drifted position,
  charged on absolute traded weight; each leg is 100% of the same capital; a held stock with no return in a week is closed at
  zero return and at its cost. Turnover is the sum of absolute traded weight. The Sharpe ratio is the mean over the standard
  deviation of weekly long-short returns times √52, with no risk-free rate subtracted.
- **Costs.** The Stage 2 one-way cost at each signal date: half the 21-day mean closing quoted spread, the close-high-low
  estimate where quotes are missing, floor 1 bp, cap 200 bps; 50 bps a year of borrow on the short notional. Commissions,
  market impact, auction execution and borrow availability are not modeled.

## The primary rule

| Setting | Value | Where it comes from |
|---|---|---|
| Universe | Price of at least $5 and market value above the NYSE median at the signal date (the Stage 2 "big" group) | A liquidity proxy. Chosen after seeing that this group lost least in Stage 2. |
| Signal | Mean of the forecast's weekly percentile rank over the last 4 consecutive signal weeks | The researcher's choice of about one month. It is a conjecture that can fail: older forecasts must keep enough information to pay for the delay. |
| Band | Buy at the top 10%, hold until out of the top 50%; mirrored for shorts | Blitz and co-authors (2023) use buy 10, hold 50 on a monthly composite of short-term signals. Here it is applied weekly, so holding periods and turnover need not match theirs. |

**Exact steps, each signal week.**
1. A stock is *ranked* if it is in the universe and has a forecast. Its percentile rank is (position − 0.5) / n in ascending
   order of forecast, ties broken by permno.
2. A stock is *eligible* if it was ranked in this week and in each of the three scheduled signal weeks before it. A gap resets
   the count. Its signal is the mean of the four ranks.
3. Eligible stocks are ordered by signal, ties broken by permno. With N eligible, k_buy = max(1, round(0.10 N)) and
   k_hold = floor(0.50 N).
4. Long leg: stocks held long last week stay if they are eligible and in the top k_hold; stocks in the top k_buy enter. The
   short leg mirrors this from the bottom. The legs cannot overlap. A held stock that is not eligible is sold.
5. Each leg is equal-weighted and sums to 100%. A week with an empty leg holds nothing.

**Baseline for T1.** Same universe; signal is the current week's rank only; long the top and short the bottom
max(1, round(0.20 N)), rebuilt every week. This is the Stage 2 rule inside the big group.

**Period.** Positions are built week by week from the first out-of-sample week (July 1975), so the book in 2001 carries its
history. Statistics use weeks with signal dates from 1 January 2001 to the last week with a complete holding period. The
actual first and last dates and the number of weeks are reported. 1975 to 2000 is descriptive only.

## Mechanical checks (must pass before any test is read)

1. With the Stage 2 universe, a 1-week signal and 20/20, the code reproduces the Stage 2 weekly gross return, cost, borrow, net
   return, turnover and number of names of ridge, LightGBM and momentum to 1e-12.
2. The baseline for T1 reproduces the big-group rows of `stage2_by_size.csv` to the four decimals stored.
3. Synthetic tests: a stock enters at the buy threshold and leaves only past the hold threshold; a gap in eligibility forces a
   sale and restarts the four weeks; a long-to-short flip is charged on twice the weight.

A failure is a bug to fix or a discrepancy to record; no setting is changed to remove it.

## Tests

Statistics, on the weeks of the period:
- **T1, the trading rule.** Mean over the two models of (net Sharpe under the primary rule − net Sharpe under the baseline).
  It measures the joint effect of smoothing, a narrower entry and a wider hold. It does not apportion the Stage 2 loss.
- **T2, anything left.** Mean over the two models of the net Sharpe under the primary rule. It is not the Sharpe ratio of a
  portfolio holding both, and a positive mean does not show that each model is positive; both are reported separately.
- **T3, model against momentum.** T2 minus the net Sharpe of 12-1 momentum passed through the same steps 1 to 5. It compares
  implementations under one rule; it does not test whether the models add to a momentum portfolio.

**Intervals.** One paired stationary bootstrap over weeks (mean block 8, 50,000 draws, seed 0) resamples the weekly net
returns of all five books together; the books are built once, in time order, and are not rebuilt inside the bootstrap. Each
draw recomputes the three statistics. Two-sided percentile intervals at 95% and at 98⅓% (0.05/6 in each tail) are reported.
All three tests are read whatever the others show. A statistic is called positive only if the lower end of its 98⅓% interval
is above zero, and negative only if the upper end is below zero. Intervals with mean blocks of 4 and 16 are descriptive.

**Power.** With about 1,300 weeks the standard error of an annualized Sharpe ratio is near 0.20. Under that approximation the
chance that T2 is called positive is about 8% if the true value is 0.2, 35% at 0.4, 54% at 0.5 and 73% at 0.6. The study may
have limited power to detect modest positive net Sharpe ratios. The estimate and both interval ends are reported, including
the range of positive values compatible with the data. An interval that includes zero is not evidence of no return.

## Reported, not tested

- **Return and cost decomposition.** For each model, baseline and primary rule on the same weeks: gross return, spread cost,
  borrow cost and net return in bps per week, net volatility, net Sharpe, turnover, names per leg, largest weight. The change in
  net return equals the change in gross return plus the saving in spread cost plus the saving in borrow cost, checked week by
  week. The fixed path 1-week 20/20 → 1-week 10/50 → 4-week 10/50 is shown; the split depends on that order.
- **Reversal benchmark.** One-week reversal passed through the same steps, next to the two models and momentum.
- **Rank IC in the big universe** of the 1-week and 4-week signals against the holding-week return.
- **Grid, all 36 cells whatever their sign.** Buy 10% or 20%; hold 20%, 30% or 50%; signal over 1, 4 or 13 weeks; universe
  NYSE 50% breakpoint or NYSE 20% breakpoint (the Stage 2 universe). No cell replaces the primary rule.
- **Costs.** Break-even spread multiplier per model, (mean gross − mean borrow) / mean spread cost; net Sharpe at 0.5 and 2
  times the spread cost and at 200 bps a year of borrow; share of traded weight charged from quotes, from the range estimate
  and at the floor or cap, by decade and leg; on trades with a valid closing quote on the entry day, the charge at the signal
  date against the quoted half-spread on the entry day; share of traded weight from names entering or leaving and from
  re-weighting; for a book of $100 million per leg, each order as a share of the stock's mean daily dollar volume over the 20
  days to the signal (median and 95th percentile; a liquidity diagnostic, not a capacity estimate).
- **Other.** The same rule on the price-and-accounting forecasts; 1975 to 2000; positions valued at quote midpoints from 1993;
  entry and the next rebalance both delayed by one trading day, by era (this also ages the signal, so it cannot isolate
  closing-price bounce); alpha against market, size, value and momentum with the Stage 2 factor files.

## Reading

Each of T1, T2, T3 is read on its own as positive, including zero, or negative, on the 98⅓% interval.

| Result | Statement it supports |
|---|---|
| T1 positive | In big stocks since 2001 the rule raised the mean net Sharpe of the two models relative to weekly full rebalancing. |
| T2 positive | Under these cost assumptions the mean net Sharpe of the two models was positive in this sample. |
| T2 includes zero | The data are not precise enough to say whether the mean net Sharpe is positive; the compatible range is reported. |
| T2 negative | Under these cost assumptions the mean net Sharpe was negative even with turnover control. |
| T3 positive | Under one trading rule the models did better than 12-1 momentum, whether or not either made money. |
| T1 includes zero or negative | The Stage 2 loss in big stocks is not changed by this rule. T2 and T3 are still read. |

Every statement is about historical performance under this cost model, on a sample already examined. None is a claim that a
given amount of capital could have been traded, and none describes a deployable strategy.

## Not done here

No refit, no new feature, no optimizer, no impact model, no stock-level borrow data. A cost-aware training objective would be
a separate study with its own plan.
