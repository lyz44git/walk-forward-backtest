# Part 9, is the price right and what does the hedge cost: plan written 2026-11-22, before any of its code is run

## Question

Parts 1 to 8 trade the ETFs themselves. Part 9 prices and hedges an option on one of them.

1. **Price.** Do three independent methods give the same price and the same sensitivities for the same contract?
2. **Hedge.** How large is the error of a hedge that is adjusted only now and then, and what does adjusting it more often
   cost at the spread Part 6 measured?
3. **Premium (one empirical test).** Has the variance implied by index options exceeded the variance that followed?

Questions 1 and 2 need no market data: they are checked against known results, with tolerances fixed here. Question 3 uses
data, with its test fixed here.

## What is and is not known when this is written

No code of this part exists and none has been run. The VIX history has not been downloaded. The SPY series is the one already
in the repository (29 January 1993 to 6 November 2026) and its returns were used in Parts 1 to 5; its realized variance has
not been computed against the VIX. The literature finds that implied variance exceeds realized variance on average for
equity indexes (Carr and Wu 2009; Bollerslev, Tauchen and Zhou 2009), so a positive premium is the expected result.

## A. Pricing (fixed)

**Contracts.** European calls on an asset paying no dividend, with spot 100, rate 4%, strikes 90, 100 and 110 and maturities
0.25 and 1 year: six contracts. Puts by parity.

**Black-Scholes, volatility 20%.**

| Method | Detail | Passes if |
|---|---|---|
| Closed form | Black and Scholes (1973) | Reference |
| Monte Carlo | Exact terminal distribution, antithetic pairs, 1,000,000 paths, seed 0 | Within 4 standard errors of the reference for every contract |
| Finite differences | Crank-Nicolson in the log price, strike on a grid node, two implicit half-steps at the start (Rannacher 1984); grids of 100, 200, 400 and 800 space steps with time steps in proportion | Error below 1e-4 on the finest grid, and observed order of convergence of at least 1.8 between successive grids |

**Sensitivities.** Delta, gamma and vega from the closed form against finite differences (read from the grid) and Monte Carlo
(pathwise for delta and vega, a central difference with common random numbers for gamma). Pass: within 1e-3 for finite
differences and within 4 standard errors for Monte Carlo, for every contract.

**Heston (1993), one parameter set:** mean reversion 2, long-run variance 0.04, volatility of variance 0.5, correlation −0.7,
initial variance 0.04.

| Method | Detail | Passes if |
|---|---|---|
| Characteristic function | The formulation of Albrecher, Mayer, Schoutens and Tistaert (2007), numerical integration | Reference; with volatility of variance near zero it must return the Black-Scholes price to 1e-6 |
| Monte Carlo | Quadratic-exponential scheme of Andersen (2008), 100 steps a year, 1,000,000 paths, seed 0 | Within 4 standard errors of the reference for every contract |

The implied volatilities of the six Heston prices are reported, to show the skew the parameters produce.

A failed check is reported as failed, with the error found; a tolerance is not widened after the fact.

## B. Hedging (fixed)

**Position.** Short one call, strike 100, maturity 0.25 year, hedged with the underlying at the Black-Scholes delta, 200,000
simulated paths, seed 0.

**B1. Discrete hedging under Black-Scholes.** Rebalancing 13, 26, 63, 126, 252 and 504 times over the option's life. Theory:
the standard deviation of the hedging error is close to sqrt(pi/4) × vega × volatility / sqrt(N) (Boyle and Emanuel 1980;
Derman and Kamal 1999). **Passes if** the log-log slope of the standard deviation on N is between −0.55 and −0.45, and the
level at N = 63 is within 10% of the formula.

**B2. Transaction costs.** A proportional cost on each trade in the underlying, in two scenarios: 0.6 bps, the half-spread
Part 6 measured for the ETFs on two days, and 5 bps, the cost assumed in Parts 1 to 5. For each N, the mean cost and the
standard deviation of the result after costs, as shares of the option's premium. Check: the mean cost against the
volatility adjustment of Leland (1985), **within 15%** wherever his adjustment is below one. Reported: the N at which the
standard deviation after costs is smallest in each scenario. The 0.6 bps is a cost of trading the underlying; the option's
own spread is not measured anywhere in this repository.

**B3. A wrong model.** The same Black-Scholes hedge when prices follow the Heston parameters of section A. Reported: mean and
standard deviation of the hedging error against B1 at the same N. No test.

## C. Implied against realized variance (fixed)

- **Data.** The VIX close from Cboe's public history. SPY adjusted closes already in the repository.
- **Observation.** On the last trading day of each month t: implied variance (VIX/100)² minus realized variance over the
  trading days of month t + 1, which is the sum of squared daily log returns times 252 over their number. Months do not
  overlap. Sample: from the first month-end with both series to the last complete month, recorded at step 0.
- **Statistic.** The mean difference, in variance units times 10,000, with a stationary-bootstrap 95% interval (mean block 12
  months, 2,000 draws).
- **Reading rule, fixed in advance.** Implied variance "exceeds" realized variance on average only if the interval is above
  zero.
- **Also reported, not tests:** the median; the share of months with a negative difference; the five largest losses to a
  seller of variance and their months; the same before and after December 2008.
- **What it is not.** The VIX is computed from S&P 500 index options and SPY tracks the index with dividends. The difference
  is the payoff of an idealized variance swap struck at the squared VIX, before any cost. It is not the result of selling
  options: no option quote, spread, margin or early exercise enters.

## Step 0

Section C only: download the VIX history, record its first and last dates and the number of month-ends shared with SPY,
and check for missing days, before any difference is computed.

## What would change the plan

Nothing after results are seen. A check that fails stays in the report. No other contract, parameter set, rebalancing grid
or sampling rule is tried to obtain a different reading.
