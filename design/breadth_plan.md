# Part 7, what breadth is worth: plan written 2026-11-22, before any data for this part were downloaded or read

## Why this part exists

Parts 1 to 6 found a real forecast that does not become a better strategy than momentum, and measured three limits:
trading cost, breadth and information. Swapping ridge for LightGBM moved the net Sharpe ratio by 0.03, so the model is
not the binding constraint. On 49 industry portfolios the Sharpe ratio before costs grows with the number of assets at
a log-log slope of 0.25 to 0.29, about half the 0.5 of independent bets.

Part 7 changes the input that the diagnosis points to and holds the method fixed. It asks:

1. **Breadth.** Does the same forecast earn more before costs when it is applied to thousands of stocks rather than
   to 49 industries built from those same stocks?
2. **Cost.** Does that gain survive stock-level trading costs in stocks that can be traded at size?
3. **Information.** Do point-in-time accounting data add to price features once breadth and costs are in place?

## What is and is not known when this is written

No file of Open Source Asset Pricing, CRSP or Compustat has been downloaded or opened for this project. WRDS access is
pending. The results of Parts 1 to 6 are known, and the published literature is known in general terms: machine-learning
return premia are concentrated in small and hard-to-arbitrage stocks (Avramov, Cheng and Metzker 2023), published
anomalies decay (McLean and Pontiff 2016), many have small net returns after costs (Chen and Velikov 2023), and
institutional costs can be far below academic estimates (Frazzini, Israel and Moskowitz 2018). A null at any step below
is a plausible outcome and will be reported as such.

## Two stages, one plan

| | Stage 1 | Stage 2 (main test) |
|---|---|---|
| Data | Open Source Asset Pricing (Chen and Zimmermann), public long-short predictor returns | CRSP daily stock file and Compustat, through WRDS |
| Unit | A published predictor | A stock |
| Answers | How fast does a Sharpe ratio grow with the number of published signals, using only signals already published? | Questions 1 to 3 above |
| Costs | Not measured: results are before costs | Estimated stock by stock |

Stage 1 can run without WRDS and stands on its own if access is not granted. Stage 2 is not run on any substitute
for CRSP: free price files omit delisted firms, and the question cannot be answered on survivors. Both stages are fixed
here, so the result of Stage 1 cannot shape the design of Stage 2. Stage 2 code reads a single panel format (below), so
that the code can be written and tested on synthetic data before the data arrive.

## Stage 1: breadth across published predictors

**Data.** The latest Open Source Asset Pricing release at download, with its version recorded: monthly long-short returns of
predictors in the "clear" category, as implemented in the original papers and signed as published, with each paper's
publication year. Files are not redistributed.

**Eligibility.** A predictor enters at January of the year after its paper's publication year and needs 60 months of
returns before that date. Nothing published later is used at any earlier date. The sample starts at the first month with
at least 32 eligible predictors and ends at the last month of the release.

**S1, the breadth curve (primary).** Each month, an equal-weight portfolio of k predictors drawn at random from those
eligible, k = 1, 2, 4, 8, 16, 32, 64 and all; 1,000 draws of predictors for each k, fixed by seed. The statistic is the
log-log slope of the median annualized Sharpe ratio on k over k = 1 to 32, with a stationary-bootstrap 95% interval over
months (mean block 12, 2,000 draws). **Reading rule, fixed in advance:** breadth across published signals behaves like
independent bets only if the interval includes 0.5, and falls short of it if the interval is entirely below 0.5.

**S2, learned weights against equal weights.** Expanding-window mean-variance weights on the eligible predictors with the
Ledoit-Wolf covariance of Part 5, long-only across predictors and summing to one, against equal weights. The statistic is
the paired Sharpe difference with the same bootstrap. **Reading rule:** learned weights add only if the interval is above
zero.

**S3, decay (descriptive).** Mean return of each predictor before and after publication, and the average ratio, for comparison
with McLean and Pontiff (2016).

Stage 1 says nothing about net returns, and its portfolios cannot be traded as they stand.

## Stage 2: from 49 industries to the full cross-section

### Panel format

One row per stock and day: `permno, date, ret, dlret, prc, high, low, bid, ask, vol, shrout, shrcd, exchcd, siccd`.
Compustat: one row per firm and fiscal period with `gvkey, datadate, rdq` and the items below, joined by the CRSP/Compustat
link table within each link's valid dates. Step 0 maps the fields of the version WRDS serves to this format.

### Sample

- **Securities.** Common stocks (share codes 10 and 11, or their equivalent) on NYSE, AMEX and NASDAQ, judged at each
  signal date.
- **Delisting.** Delisting returns are included. A missing return on a performance delisting is set to −30% on NYSE and
  AMEX and −55% on NASDAQ (Shumway 1997; Shumway and Warther 1999).
- **Primary universe.** Price of at least $5 and market value above the NYSE 20th percentile at the signal date. Micro-caps
  are reported separately and are never part of a primary test.
- **Span.** Features from January 1970. Out of sample from July 1975, as in Part 1, to the last week available.

### Method, held at the Part 1 design

Weekly rebalancing; the signal uses the last close of the week; entry at the next day's close. Features are the Part 1 price
features ranked across assets each week (returns over 5, 21, 63 and 126 days, 12-1 momentum, 21- and 63-day volatility,
gap to the 200-day mean, 63-day drawdown). Ridge (alpha 1) and LightGBM (300 trees, 7 leaves). Expanding window, purged, with a
one-week embargo. Long the top 20%, short the bottom 20%, equal weight, 100% per leg, with 50 bps a year of borrow on the
short side.

**One change, for computation.** Models are refit every 13 weeks rather than every 4, in every Stage 2 arm, including the
industry arm it is compared with.

### The arms

| Arm | Assets |
|---|---|
| **Stocks** | Every stock in the primary universe |
| **Bridge** | 49 value-weighted industries built from the same stocks with the Fama-French SIC mapping |
| **Momentum** | 12-1 momentum on the same stocks, with no fitted model |

The bridge isolates breadth: same securities, same dates, same model, same features.

### Costs

- **Primary.** One-way cost of each trade is half the spread estimated by the Abdi and Ranaldo (2017) close-high-low
  estimator over the previous 21 trading days, known at the signal date, floored at 1 bp and capped at 200 bps.
- **Scenarios, reported and not tested.** The primary cost multiplied by 0.5 and by 2, and from 1993 the closing quoted
  half-spread. Part 6 measured about 0.6 bps for liquid ETFs, against which the estimator's level is compared where
  overlap allows. Market impact is not modeled, so results hold for small portfolios only.

### Tests, in a fixed order

Each statistic is averaged over ridge and LightGBM, with a paired stationary-bootstrap 95% interval over weeks (mean block
8, 2,000 draws). A test is read only if the previous test passed; later statistics are still reported, as descriptive.

| Test | Statistic | Passes if |
|---|---|---|
| **H1, breadth** | Sharpe before costs of Stocks minus Bridge | Interval above zero |
| **H2, cost** | Net Sharpe of Stocks minus net Sharpe of Momentum on the same stocks | Interval above zero |
| **H3, information** | Net Sharpe of Stocks with price and accounting features minus price features only | Interval above zero |

**Accounting features for H3 (fixed).** Book-to-market, gross profitability, operating profitability, asset growth, accruals,
net share issuance and earnings-to-price, each ranked across stocks each week. A value is usable from the day after its
report date (`rdq`); without a report date, from six months after the fiscal period end.

**Placebo.** The Stocks arm trained on returns shuffled within each week, 20 seeds for ridge and 3 for LightGBM. The real rank IC
must exceed every placebo seed for H1 to be read.

**Also reported, not tests.** Results by size group (micro, small, big); by decade; the breadth curve on random subsets of
stocks; turnover; alpha against market, size, value and momentum; deflated Sharpe ratios.

## What each outcome would mean

| Outcome | Reading |
|---|---|
| H1 fails | Breadth does not help this forecast: the limit is the signal's information |
| H1 passes, H2 fails | Breadth raises the gross signal, and execution cost is what stands between it and a strategy |
| H1 and H2 pass, H3 fails | The edge over momentum survives costs in these data, and accounting data add nothing further |
| All pass | Breadth and point-in-time information close the gap in this design, subject to market impact and capacity |

No outcome is evidence of a deployable strategy: impact, capacity, borrow availability and live execution are not measured.

## Data handling

CRSP and Compustat stay on the local machine and are git-ignored. The repository receives code, this plan and aggregate results
only, with no security-level rows, subject to the WRDS terms, which are read before anything from Stage 2 is published.

## Step 0, before any model is fit

- **Stage 1.** Record the release; count predictors by category and publication year; confirm the start month.
- **Stage 2.** Map fields to the panel format; count stocks by year and exchange; confirm delisting treatment and coverage of
  high, low and report dates; time one LightGBM fit on the full panel.

If the 13-week refit cannot finish on this machine, the refit interval is lengthened for every arm and logged in
`design/deviations.md` before any out-of-sample number is computed.

## What would change the plan

Only a failure at step 0, logged before any model is fit. No second feature set, model, universe or cost rule is tried on these
data to obtain a different reading.
