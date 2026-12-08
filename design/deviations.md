# Changes to the pre-registered design

`design/preregistration.json` was written before any out-of-sample result was computed. A first full run was
stopped part-way (the ETF stages had finished; their numbers were printed to a log but never used). A
structured code review by lens (timing, walk-forward, accounting, statistics, data) then ran, with each medium or
higher finding checked again before it was accepted. The changes below came out of that audit. Every result in `reports/` comes from the run made
after these changes.

| # | Change | Why | Effect on reported numbers |
|---|---|---|---|
| 1 | **Placebo test redesigned.** Training targets are still permuted across assets within each week, but a fresh permutation is drawn at every refit, and the test is repeated over many seeds (ridge 100, LightGBM 10). The real model's mean IC is compared with that placebo distribution (empirical p-value). | The pre-registered version drew one permutation and reused it across nested expanding windows. That gives a persistent random coefficient direction rather than a null distribution; a fresh permutation at every refit removes it. | The placebo rows only. Main results are unaffected. |
| 2 | **Alpha regression uses the benchmark's excess return.** The long-short net return is regressed on (equal-weight return minus the risk-free rate compounded over the same holding week). | The long-short return is already an excess return; regressing it on a total return biases the intercept by beta × RF. RF comes from the Fama-French daily file, which ends 2026-09-30; the last five ETF weeks carry the last daily rate forward. | `ls_alpha_vs_ew_annual` and `ls_alpha_t` only. |
| 3 | **Initial training span made exact.** The first out-of-sample week is now the one whose first refit trains on exactly 156 (ETF) / 260 (industries) weeks. | The first version counted the span before applying the purge and embargo, so the first refit used 154 / 258 weeks. | The out-of-sample period starts two weeks later (ETF 2011-04-21, industries 1975-07-11). |
| 4 | **Decision rule computed in code** (`reports/decision.csv`). | The pre-registered rule was stated but not evaluated by the script. | None; it makes the verdict explicit. |
| 5 | **Deflated Sharpe in robustness rows uses the main run's N = 4 trials.** | The first version passed only the variant's own signals (N = 2 for the placebo). | Robustness rows only. |

Disclosed limitations (no code change):
- **ETF universe chosen with hindsight.** The 30 ETFs are today's surviving, liquid funds. No ETF can drop out, so the sample has survivorship and selection bias. A point-in-time universe rule would need delisted-fund data, which Yahoo does not provide.
- **Execution prices.** Opens are Yahoo's consolidated opening prints. Some crisis-day opens (for example XLB on 2020-03-16, a circuit-breaker day) may not have been tradable at size. Industry portfolios are not tradable instruments; their costs are hypothetical.
- **LightGBM threads.** `num_threads` was raised from 8 to 16 for speed (`deterministic=True` is kept). This is not a design change.

## Part 4 (non-price features): notes from step 0 and the run, 2026-11-17

Nothing in `design/nonprice_features_plan.md` was changed after results were seen. The points below were
settled at step 0, before any return was joined to the new columns, or are details the plan left open.

- **Dating of BE/ME.** Neither the industry file nor its description page states the convention for the
  "Sum of BE / Sum of ME" table. The plan's assumption (the row for year t uses book equity of the fiscal year
  ending in t-1 and market equity of December t-1) is the library's general definition and is consistent with
  a row for 2026 in a file built from the September 2026 database. It was not confirmed by an explicit
  statement for this file; the 12-month timing check covers the case where it is wrong.
- **Negative book equity.** The log is undefined where the industry's summed book equity is negative (0.4% of
  rows, for example tobacco in recent years). Those values are treated as missing and set to the middle rank,
  as the plan specifies for missing values.
- **Coverage.** No feature came near the 20% rule; all seven were kept.
- **Placebo seeds.** The plan did not fix the number: 20 for ridge and 3 for LightGBM per dataset.
- **Placebo not centred on zero for LightGBM on ETFs.** The plan expected the placebo difference to be
  indistinguishable from zero. It is for ridge; for LightGBM on ETFs it is -0.20 to -0.39. This is reported in
  the README and does not change the reading of the primary estimand.
- **Ties in carry.** ETFs that pay nothing have equal carry and equal rank; in the single sort the portfolio
  rule breaks the tie by ticker order.
- **Distributions as provided.** Yahoo's distribution records are used without correction (for example a
  large XLE entry on 2019-12-30).

## Limits analysis: added 2026-11-17, after all results were known

`scripts/14_limits.py` and the figure at the top of the README are descriptive and were not in any plan. They
use the Part 1 predictions and cost grid as they are, with no refitting: (i) the cost at which each model's net
Sharpe ratio equals momentum's, by linear interpolation between the grid costs of 0, 2, 5 and 10 bps; (ii) the
Sharpe ratio before costs on 200 random subsets of the assets at each subset size (seed 0). The full-set value is
checked against `reports/main_results.csv`. No test is attached to either, and the breadth result is not an
estimate of what a larger universe of single stocks would give.

## Part 7, details fixed on 2026-11-22 while writing the code, before any data for this part were downloaded

The plan is `design/breadth_plan.md` (SHA-256 `a72c23ca…`).

1. **Delisting code.** The rule for a missing delisting return needs to know which delistings are for performance, so the
   panel also carries `dlstcd`. Performance delistings are code 500 and codes 520 to 584.
2. **Missing cost.** A stock with no spread estimate at the signal date is charged the 200 bps cap.
3. **Leg size and turnover.** Both follow `engine.portfolio`: each leg holds the rounded 20% of assets, at least one, and
   turnover is the sum of absolute weight changes against drifted weights.
4. **A stock that stops trading while held.** Its missing weekly return counts as zero, and the position is closed the
   next week at the cap unless a cost estimate exists. Delisting returns are already in the return series.
5. **Primary cost changed before any data were read.** The plan's primary cost was the Abdi and Ranaldo estimator from daily
   high, low and close. A simulation with 1.5% daily volatility showed that this estimator cannot measure small spreads: a true
   half-spread of 2 to 10 bps is reported as 13 to 14 bps (63-day window), or as about 30 bps with two-day estimates clipped at
   zero, while spreads of 50 bps and above are recovered. That would overcharge liquid stocks and bias H2 against the
   models. The primary cost is now half the mean closing quoted spread over the previous 21 trading days, using the
   estimator (63-day mean of the two-day terms, negative mean set to zero) only where quotes are unavailable. The
   estimator-only cost is reported as a scenario, and the share of stock-weeks using each source is reported.

## Part 7, clarified in review on 2026-11-22, before any data for this part were downloaded

These notes narrow what the plan's tests can be read as showing. No test, sample, model or cost rule is changed.

6. **What H1 can show.** The Stocks arm weights stocks equally; the Bridge arm trades 49 value-weighted industries. The
   two differ in aggregation, weighting, information inside an industry and the number of positions. A pass means that
   the stock-level implementation of this forecast earns more before costs than this industry implementation of the same
   securities. It does not estimate the effect of the number of independent bets. The breadth curve on random subsets
   of stocks, already listed as descriptive, shows how the result varies with the number of positions.
7. **Reading of H2 corrected.** The plan's outcome table reads "H1 passes, H2 fails" as execution cost standing between
   the signal and a strategy. H2 compares the models with momentum on the same stocks after costs, so it can also fail
   because the models have no advantage over momentum before costs. The reading is replaced by: the models do not beat
   stock momentum after costs. To show why, these are reported for the Stocks and Momentum arms, as description: Sharpe
   before costs, turnover, cost a year, Sharpe after costs, and the paired difference before costs.
8. **The placebo is a gate, not a test.** With 3 LightGBM seeds and 20 ridge seeds, exceeding every placebo seed
   corresponds at best to an empirical p-value of 0.25 and 0.048. It screens for leakage and is not reported as
   significance.
9. **An interval that includes zero.** Its upper end is reported as the largest gain the data do not rule out.
10. **Stage 1 slope.** If the median Sharpe ratio is not positive at any k from 1 to 32, the log-log slope is not
    computed and S1 is reported as not estimable.
11. **Cost sources.** The share of stock-weeks priced from quotes, from the range estimator and at the cap is reported by
    decade and exchange, by count and weighted by dollar volume.
12. **CRSP format.** Step 0 records whether returns already include delisting returns, as in the current CRSP format, or
    whether they are separate, as in the legacy format. The −30% and −55% rule applies only to performance delistings
    whose return is missing.

## Recomputation in a Linux container, 2026-11-22

Every part was recomputed from the local data in the repository's `python:3.13-slim` container (linux/arm64) and compared
file by file with `reports/`. The committed files remain those of the original run.

1. **Parts 1, 3, 4, 5 and the limits analysis.** Every number agrees to 1e-10 or better.
2. **Part 6.** Both days were streamed again from NASDAQ. `summary.csv`, `etf_costs.csv` and `checks.csv` are identical
   byte for byte.
3. **Part 2, PPO policy.** The policies were trained again and do not reproduce exactly: a single case's net Sharpe ratio
   moves by up to 0.007 in the second design and 0.039 in the first. No pooled comparison changes its reading. Of the 360
   intervals in the paired and pooled tables of Parts 2 and 5, one changes side: for ETF ridge, PPO against partial
   adjustment with a mean block of 4 weeks, the upper end moves from +0.0015 to −0.0014. This is a sensitivity row, not a
   primary comparison. Results that do not involve the PPO policy agree as in item 1.
4. **Three defects that only a fresh machine shows, fixed:** the target cache folder was not created; the container had no
   `curl` for the Part 6 stream; the PPO launcher named the macOS loopback interface. The README's reproduce steps also
   lacked the two PPO timing runs that `scripts/10_ppo_v1_evaluate.py` reads.

## Part 9, details fixed on 2026-11-22 while writing the code, before its checks were run

The plan is `design/pricing_hedging_plan.md` (SHA-256 `8041e881…`).

1. **Monte Carlo.** 1,000,000 paths are 500,000 antithetic pairs; standard errors are taken over pair averages. Gamma uses a
   central difference with a bump of 1% of spot and the same draws.
2. **Finite-difference grid.** Log price centered on the strike, half-width six standard deviations plus moneyness and drift,
   as many time steps as space steps. The first time step is two implicit half-steps. Values at the spot, which is not a
   node for strikes 90 and 110, come from the cubic through the four nearest nodes. Vega is a central difference of grid
   prices with a volatility bump of 0.001 on the 800-step grid, with the grid held fixed.
3. **"Volatility of variance near zero"** is 1e-7. The gap between Heston and Black-Scholes is first order in this
   parameter (about 2e-4 at 1e-4), so a larger value would not test the code.
4. **Quadratic-exponential scheme** with central weights and no martingale correction.
5. **Hedging.** The hedge is set at time 0 and adjusted at each of the N − 1 later dates. All errors and costs are present
   values. For Heston paths, each interval has substeps no longer than T/504.
6. **Leland's formula** covers rebalancing only, so check B2 compares it with the cost of the N − 1 trades after the first
   and before expiry. The cost of all trades, including setting up and closing the hedge, is reported beside it and used
   for the error after costs. Leland's number is sqrt(8/pi) × k / (sigma × sqrt(dt)) with k the one-way cost.
7. **First run of the checks.** Three of the ten checks failed. (a) The Heston limit check failed (6.3e-4 against 1e-6) because
   of a code defect: numpy's complex `log1p` drops the real part of very small arguments. It was fixed, and the check then
   passed at 1.8e-7; the Heston prices at the plan's parameters moved by at most 1.1e-12. (b) The finite-difference price error
   at 800 steps is 2.3e-4 against a limit of 1e-4 (four of six contracts exceed it). (c) The largest finite-difference Greek
   error is 1.1e-3 against 1e-3 (the vega of one contract). The observed order of convergence is 1.995 to 2.003, so (b) and
   (c) are discretization error on a grid that was too coarse for the tolerance chosen. **They stay reported as failed.**
   The tolerance and the grid were not changed.
8. **Step 0 of section C, before any difference was computed.** 405 months, January 1993 to September 2026. Cboe's file has no
   close on two SPY month-ends (31 January 1997 and 31 December 1999). Those two months use the previous day's VIX close,
   which was known on the date.
9. **Finer grids, added after the checks were run.** The two finite-difference checks are repeated on 1,600 and 3,200 steps with
   the same method and the same limits (`scripts/18b_fd_refinement.py`, `reports/pricing/fd_refinement.csv`). At 1,600 steps the
   worst price error is 5.7e-5 (limit 1e-4) and the worst Greek error 2.6e-4 (limit 1e-3); at 3,200 steps, 1.4e-5 and 1.3e-4.
   This is a numerical check with a known answer, so a finer grid involves no selection among outcomes. The plan's result
   stands: on its 800-step grid both checks failed, and `reports/pricing/checks.csv` is unchanged.

## Part 8, details fixed on 2026-11-22 while writing the code, before any test day was read

The plan is `design/market_making_plan.md` (SHA-256 `6142bd33…`).

1. **Priority.** Each displayed order has a sequence number. An order of ours gets the next number on arrival, so every order
   already displayed at its price is ahead of it and every later order is behind it.
2. **A price no longer best.** An order is cancelled and re-sent at the new best price after the latency. While the
   cancellation is in flight the order can still be filled. A new order that would cross the opposite best quote is dropped
   and counted, never executed as a marketable order.
3. **Scenarios.** Seven: latency 0, 1 or 10 ms, each with the conservative and the lenient hidden-liquidity bound, and the
   shaded quotes at 1 ms under the conservative bound. The test uses 1 ms and the conservative bound.
4. **Midpoints** at a horizon are the last NASDAQ midpoint at or before that time. Observations with no valid midpoint (one-sided
   or crossed book) are left out of that measure. Market executions are those at NASDAQ's best price before the message,
   from 9:35 to 15:55, the same window as the simulated order.
5. **Bootstrap.** If an ETF has no fill in a resampled set of blocks, it is left out of that draw's mean.
6. **Step 0 on the development days, before any test day was read.** All integrity checks are zero and the independent ledger
   reconciles to the cent for all 210 scenario-ETF rows on both days. SHY has fewer than 30 fills (19 and 17) and is left
   out of the test: 29 of the 30 ETFs remain (`reports/market_making/eligible_etfs.csv`).

## Part 7, Stage 1, details fixed on 2026-11-22 while writing the code, before any predictor return was summarized

13. **A draw** is one random order of all predictors, fixed for the whole sample. Each month holds the first k in that order that
    are eligible and have a return, so a portfolio keeps its members and replaces one only when its data end.
14. **k larger than the number eligible** holds all of them. The slope uses k = 1 to 32, which the sample start guarantees.
15. **Learned weights (S2).** The highest long-only ratio of mean to volatility. Means and the Ledoit-Wolf covariance use the
    longest window before the month in which every held predictor has a return; a predictor needs no gap in the previous 60
    months. A month with no positive mean uses equal weights and is counted.
16. **S3.** "Before" is through December of the publication year and "after" is from the next January, for predictors with at
    least 60 months on each side. It reports the ratio of average returns and the median of the individual ratios.
17. **Audit of S2, added after its result was seen; descriptive** (`scripts/21b_breadth_audit.py`). Learned weights have a Sharpe ratio
    of 2.51 against 1.02 for equal weights, before costs, which passes the reading rule. Such a gap called for a check. It is not
    look-ahead: weights made 12 months older still give 2.31. It sits where costs are highest: 94% of the average weight is in
    predictors built as equal-weighted portfolios of stocks, which are 87% of the predictors. On the 22 value-weighted predictors alone the Sharpe ratio is 0.69
    against 0.44. The S2 reading stands as a statement about gross returns and is not evidence of a tradable result.

## Part 7, Stage 2, step 0 and details fixed on 2026-11-23, before any model was fit on CRSP

Data are used for academic research under the WRDS terms. They stay outside this repository; only code and aggregates are here.

18. **Format.** CRSP's current daily file (`crsp.dsf_v2`, 1969 to 2025). Its returns do not include delisting returns, which are
    separate (`crsp.stkdelists`). The current file is used because the legacy one ends in 2024.
19. **Common stock** (share code 10 or 11) is mapped to share type NS, subtype COM, US-incorporated and issuer ACOR or CORP.
    NYSE, AMEX and NASDAQ are primary exchange N, A and Q.
20. **Delisting.** Each return is placed on the stock's last row on or before the delisting date. The legacy code decides what
    is a performance delisting; for the 715 events without one (mostly 2025) the action GDR counts as performance, except the
    reasons the legacy file codes otherwise. That list was read from the overlap, so its agreement there is by construction.
    4,259 events have no row in the file; none of them was ever in the universe.
21. **Gaps.** A missing return inside a stock's listed life counts as zero in its return index. A weekly return runs from the
    entry close to the exit close and includes a delisting in the week. A stock with no row at entry has no weekly return.
22. **Eligibility.** Ranks are taken among universe stocks that have all features at the signal. A later missing return never
    removes a stock from the prediction set; it is handled by the accounting rule in item 4.
23. **Step 0 result.** 81,904,684 rows, 31,018 stocks, 2,973 weeks, first out-of-sample signal 3 July 1975, 5,290,563 stock-weeks.
    One LightGBM fit on the full panel takes 4.3 seconds with random labels, so the 13-week refit stands.
24. **Bridge.** Each day, value-weighted returns of the 49 Fama-French industries over the stocks in the universe at the
    previous signal, weighted by the previous day's market value, with the SIC code on that day's row.
25. **Accounting features (H3).** Annual Compustat. Book equity is stockholders' equity (SEQ, else CEQ + PSTK, else AT − LT) plus
    deferred taxes (TXDITC) minus preferred stock (PSTKRV, else PSTKL, else PSTK). Book-to-market and earnings-to-price (IB) use
    market value at the signal. Gross profitability (REVT − COGS)/AT. Operating profitability (REVT − COGS − XSGA − XINT)/book
    equity. Asset growth AT/lag AT − 1. Accruals (IB − OANCF)/average AT, using the balance-sheet method when OANCF is missing.
    Net share issuance is the log change of CSHO × AJEX. The report date comes from the quarterly file for the same fiscal
    period end. A report date before the period end is treated as missing. A value older than 24 months after its period
    end is not used. A missing feature takes the middle rank, so H3 uses the same rows as the price-only arm.
    Book equity at or below zero is treated as missing, for book-to-market and operating profitability.
26. **Size groups (descriptive).** Small is the NYSE 20th percentile to the median and big is above the median, both inside the
    primary universe. Micro stocks ($5 or more, at or below the 20th percentile) are fit and traded as a separate arm.
27. **Placebo.** Fit on rows with a known return only, since a shuffled missing target cannot be used. Mean weekly rank IC is
    compared with each seed, by model.
28. **Other descriptive items.** Breadth curve: 20 random orders of stocks, each week the first n eligible, n = 25, 50, 100, 200,
    500, 1,000, gross Sharpe. Alpha: market, size, value and Fama-French daily momentum compounded over each holding week, with
    Newey-West errors at 4 lags. Quoted-only cost scenario from 1993, a missing quote taking the cap.

## Part 7, Stage 2, audit added on 2026-11-23 after the results were seen; descriptive

29. **Why.** The gross Sharpe ratio of the stock models is 3.2 to 4.3 for 1975 to 2000 and 0.5 to 0.6 for 2001 to 2025. No test was
    changed or repeated (`scripts/24b_breadth_stage2_audit.py`).
30. **Closing-price bounce.** From 1993 the same positions were valued at quote midpoints. Gross Sharpe moves from 0.86 to 0.86 for
    ridge and 1.10 to 1.10 for LightGBM. Of the positions held, 99.7% (1993 to 2000) and 98.3% (2001 to 2025) have a valid quote at
    entry, and the median midpoint differs from the close by 28 and 4 bps, so the check has power there. Before 1993 NYSE quotes are
    absent, so bounce is **not** ruled out for 1975 to 1992, the period with the largest gross numbers.
31. **What the book is.** Holding the same positions one week later cuts the gross Sharpe of LightGBM from 4.33 to 1.55 (1975 to 2000)
    and from 0.62 to 0.42 (2001 to 2025). Its score has a mean weekly rank correlation of 0.65 with one-week reversal, and a simple
    reversal book has a gross Sharpe of 3.19 and 0.60 in the same periods. Most of the gross result is short-term reversal.
32. **H1 by era.** Stocks minus Bridge is 2.55 (1.66 to 3.43) for 1975 to 2000 and 0.29 (−0.04 to 0.61) for 2001 to 2025. The plan's
    full-sample H1 pass stands, but it comes mainly from the earlier period and is not established after 2001.

## Parts 7, 8 and 9, recomputed in Linux on 2026-11-23

33. **Second platform.** All steps were rerun from the code in a `python:3.13-slim` Linux container on the same arm64 machine, with
    the stored data mounted read-only. All 97 report files were produced. 85 are byte-identical, including every Stage 2 table and
    every Part 8 table. Ten CSV files differ only in floating-point rounding, with a largest absolute difference of 8.4e-11. Two
    JSON files differ only in recorded run time. No pass or fail changes. This does not test a different CPU architecture.

## Part 7, Stage 3 (`design/breadth_stage3_plan.md`, SHA-256 `c7523c7c…`), details fixed in the code before the run

34. **Details the plan left open.** The 20-day mean dollar volume needs at least 10 days. The entry-day quoted half-spread takes the
    same 1 and 200 bps limits as the charge. A missing quote in the midpoint valuation leaves that end at the closing price, as in
    the Stage 2 audit. A week with fewer than two ranked stocks holds nothing. The grid is also reported for momentum.
35. **Run.** The mechanical check reproduced the Stage 2 weekly gross, cost, borrow, net, turnover and names of ridge, LightGBM and
    momentum with a largest difference of 8.9e-16, and the big-group table to its four stored decimals. The first attempt stopped on a
    JSON type error in writing that check, before any Stage 3 statistic existed. The full run was made once.
36. **Independent recomputation.** `scripts/25b_breadth_stage3_recompute.py` rebuilds the five books with separate dense-array code.
    T1, T2 and T3 agree with the reported values to the five decimals stored.

## Found in review on 2026-11-25, after all results above were known

37. **Entry on a day without a return.** Item 21 says a stock with no row at entry has no weekly return. That holds before a
    stock's first and after its last return. Inside its life, a day without a return counts as zero in the index, so a
    position entered on such a day is valued from the last earlier close. Measured on the Stage 2 data, this affects 252 of
    1,966,608 positions held by the LightGBM book (0.013%), and 3 of 1,269,274 large-stock weeks from 2001 to 2025. No
    result is recomputed. The docstring of `weekly_returns` now states the rule as it runs.
38. **README.** The front page was narrowed after an external review: the placebo bound is given exactly, the half-spread
    scenario (LightGBM net Sharpe 0.38) is quoted beside the baseline, the link to one-week reversal is stated as a rank
    correlation, the Stage 1 lag check no longer says "not look-ahead" (both books hold only predictors with a reported
    return in the holding month), the size comparison is corrected (small and micro-cap books score about the same before
    costs), and the paragraph tying reversal, passive quoting and variance selling together is removed because Part 8 shows
    no premium for the passive quote. Parts 1 to 4 and the verification and reproduction notes moved to `docs/`. No number
    changed.

## Part 10 (design/text_signal_plan.md): implementation choices, 2026-12-03, before any signal or return was computed

Two downloaded filings (a 10-Q and a 10-K) were opened to check that the cleaning keeps the prose; nothing else in them
was read.

39. **Download scope and order.** The download list keeps a filing if its firm (CIK linked through `comp.company` and the
    CRSP-Compustat link to a stock of the plan's universe, which is the Stage 2 universe) is in that universe in a month
    from its filing date to 15 months later, so every filing that can be a current filing or a year-earlier filing of a
    signal is kept: 265,755 filings of 8,351 firms, 1995 to 2025. They are fetched newest first. `comp.company` gives one
    current CIK per gvkey; a firm whose CIK changed is linked only through its current CIK.
40. **Term-frequency vectors.** Counts are hashed into 2^20 buckets (`HashingVectorizer`, no sign alternation, L2 norm)
    instead of an explicit vocabulary; tokens are runs of two or more letters after lower-casing, so numbers and single
    letters are dropped; scikit-learn's fixed English stop list. The cosine of two hashed count vectors differs from the
    exact cosine only where two words share a bucket.
41. **Year-earlier filing.** For an annual report (10-K, 10-K405 or 10-KSB) the comparison is the same firm's annual
    report filed 300 to 430 days earlier and closest to 365 days; for a 10-Q, the same firm's 10-Q filed 300 to 430 days
    earlier and closest to 365 days, which is the same fiscal quarter of the previous year for a regular filer.
42. **Public time.** The EDGAR acceptance time is Eastern time. A filing accepted at or after 16:00 is public the next
    calendar day; its signal is usable from the first trading day after that.
43. **Encoder.** `sentence-transformers/all-MiniLM-L6-v2`, revision `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`, the
    revision used in the Treasury study, run frozen; 256-token chunks of the model's tokenizer; embeddings L2-normalized
    before the mean. Computed only for the filings that enter the January 2015 to December 2025 signals, the period of T3.
44. **Monthly accounting.** Portfolios use `breadth.account` with a monthly schedule (signal on the last trading day of the
    month, entry and exit on the first trading day of the month and of the next). That function charges borrow for a
    week; the borrow charge is rescaled to a month (50 bps a year over 12 months).
45. **Last month and placebo cells.** The holding month December 2025 exits on 31 December 2025, the last day in the CRSP
    file, instead of the first trading day of January 2026. The placebo partner is drawn by a random cyclic pairing within
    each cell of signal month, size fifth among stocks with a signal, and annual or quarterly form; a stock alone in its
    cell, or paired with a share class of its own firm, has no placebo value.
46. **Encoder input.** Each filing is tokenized once; its token ids are cut into pieces of 254 and passed to the model with
    the two special tokens (256 in all), with the model's mean pooling and L2 normalization per piece. On 40 filings this
    agrees with the library's `encode` of the decoded pieces to a cosine of at least 0.9997 and is 3.5 times faster.

## Part 6b (design/tick_costs_extension_plan.md)

47. **Tickers.** CRSP gives both Berkshire Hathaway share classes the ticker BRK (the class is a separate field), so the
    letters-only screen kept them; BRK is not a NASDAQ symbol and had no execution on 16 December, so both are left out
    under the plan's not-found rule. A symbol with no displayed execution on a day is treated as not found that day.
48. **Reading rule E2, found after the results.** "Within 25% of each other" does not say which value is the base. Measured
    against the cost-model mean the gap is 23.5%, 26.0% and 27.4% on the three days (two days outside 25%); measured
    against the ITCH mean it is 19.0%, 20.7% and 21.5% (all inside). Neither statement of the rule is made. What is
    reported is the measured difference: the ITCH mean exceeds the cost-model mean by 0.30 to 0.35 bps, with 95% intervals
    above zero on all three days, so for these 98 stocks on these days the cost model is not conservative.

## Part 10 addendum (optimizer), 2026-12-03, before any return was read

49. **Optimizer inputs.** Monthly, on the stocks with a signal that have all 52 weekly returns of the Stage 2 weekly file
    (`stocks_y`) completed by the signal date; a month with fewer than 50 such stocks is skipped. The Ledoit-Wolf matrix is
    written as F'F plus a diagonal (identical to `ledoit_wolf`, largest difference 5e-20 on a check) so the problem does
    not form an n by n matrix. The turnover penalty uses each stock's own one-way cost (kappa_i = m x cost_i). A held stock
    that leaves the optimizer's set is sold at its cost (2% when no cost is known). The IC is the mean monthly rank
    correlation of the word-count similarity with the holding-month return over 1996 to 2014.

## Part 10 tone measure, 2026-12-03, before any return was read

50. **Tone change.** Dictionary: the Loughran-McDonald Master Dictionary 1993-2025 (Notre Dame SRAF, updated March 2026;
    free for academic research; kept outside the repository; SHA-256 of the file used
    147cb24a1687ccde60363a0fa29c62be4097debcc698c01a83e51bb8a176dbb3). The CSV link refused an automated download, so the
    file is the CSV export of the authors' XLSX link (86,553 words, 17 columns). The negative list is the words with a
    positive year in the Negative column (2,345 words; 10 words marked as removed are left out). A filing's words are the
    tokens of the word-count pattern (two or more letters) in the lower-cased text, with no stop list; its negative share
    is negative words over words. Tone change is the current filing's share minus that of the year-earlier filing, on the
    same pairs as the word-count similarity. The plan gives no direction, so it is fixed here: the book is long the fifth
    whose negative share fell most and short the fifth where it rose most, value-weighted, with the same schedule, carry
    and costs. It is reported (reports/text/reported.csv) without a test or interval. The list includes words added up to
    2014, so the 1996-2014 tone result uses a list that was not fully available at the time.

## Part 10 step 0, 2026-12-04, before any return was read

51. **Step 0 findings and the changes they force.** (a) Pre-2001 filing index pages link the form to the firm's folder,
    not to a document, so for 55,382 filings dated 1995 to mid-2000 the folder listing (1,405 characters of SEC
    navigation text, the same for every filing) was saved in place of the filing. Every pair among them had a similarity
    near one. The download now treats a folder link as no document, and those filings were fetched again from the full
    submission; the main document is the first one whose type is the form (`scripts/26_edgar_download.py repair`).
    55,379 were recovered and 3 had no document of the form. After the repair the word similarity of 1996-2000 pairs has
    about the same distribution as in 2001-2003 (yearly medians 0.91 and 0.92), and two repaired filings read by hand (a
    1996 10-K, a 1997 10-Q) are clean prose. No filing from 2001 on was affected, so neither is any signal of the
    2015-2025 test period. (b) 938 main documents (0.35% of those downloaded; 3 of them after 2011) have fewer than
    5,000 characters after cleaning: five paper-filing notices, and documents whose text sits inside tables, which the
    cleaning removes, or, for 244 repaired 1990s 10-Qs, in the submission's other documents, leaving a cover page or a
    table of contents. Filings under 5,000 characters are not used (the length distribution has its trough between 2,500
    and 7,500). A stock whose latest filing is dropped keeps its previous signal, within the 100-day carry. (c) Almost
    every acceptance time through 2001 (99.8%), and about a quarter in 2002, is exactly midnight: the index page gives a
    date without a time. Such a filing is treated as accepted after the close (item 42), so it is used one trading day
    later.

## Part 10 results, 2026-12-04, after the tests were run once

52. **After the tests, which were run once.** (a) Reporting. `reported.csv` counted rows, not months with a value. The
    encoder book has values only from October 2014, because the encoder is computed only for filings needed by 2015-2025
    signals, so its 1996-2014 row averaged 3 months while labelled 228. The table is now rebuilt from the saved monthly
    series (`scripts/28_text_tests.py report`): it counts months with a value and reports a period for a book only if
    the book has a value in at least 90% of its months. No test was run again and `tests.csv` is unchanged. (b) The
    independent recomputation (`scripts/28b_text_recompute.py`) gives 0.306% a month for T1 against 0.309%, and 0.365
    for T2 against 0.371. Holding-month returns agree in every month; the whole gap is in which stocks are held, from
    two conventions the plan does not fix. The quintile cut (`pd.qcut` on ranks against the first floor(n k / 5) ranks)
    puts one boundary stock in a different fifth in 111 of the 132 months. When a stock's 10-Q and 10-K become public on
    the same day (21 stock-months in 18 months), the two scripts use a different one. Neither changes a reading, and the
    tests script is kept as run. The largest monthly gap (0.63 percentage points, April 2017) is one such same-day pair:
    in the recomputation it moves one stock out of the bottom fifth, which brings a large stock ranked 319 of 1,590 by
    the tests script (cut at 318) into the short leg. (c) The 228 months of T4 include January 1996, when no stock yet
    had a year-earlier pair and the book was empty (return 0); without it the T4 mean is 0.410% a month instead of
    0.408%. (d) Optimizer addendum. Eight of the 20 grid points hold the full short leg in 1996-2014 (mean short at
    least 0.90, the Part 5 rule): every point without a cost penalty and three with a small one. Of these, gamma 1 with
    no cost penalty, the lowest risk aversion on the grid, has the best training net Sharpe ratio (0.04) and is
    selected. Its 2015-2025 book is concentrated: the largest position averages 66% of capital (all of it in some
    months) and about 20 stocks are held above 1%, so its volatility is 42% a year against 8% for the value-weighted
    quintile book.

## Part 10 write-up, 2026-12-08

53. **Size groups; a rounding.** The plan says results by size group are reported. They were not produced:
    `reports/text/reported.csv` has the value- and equal-weighted books and the encoder, tone and placebo books by period,
    with no size split, and none is added after the results were seen. In item 48 the second gap against the cost-model
    mean was written 26.1%; the value in `reports/tick6b/summary.csv` gives 26.0% (0.3352 over 1.2873), corrected there.

## Part 10 size groups, 2026-12-08, written before any size-group number was computed

54. **Results by size group, added after the main results were known.** Item 53 recorded that the plan's results by
    size group were not produced. They are now produced, with the definition fixed here before any of them is computed.
    At each signal date the Part 10 universe (above the NYSE 20th percentile) is split at the NYSE median market value,
    computed as in Stage 2 (`breadth_stage2.signal_groups`): *large* above the median, *small* from the 20th percentile
    to the median. Within each group, stocks are sorted into fifths on the word-count similarity and the book is long the
    fifth whose text changed least and short the fifth whose text changed most, value-weighted, with the schedule, carry
    and costs of the main book. Reported for 2015-2025, 1996-2014 and 1996-2025: mean monthly return before and after
    costs, net Sharpe ratio, turnover a year and the median number of stocks per leg, with a 95% stationary-bootstrap
    interval (mean block 6 months, 50,000 draws) for the mean before costs. Nothing here is a test: the results are
    descriptive, the main tests are not run again, and no other split is tried.
