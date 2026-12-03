# Part 10: do changes in 10-K and 10-Q language still predict returns?

Written on 2026-12-03. Committed and hashed before any filing was downloaded or read.

## What has already been seen

- Returns of the Stage 2 universe (CRSP, 1975 to 2025) were examined in Parts 7 and its stages with price and accounting
  signals. No text of any company filing has been read in this project.
- Part 7, Stage 1 found that published predictors earn about half of their pre-publication return after publication.
- Published work, checked against the abstracts on 2026-12-03. Cohen, Malloy and Nguyen (2020, *Journal of Finance* 75(3),
  "Lazy Prices"): a portfolio short firms that change their 10-K and 10-Q text and long those that do not earns up to 188
  basis points a month in abnormal returns; the working paper's sample is 1995 to 2014, and the sample of the journal version
  was not checked. Loughran and McDonald (2011, *Journal of Finance* 66(1)): a negative word list built for financial text,
  tested on 10-Ks from 1994 to 2008. Neither paper is replicated here: universe, breakpoints and measures differ.

## Question

1. After the published sample ends (January 2015 to December 2025), do stocks whose 10-K or 10-Q text changed least from the
   same report a year earlier still earn more than those whose text changed most?
2. Does the difference survive the Stage 2 trading costs?
3. Does a similarity measured with a pretrained text encoder rank stocks better than one measured with word counts?

## Data (all new to this project)

| Item | Source | Notes |
|---|---|---|
| Filings | SEC EDGAR, within its fair-access limits and with a declared research contact, forms 10-K, 10-K405, 10-KSB, 10-Q and amendments excluded | Public domain. Main document only; exhibits, tables and XBRL removed. Raw files are streamed and not kept; cleaned text is kept locally and not redistributed in bulk |
| Filing time | EDGAR acceptance timestamp | A filing accepted after 16:00 Eastern counts as the next trading day |
| Link | Compustat `gvkey` to SEC `CIK` (one small WRDS table), then the existing CCM link to `permno` | Link valid at the filing date only |
| Returns and costs | Stage 2 files, unchanged | Same cost model: half the 21-day mean quoted spread, floor 1 bp, cap 200 bps, 50 bps a year borrow |

Universe: Stage 2 universe stocks with a price of at least $5 and market value above the NYSE 20th percentile at the signal
date, with a current filing and the same form type about a year earlier (10-K against the previous 10-K; 10-Q against the 10-Q
of the same fiscal quarter). Filings from 1995; the first signals are in 1996.

## Signals, fixed in advance

- **Word-count similarity (primary).** Cosine similarity between term-frequency vectors of the current filing and the one a
  year earlier, after lower-casing and removing numbers and a fixed English stop list. No stemming, no tuning.
- **Encoder similarity.** The filing is cut into consecutive 256-token chunks; each chunk is embedded with the frozen
  open model `sentence-transformers/all-MiniLM-L6-v2` (the model of Part D of the companion Treasury study; its revision hash is
  recorded in `design/deviations.md` before any filing is embedded); the filing vector is the mean of its chunk vectors; similarity is
  the cosine between the two filings' vectors.
- **Tone change (secondary).** Change in the share of Loughran-McDonald negative words between the two filings.
- **Placebo.** The same word-count similarity computed against the year-earlier filing of a different firm drawn at random
  from the same size group and form type.

A stock carries its most recent signal from the first trading day after the filing is public until its next filing or for 100
calendar days, whichever comes first.

## Portfolios

At each month end, eligible stocks are sorted into fifths on the signal. Long the fifth with the most similar text, short the
fifth with the least similar. Value-weighted within each leg (primary) and equal-weighted (secondary). Rebalanced monthly,
traded at the close of the first trading day of the month, accounted with `breadth.account` as in Stage 2.

## Tests and reading rules

Intervals are paired stationary bootstrap (mean block 6 months, 50,000 draws). Two primary tests, each read at 97.5%.

| Test | Statistic | Period | Reading rule |
|---|---|---|---|
| **T1 (primary)** | Mean monthly return before costs, long minus short, word-count similarity, value-weighted | Jan 2015 to Dec 2025 (132 months) | Passes if the interval is above zero |
| **T2 (primary)** | Net Sharpe ratio of the same book after spread and borrow costs | same | Passes if the interval is above zero. Read only if T1 passes |
| T3 | T1 statistic for the encoder similarity minus the word-count similarity | same | Descriptive unless T1 passes; then 95% interval above zero |
| T4 | T1 statistic for 1996 to 2014 | published sample | Descriptive: is the published direction reproduced on this universe |
| T5 | T1 statistic for the placebo | Jan 2015 to Dec 2025 | Must include zero; if not, the pipeline is checked before anything is read |

**Power, stated before the data.** With 132 months the standard error of an annualized Sharpe ratio is about 0.30, so a true
value of 0.5 is detected about two times in five at 97.5%. An interval that includes zero will be reported as "not detected
after publication", not as evidence of no effect. The equal-weighted result, the 1996 to 2025 pooled result and results by
size group are reported and not tested.

## What will not be done

- No change of similarity measure, stop list, holding period, breakpoints or universe after any return is computed.
- No second round of text signals on these returns if the tests fail.
- The encoder is not fine-tuned. Its training data may include filings from the test period; it is used only to compare a
  firm's own two documents, and this limit is stated with the results.

## Step 0, before any return is read

Counts of filings by year and form; share of universe stock-months with a signal; link rate from CIK to permno; distribution
of the gap between the two filings compared; ten filings read by hand to check that the cleaning kept the prose. Any change
forced by step 0 goes to `design/deviations.md` before returns are joined.

## Outputs

`reports/text/` with the test table, monthly long-short returns, step-0 counts and the placebo; `scripts/26_edgar_download.py`,
`27_text_signals.py`, `28_text_tests.py`, and an independent recomputation of T1 and T2.

## Addendum, 2026-12-03, before any filing was downloaded

One secondary analysis is added. It is descriptive and is not one of the tests above.

- **Optimizer on the text signal.** The Part 5 optimizer (`src/qmb` optimizer code, unchanged) is run monthly on the eligible
  stocks with alpha equal to the cross-sectional z-score of the word-count similarity times the Part 5 scaling, a Ledoit–Wolf
  covariance of the 52 weekly returns completed by each signal date, and the Part 5 grid for γ and the turnover penalty,
  selected on 1996 to 2014 by the Part 5 rule. Reported for January 2015 to December 2025: annualized volatility, turnover
  a year and net Sharpe ratio of the optimizer book against the value-weighted quintile book. No interval is read as a test.
