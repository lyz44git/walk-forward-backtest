# Part 6b, the same cost measures on three unseen days and on large stocks: plan written 2026-12-03, before any of these days was downloaded

## What has already been seen

Part 6 measured the 30 ETFs on 8 and 9 December 2025: mean effective half-spread 0.61 and 0.58 bps, below 2 bps on both
days. Part 8 read 10 to 12 December 2025 for its own measures. The Stage 2 and Stage 3 stock books charge half the 21-day
mean CRSP closing quoted spread (floor 1 bp, cap 200 bps); on the traded weight of Stage 3 that charge was 6.2 bps against a
quoted half-spread of 6.1 bps on the entry day. No NASDAQ message from 16, 17 or 18 December 2025 has been read, and no
large-stock execution has been measured from ITCH in this project.

## Questions

1. Does the Part 6 result for the 30 ETFs hold on three further days?
2. For large U.S. stocks, how does the cost of a small marketable order measured from NASDAQ's book compare with the
   CRSP-based half-spread the stock books charge?

## Data

- NASDAQ TotalView-ITCH 5.0 sample files in `emi.nasdaq.com/ITCH/Nasdaq ITCH/`: `S121625-v50.txt.gz`, `S121725-v50.txt.gz`
  and `S121825-v50.txt.gz` (16, 17 and 18 December 2025), the next three regular sessions in that directory after the days
  of Part 8. Streamed and not stored.
- **Stocks:** the 100 U.S. common stocks with the largest CRSP market value at the close of 28 November 2025, among
  stocks with a CRSP ticker valid on that date that contains only letters (tickers with a class suffix are dropped
  because their ITCH spelling is not checked here). Tickers come from `crsp.stocknames`, downloaded for this part.
- **Cost model value per stock:** half the mean CRSP closing quoted spread over the 21 trading days ending 15 December
  2025, over the closing price, with the Stage 2 floor and cap, computed by the Stage 2 cost code.

## Measures

The Part 6 measures and code, unchanged (`scripts/17_tick_costs.py` and `native/itch_book.cpp`), run on the ETFs and the
100 stocks: share-weighted effective half-spread of printable executions against displayed orders, 9:30 to 16:00; quoted
half-spread; 1- and 5-minute impact and realized half-spread; depth.

## Estimands and reading rules, fixed in advance

- **E1, ETFs:** the equal-weighted mean over the 30 ETFs of the effective half-spread, per day. Read as in Part 6: below
  2 bps on all three days means the Part 6 result holds on these days.
- **E2, stocks:** per day, the equal-weighted mean over the 100 stocks of the ITCH effective half-spread, and the same mean
  of the cost-model value. Reading: the cost model is conservative for these stocks on these days if the ITCH mean is
  below the cost-model mean on all three days; it is of the right size if the two are within 25% of each other on all
  three; otherwise neither statement is made. A 95% interval for the difference, by bootstrap over stocks, is reported.
- Not measured, as in Part 6: auctions, orders larger than displayed depth, other venues, other days.
- No number in Parts 1 to 9 is changed by this part.

## Checks

The Part 6 parser checks, per day; the count of the 100 tickers found in the stock directory messages (a ticker not
found is reported and left out); executions per stock.
