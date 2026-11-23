# Part 8, would the quote have been filled: plan written 2026-11-22, before any message of the test days is read

## Question

Part 6 measured what a small marketable order pays on NASDAQ: about 0.6 bps of half-spread on the 30 ETFs. It also found
that within five minutes the midpoint moves 0.84 to 0.97 bps in the direction of the incoming order, so the resting side
gives back more than the half-spread it earned. Part 8 takes the resting side.

1. **Fill.** If a small limit order had joined the back of the queue at the best bid or ask, would it have been filled, and
   how soon?
2. **Selection (the test).** Are the fills of such an order followed by a worse price move than the average execution
   against a displayed order? An order at the back is reached only when everything ahead of it has traded or left, which
   is more likely when the price is about to move through the level.
3. **Inventory (estimates, no test).** What does shading quotes against the current position cost in fills, and what does it
   remove in inventory?

## What is and is not known when this is written

- **Development days:** 8 and 9 December 2025. Part 6 parsed them, and their spreads, price impact and hidden share are
  known. They are used to build and debug the simulator and for step 0. No result on them is a test.
- **Test days:** 10, 11 and 12 December 2025, the next three sessions in NASDAQ's public sample directory. Only the
  directory listing has been read (11.6, 10.5 and 12.6 GB). No message of these days has been parsed by this project. The
  test below is run on them once.
- The direction expected in question 2 follows from the theory of adverse selection (Glosten and Milgrom 1985) and from
  models of queue position (Moallemi and Yuan 2017). A result in the other direction, or none, is reported as such.

## Data

NASDAQ TotalView-ITCH 5.0 sample files, streamed and not stored, as in Part 6. The 30 ETFs of Parts 1 to 6. One venue: orders
and trades on other exchanges are not seen. Only per-ETF aggregates are kept.

## The simulated order (fixed)

- **Size.** 100 shares. Its own effect on other participants is assumed to be nil.
- **Session.** 9:35:00 to 15:55:00 Eastern. Positions are closed at 15:55:00 by crossing the spread.
- **Latency.** One millisecond from a book event to the order resting or being cancelled. Zero and ten milliseconds are
  reported as sensitivity.
- **Joining.** When no order of ours rests on a side, and the position limit allows, a limit order is sent at the best
  displayed price on that side and rests behind every displayed order at that price at the moment it arrives.
- **Queue.** The orders ahead are identified by order reference number. Their executions, cancellations and deletions
  shorten the queue ahead. Orders that arrive later are behind. A replaced order loses its place, as the venue specifies.
- **Fill.** Our order is filled when a displayed order behind it at the same price, or at a worse price on the same side,
  is executed: with price-time priority, that execution would have reached our order first. The fill is for the executed
  shares, up to our remaining size.
- **Hidden liquidity, two bounds.** Conservative: executions against non-displayed orders never fill us. Lenient: an
  execution against a non-displayed order at our price also fills us. Both are reported; the test uses the conservative
  bound.
- **Cancelling.** If our price is no longer the best on its side, the order is cancelled and a new one joins the new best
  price, at the back.
- **Position limit.** Five round lots, long or short. At the limit, the side that would add to the position is not quoted.
- **Fees.** Reported without fees and under one assumed scenario: a rebate of $0.0020 a share for a displayed order that
  adds liquidity and a fee of $0.0030 a share for the closing trade. NASDAQ's actual schedule depends on volume tiers and
  is not modeled.

## Measures

For each fill, with D = +1 for a fill of our bid and −1 for our ask, P the fill price and M the midpoint:

- **Half-spread earned:** D × (M − P) / M at the time of the fill, in bps.
- **Price move against the order:** D × (M at t − M at t + delta) / M at t, at 1 second, 10 seconds, 1 minute and 5 minutes,
  with M at the session end if the horizon passes 16:00.
- **Realized half-spread:** earned minus the move, at each horizon.

The same three measures for every execution against a displayed order at the best price, in the same window, are those of
Part 6 seen from the resting side, share-weighted as there.

## Step 0, on the development days only

1. Unit tests on message streams built by hand: queue ahead shortened by executions, cancellations and replacements; a
   partial fill; a price that moves away; latency; the position limit; the closing trade.
2. An independent ledger: cash, position and fees recomputed from the list of fills must equal the simulator's totals to the
   cent for every ETF and day.
3. Count simulated fills by ETF. An ETF with fewer than 30 fills on either development day is left out of the test, and
   the list is committed before any test day is parsed.
4. Replay speed in messages a second, for the record.

## The test (question 2)

- **Statistic.** For each ETF, the mean realized half-spread at five minutes of the simulated fills minus that of all
  executions against displayed orders at the best price; then the equal-weighted mean across ETFs, pooled over the three
  test days. Five minutes is the horizon Part 6 reported.
- **Interval.** Bootstrap over the 39 half-hour blocks of the three sessions (13 a day), resampling whole blocks across
  all ETFs together, 2,000 draws.
- **Reading rule, fixed in advance.** Fills at the back of the queue are "more adversely selected" only if the interval is
  below zero.
- Each day is also shown separately. Three days are three days: the result describes this week.

## Reported, not tested

- Fill rate and time to fill by ETF; the share of quoting time with an order resting on each side.
- The measures at the other horizons, under both hidden-liquidity bounds and the three latencies.
- Net result per ETF and day in dollars and in bps of traded value, with and without the fee scenario, including the
  closing trade.
- **Shading against the position.** A second run in which, while the position is not zero, the side that would add to it
  is quoted one tick behind the best price. Reported against the first run: time-weighted absolute position, fills, half-spread
  earned, and the mean and standard deviation of the half-hourly result. One shading rule, fixed here, and no test: a lower
  position is what the rule does by construction, and the estimate of interest is what it costs.

## What cannot be claimed

- Not a trading result. The simulated order does not change what others do, sees one venue, and is tiny.
- Nothing about speed in production: replay speed is a batch number.
- Three days from one week do not generalize to other periods.

## What would change the plan

Only a failure at step 0, logged in `design/deviations.md` before any test day is parsed. No second fill rule, size,
latency or horizon is tried on the test days to obtain a different reading.
