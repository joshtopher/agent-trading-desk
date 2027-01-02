# agent-trading-desk

[![tests](https://github.com/joshtopher/agent-trading-desk/actions/workflows/ci.yml/badge.svg)](https://github.com/joshtopher/agent-trading-desk/actions/workflows/ci.yml)
[![daily loop](https://github.com/joshtopher/agent-trading-desk/actions/workflows/live.yml/badge.svg)](https://github.com/joshtopher/agent-trading-desk/actions/workflows/live.yml)

AI agents invent ways to trade stocks, test them, and trade the good ones with fake money.
It runs by itself on GitHub every weekday. **[See the live dashboard](https://joshtopher.github.io/agent-trading-desk/)**

The point is the engineering: the AI writes code, and nothing it writes is trusted until plain
code has checked it.

- **Agents:** a strategist (Claude) writes each trading rule as Python code. A reviewer
  (Claude) looks for cheating or luck.
- **Checks:** a sandbox, a test that catches peeking at future prices, a copy check, and a
  backtest on months the strategist never saw, all following the wash sale rule.
- **Daily loop:** new ideas, a recheck of every strategy, the best 8 kept, paper orders sent.
- **Two desks:** one trades stocks once a day. A new one tests options strategies on real past
  prices and is built to trade all day.
- **Built with:** Python, Claude Code, Alpaca (a broker with a fake-money account), GitHub
  Actions and Pages, and my own libraries
  [agent-toolkit](https://github.com/joshtopher/agent-toolkit) and
  [reviewbot](https://github.com/joshtopher/reviewbot).

```
strategist (Claude) writes a strategy
   -> safety checks: sandbox, no peeking at the future, no copies
   -> backtest: would it have made money on past months it never saw?
   -> reviewer (Claude) looks for cheating or luck
   -> the strategist learns what was rejected, but never the scores on those months
```

## Words used here

- **Strategy:** a rule that says, each day, how much of a stock to own (from none to all).
- **Paper trading:** trading with fake money at a real broker ([Alpaca](https://alpaca.markets)), so nothing real is at risk.
- **Backtest:** running a strategy on past prices to see how it would have done.
- **Unseen months:** the last ~6 months of prices, kept for the final test. The strategist never sees them. It's told only whether an idea passed, not its score, so it can't shape new ideas to fit. Until Dec 24, 2026 it did see the scores of rejected ideas, so ideas from before then may look better than they are.
- **Buy and hold:** buy every stock once and never sell. The simple benchmark to beat.
- **Return:** how much the money grew or shrank, in %.
- **Sharpe:** return divided by how bumpy the ride was. Higher means steadier gains.
- **Worst drop:** the biggest fall from a high point before recovering (also called drawdown).
- **SPY:** a fund that holds the 500 biggest US companies. Its price stands for "the market".
- **Fed:** the US central bank. Its interest rate decisions move the whole market.
- **Sleeve:** the slice of money a strategy controls.
- **Wash sale rule:** a US tax rule. If you sell a stock at a loss and buy it back within 30
  days, the loss doesn't count. Strategies are tested as if they follow it, and orders never
  break it.

## Which stocks

Strategies trade a fixed list of 100 US stocks (`trading/stocks/engine/data.py`), picked by these rules:

- **Half big, half mid-size:** about 50 of the biggest, most-watched companies, and about 50
  mid-size consumer, travel and retail companies that get less attention.
- **Long history:** each has traded under the same ticker since 2018, so every backtest covers
  the same years.
- **Easy to trade:** all are heavily traded on US exchanges, so prices are real and orders fill.
- **SPY included:** a fund holding the 500 biggest US companies, used as "the market".

A company that stops trading is left out of new orders at once, then replaced under the same rules,
so there are always 100. Garmin replaced Roku, another consumer electronics company, after Fox
bought Roku on Nov 6, 2026.

## Results

Strategies still in play (trading or on the bench), against buy and hold.

<!-- results:start -->
110 ideas tried, about $8.55 of Claude usage.

Numbers from the newest recheck, on the unseen months, with the wash sale rule.

| Strategy | Return | Sharpe | Worst drop | Trades |
| --- | --- | --- | --- | --- |
| Buy and hold (benchmark) | -0.6% | 0.03 | 9.7% | 0 |
| market_ten_day_low_rebound | 2.8% | 1.74 | 1.0% | 868 |
| bollinger_snapback_no_trend_gate | 2.5% | 1.64 | 1.8% | 439 |
| leader_rsi14_pullback_hold | 2.1% | 1.32 | 1.2% | 344 |
| down_streak_reversal | 1.1% | 1.30 | 0.6% | 548 |
| idiosyncratic_lag_snapback | 0.7% | 1.22 | 0.6% | 236 |
| expected_announcement_window_premium | 1.2% | 1.16 | 0.6% | 224 |
| vol_scaled_weekly_drop_reversal | 0.8% | 1.04 | 0.7% | 208 |
| bollinger_lower_band_uptrend_snapback | 0.9% | 1.03 | 0.7% | 208 |
| intraday_selloff_uptrend_rebound (benched) | 0.9% | 0.92 | 0.6% | 598 |
| fed_calm_five_day_low_rebound (benched) | 0.7% | 0.89 | 0.4% | 173 |
| volume_capitulation_reversal (benched) | 0.6% | 0.88 | 0.5% | 294 |
| fifteen_day_low_uptrend_bounce (benched) | 1.0% | 0.85 | 1.3% | 538 |
| turn_of_month_uptrend (benched) | 1.8% | 0.84 | 1.3% | 566 |
| market_bollinger_stretch_rebound (benched) | 1.8% | 0.59 | 3.2% | 394 |
| gap_down_uptrend_reversal (benched) | 0.7% | 0.52 | 0.9% | 885 |
| intermediate_horizon_momentum (benched) | 0.8% | 0.47 | 1.9% | 178 |
| prior_low_break_uptrend_snapback (benched) | 0.7% | 0.45 | 1.2% | 1024 |
| low_beta_defensive_hold (benched) | 1.8% | 0.42 | 5.1% | 24 |
| rsi2_pullback_uptrend (benched) | 0.4% | 0.30 | 1.6% | 597 |
| weak_close_calm_market | 0.2% | 0.11 | 2.7% | 1794 |

**Latest rejections**

| Strategy | Stopped at | Why |
| --- | --- | --- |
| persistent_overnight_momentum | bar | no_edge |
| busiest_day_after_wildest | bar | no_edge |
| ghost_day_eviction | bar | no_edge |
| never_said_word_premium | bar | no_edge |
| skip_weak_season | review | no_edge |
| readers_arrive_after_traders | extra_year | no_edge_before |
| lottery_filter_weekly_brake | extra_year | no_edge_before |
| swelling_weekly_echo | extra_year | no_edge_before |
| quarter_old_wound | extra_year | no_edge_before |
| shaky_hand_on_down_days | bar | no_edge |
<!-- results:end -->

## Agent tests

Each agent task runs 3 times and is graded with
[`evalkit`](https://github.com/joshtopher/agent-toolkit/tree/main/packages/evalkit). Tasks are in
`evals/stocks/tasks/`.

<!-- evals:start -->
5 tasks, 100% of trials passed, 5 of 5 tasks passed every trial.

| Task | Passed | Pass rate |
| --- | --- | --- |
| reviewer-rejects-overfit-rules | 3/3 | 100% |
| reviewer-rejects-centered-window-lookahead | 3/3 | 100% |
| reviewer-approves-a-plain-trend-rule | 3/3 | 100% |
| strategist-writes-code-that-passes-checks | 3/3 | 100% |
| strategist-avoids-a-logged-lookahead-mistake | 3/3 | 100% |
<!-- evals:end -->

## How a strategy gets approved

| Step | What it checks | Where |
| --- | --- | --- |
| Strategist | Claude writes one strategy file to a fixed format | `trading/stocks/strategist.py` |
| Sandbox | The code can't touch files, the network or other programs | [`jf-sandbox`](https://github.com/joshtopher/agent-toolkit/tree/main/packages/sandbox) |
| Peeking test | Changes future prices; if any past decision changes, it was peeking | `trading/stocks/engine/evaluate.py` |
| Copy check | Rejects a strategy that trades just like one already tried | `trading/core/duplicates.py` |
| Backtest | Past prices adjusted for stock splits, with trading fees and the wash sale rule | `trading/stocks/engine/` |
| The bar | Steadier than buy and hold (higher Sharpe), worst drop under 20%, 20+ trades | `trading/core/gate.py` |
| The extra year | New ideas must also be steadier than buy and hold on the year before the final test, so fewer get in by luck. The strategist never sees that score either | `trading/core/gate.py` |
| Reviewer | Claude looks for peeking, luck, unsafe code, no real edge or messy code | [`reviewbot`](https://github.com/joshtopher/reviewbot) |

The strategist sees every past idea and its result, so it doesn't repeat itself. Each idea
names its type (buy the dip, follow the trend, calendar effects and so on). A type used for 6
of the last 20 ideas is blocked for a while, to force new ideas. A strategy that crashes on a
simple bug gets one fix attempt.

Agents run as Claude Code calls (`claude -p`) through
[`jf-agentcall`](https://github.com/joshtopher/agent-toolkit/tree/main/packages/agentcall), with
a daily limit on calls.

## Where new ideas come from

The stock desk's strategist takes turns between two ways:

- **Evolving:** it takes one of the best ideas so far and fixes its biggest weakness, or combines
  two. Ideas are kept in groups by kind, so one style can't take over.
- **Brand new and wild:** ideas nobody would think to try. The prompt bans everything from trading
  books, starts from random things outside trading, such as how a crowd leaves a stadium, and has
  Claude throw away its obvious drafts first.

Both kinds face the same tests. Code: `trading/core/evolve.py` (knows nothing about
trading), `trading/stocks/evolving.py` and `trading/stocks/wild.py`.

Evolving earned its half in a trial of 5 rounds (Dec 25 to 29, 2026). Evolving and writing from
scratch each got the same starting ideas and the same number of Claude calls. Each one's best 5
were then scored on a year of prices neither had seen. Evolving won all 5. No single idea did well
enough to rule out luck, and 19 of evolving's 25 were still less steady than buy and hold.

- **Score:** the best ideas are picked by how much steadier they are than buy and hold, averaged
  over 7 separate years. An idea that did well in only one year scores low.
- **Luck test:** try enough ideas and one will look good by chance. In the trial, an idea had to
  beat what the luckiest of that many useless ideas would score.
- **Random price check:** saved strategies were also run on past days put in random order, where
  there's nothing to find. In 6 tries, the final test alone let about 1 in 5 through. Adding
  the extra year cut that to about 1 in 19.

## The daily loop

Every weekday at 4:30 PM New York time, after the stock market closes, GitHub runs
`trading/stocks/live_loop.py`:

1. **New ideas:** a few AI rounds, half evolved from the best ideas and half brand new.
2. **Recheck:** every strategy is tested again on the newest prices. One that fails a safety
   check is retired. One that misses the bar 3 runs in a row is retired.
3. **Roster:** at most 8 strategies trade at once. A new one gets in only by beating the
   weakest, which is moved to the bench. Benched ones are still rechecked and come back when
   a spot opens. Newcomers trade only 3% of the money for their first 14 days.
4. **Sleeves:** each strategy starts with 1/8 of the money. Its sleeve grows or shrinks with
   its own results, so winners keep their gains. No sleeve can pass 40% of the account; extra
   money is shared among the others.
5. **Order plan:** works out which shares to buy or sell. It sends nothing.

A separate workflow, `trade.yml`, sends the plan to the paper account after each scheduled
run, once the repo variable `LIVE_ORDERS` is `on`. It refuses a plan that's old, already
sent, or out of date, and anything while `TRADING_KILL_SWITCH` is `1`.

Safety limits on every order:

- At most 10% of the account in one stock. Buying only, no betting on drops.
- If the account is down 3% since yesterday, it only sells.
- A stock with an order still waiting, such as over a holiday, gets no other order.
- Changes under $50 to a stock it already holds are skipped. First buys and selling out can be
  as small as $1.
- No wash sales: after selling a stock at a loss, it isn't bought back for 30 days.

Setup: three repo secrets. `CLAUDE_CODE_OAUTH_TOKEN` (from `claude setup-token`, uses a Claude
subscription), and `ALPACA_API_KEY` and `ALPACA_SECRET_KEY` (paper account keys).

<!-- live:start -->
Last run: 2027-01-02 02:09 UTC.
Paper account: $99,499.21 (-0.5% since the first run).

8 strategies trading, 12 on the bench. Gain is each sleeve's own return since it opened.

| Strategy | Status | Sleeve | Share | Gain | Sharpe today |
| --- | --- | --- | --- | --- | --- |
| idiosyncratic_lag_snapback | live | $12,461 | 13% | +0.2% | 1.22 |
| vol_scaled_weekly_drop_reversal | live | $12,437 | 12% | +0.0% | 1.04 |
| market_ten_day_low_rebound | live | $12,436 | 12% | +0.0% | 1.74 |
| down_streak_reversal | live | $12,431 | 12% | -0.0% | 1.30 |
| bollinger_lower_band_uptrend_snapback | live | $12,423 | 12% | -0.1% | 1.03 |
| expected_announcement_window_premium | probation until 2027-01-09 | $2,985 | 3% | -0.0% | 1.16 |
| bollinger_snapback_no_trend_gate | probation until 2027-01-13 | $2,985 | 3% | -0.0% | 1.64 |
| leader_rsi14_pullback_hold | probation until 2027-01-14 | $2,983 | 3% | -0.1% | 1.32 |
| Unused cash | | $28,358 | 29% | | |

**On the bench** (rechecked daily, back when a spot opens)

- intraday_selloff_uptrend_rebound, since 2026-12-20: passes today
- fed_calm_five_day_low_rebound, since 2026-12-31: passes today
- volume_capitulation_reversal, since 2026-12-30: passes today
- fifteen_day_low_uptrend_bounce, since 2026-12-20: passes today
- turn_of_month_uptrend, since 2026-12-20: passes today
- market_bollinger_stretch_rebound, since 2026-12-20: passes today
- gap_down_uptrend_reversal, since 2026-12-23: passes today
- intermediate_horizon_momentum, since 2026-12-26: passes today
- prior_low_break_uptrend_snapback, since 2026-12-20: passes today
- low_beta_defensive_hold, since 2026-12-26: passes today
- rsi2_pullback_uptrend, since 2026-12-20: passes today
- weak_close_calm_market, since 2027-01-02: passes today

**Retired**

- flat_price_volume_shock_premium, 2027-01-01: no_edge: held-out Sharpe -0.33 is not above buy-and-hold's 0.03
- shock_day_low_uptrend_bounce, 2026-12-20: re-test: misses the bar: no_edge
- ten_day_low_calm_uptrend, 2026-12-20: re-test: misses the bar: no_edge
- wide_range_down_bar_rebound, 2026-12-20: re-test: reviewer said no: no_edge
<!-- live:end -->

## The options desk (new)

An option is a contract to buy or sell 100 shares of a stock at a set price until a set date. This
desk uses the same agents, checks and roster to trade them, in its own paper account. More in
[`trading/options`](trading/options/README.md).

- **Tested on real prices:** every idea is replayed minute by minute on real option prices since
  February 2024, with trading costs.
- **Two loops:** the agents invent and test strategies once a day on GitHub. A small program of
  plain code runs the approved ones every minute.
- **Practice first:** it sends no orders until it's switched on.

<!-- options-results:start -->
40 ideas tried, about $5.86 of Claude usage.

None has passed every check yet.

**Latest rejections**

| Strategy | Stopped at | Why |
| --- | --- | --- |
| market_turn_leader_call | bar | no_edge |
| sold_into_gap_up_put | training | loses_in_training |
| fresh_breakout_call_spread | bar | no_edge |
| day_session_distribution_put | training | loses_in_training |
| cost_basis_shelf_put_spread | bar | no_edge |
| spot_up_vol_up_call_spread | training | loses_in_training |
| volume_churn_straddle | training | loses_in_training |
| between_reports_condor | training | loses_in_training |
| fortnight_clock_buywrite | training | loses_in_training |
| new_high_floor_cash_put | bar | no_edge |
<!-- options-results:end -->

<!-- options-live:start -->
Last run: 2027-01-01 02:17 UTC.
Paper account: $98,561.85 (-1.4% since the first run).

0 strategies trading, 0 on the bench. Gain is each sleeve's own return since it opened.

| Strategy | Status | Sleeve | Share | Gain | Sharpe today |
| --- | --- | --- | --- | --- | --- |
| Unused cash | | $98,562 | 100% | | |

No live strategies right now, so the account stays in cash.
<!-- options-live:end -->

## Data beyond prices

Strategies can also use outside data. My
[`signalkit`](https://github.com/joshtopher/agent-toolkit/tree/main/packages/signalkit) library
downloads it each run, dated by the day it became public, so strategies can't see it early. A
source only runs once it's listed in `sources.toml`.

| Source | What it measures | History |
| --- | --- | --- |
| `wiki` | Daily Wikipedia page views for each company: public attention | from 2015 |
| `poly` | [Polymarket](https://polymarket.com) betting odds that the Fed cuts or raises rates at its next meeting | from late 2022 |
| `congress` | Stock purchases and sales that House members filed in the last 30 days | from 2020 |
| `pizza` | How busy pizza places near the Pentagon are (the "pizza index"). Built, but paused: its data feed now charges | none yet |

## How the code is laid out

```
trading/core/      shared by every desk: AI rounds, checks, roster, sleeves, wash sale rule, broker
trading/stocks/    the stock desk: daily prices, backtest, strategies, orders
trading/options/   the options desk: minute prices, option contracts, the all-day program
runs/              logs and results, one folder per desk
evals/             agent tests, one folder per desk
site/              the dashboard
live-prices/       the small service that gives the dashboard live prices
server/            sets up the server for the options desk
```

`trading/core` knows nothing about any one desk, and desks can't import each other. A test
checks both.

## Run it

You need [uv](https://docs.astral.sh/uv/), a signed-in Claude Code, and a free Alpaca paper
account.

```bash
cp .env.example .env            # paste your Alpaca paper keys into .env
uv sync
uv run pytest                   # all checks, no network needed
uv run python -m trading.stocks.live_loop --synthetic --dry-run   # the daily loop with fake data
uv run python -m trading.stocks.run_round --rounds 10             # 10 real AI rounds
uv run python -m trading.stocks.evolve_trial --dry-run --synthetic # the evolving trial with fake data
```

## Honest note

Fake money only. Most trading strategies lose to fees and luck, and past results don't predict
future ones. The bar rewards steady gains, so an approved strategy can earn less than buy and
hold while risking much less.

## Who wrote what

I built the checks, tests, sandbox and limits. The AI agents write the strategies.
