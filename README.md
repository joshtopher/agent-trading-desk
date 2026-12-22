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
  backtest on recent months held out from training, all following the wash sale rule.
- **Daily loop:** new ideas, a recheck of every strategy, the best 8 kept, paper orders sent.
- **Built with:** Python, Claude Code, Alpaca (a broker with a fake-money account), GitHub
  Actions and Pages, and my own libraries
  [agent-toolkit](https://github.com/joshtopher/agent-toolkit) and
  [reviewbot](https://github.com/joshtopher/reviewbot).

```
strategist (Claude) writes a strategy
   -> safety checks: sandbox, no peeking at the future, no copies
   -> backtest: would it have made money on recent months held out from training?
   -> reviewer (Claude) looks for cheating or luck
   -> every rejection, with its reason, goes back to the strategist
```

## Words used here

- **Strategy:** a rule that says, each day, how much of a stock to own (from none to all).
- **Paper trading:** trading with fake money at a real broker ([Alpaca](https://alpaca.markets)), so nothing real is at risk.
- **Backtest:** running a strategy on past prices to see how it would have done.
- **Unseen months:** the last ~6 months of prices, held out from training. The strategist isn't shown these prices, but rejection notes can tell it how earlier ideas did on them, so later ideas could still be tuned to fit them.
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

Strategies trade a fixed list of 100 US stocks (`trading/engine/data.py`), picked by these rules:

- **Half big, half mid-size:** about 50 of the biggest, most-watched companies, and about 50
  mid-size consumer, travel and retail companies that get less attention.
- **Long history:** each has traded under the same ticker since 2018, so every backtest covers
  the same years.
- **Easy to trade:** all are heavily traded on US exchanges, so prices are real and orders fill.
- **SPY included:** a fund holding the 500 biggest US companies, used as "the market".

## Results

Strategies still in play (trading or on the bench), against buy and hold.

<!-- results:start -->
83 ideas tried, about $6.30 of Claude usage.

Numbers from the newest recheck, on the unseen months, with the wash sale rule.

| Strategy | Return | Sharpe | Worst drop | Trades |
| --- | --- | --- | --- | --- |
| Buy and hold (benchmark) | 0.9% | 0.18 | 9.9% | 1 |
| market_ten_day_low_rebound | 3.6% | 2.43 | 0.8% | 948 |
| vol_scaled_weekly_drop_reversal | 1.4% | 1.78 | 0.7% | 198 |
| idiosyncratic_lag_snapback | 0.7% | 1.39 | 0.6% | 223 |
| fed_calm_five_day_low_rebound | 0.8% | 1.12 | 0.4% | 178 |
| volume_capitulation_reversal | 1.1% | 1.09 | 0.7% | 368 |
| down_streak_reversal | 0.8% | 0.99 | 0.6% | 531 |
| gap_down_uptrend_reversal | 1.4% | 0.98 | 1.0% | 921 |
| bollinger_lower_band_uptrend_snapback | 0.7% | 0.95 | 0.8% | 195 |
| fifteen_day_low_uptrend_bounce (benched) | 0.9% | 0.84 | 1.4% | 513 |
| turn_of_month_uptrend (benched) | 1.6% | 0.80 | 1.2% | 602 |
| prior_low_break_uptrend_snapback (benched) | 1.2% | 0.70 | 1.3% | 1062 |
| intraday_selloff_uptrend_rebound (benched) | 0.7% | 0.66 | 0.6% | 606 |
| rsi2_pullback_uptrend (benched) | 0.7% | 0.55 | 1.3% | 604 |
| market_bollinger_stretch_rebound (benched) | 1.5% | 0.53 | 3.2% | 378 |

**Latest rejections**

| Strategy | Stopped at | Why |
| --- | --- | --- |
| twenty_day_high_congress_calm_hold | bar | no_edge |
| newsless_bollinger_dip_snapback | duplicate | duplicate |
| fed_easing_bias_dip_snapback | bar | no_edge |
| congress_buy_laggard_rebound | bar | no_edge |
| quiet_drawdown_turn_up_bounce | bar | no_edge |
| fed_calm_two_day_flush_bounce | bar | no_edge |
| congress_unsold_zscore_dip | duplicate | duplicate |
| pre_holiday_drift_uptrend | review | no_edge |
| smooth_path_momentum_hold | bar | no_edge |
| selloff_day_resilience_hold | review | no_edge |
<!-- results:end -->

## Agent tests

Each agent task runs 3 times and is graded with
[`evalkit`](https://github.com/joshtopher/agent-toolkit/tree/main/packages/evalkit). Tasks are in
`evals/tasks/`.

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
| Strategist | Claude writes one strategy file to a fixed format | `trading/strategist/` |
| Sandbox | The code can't touch files, the network or other programs | [`jf-sandbox`](https://github.com/joshtopher/agent-toolkit/tree/main/packages/sandbox) |
| Peeking test | Changes future prices; if any past decision changes, it was peeking | `trading/engine/evaluate.py` |
| Copy check | Rejects a strategy that trades just like one already tried | `trading/engine/duplicates.py` |
| Backtest | Past prices, with trading fees and the wash sale rule | `trading/engine/backtest.py`, `wash_rule.py` |
| The bar | Steadier than buy and hold (higher Sharpe), worst drop under 20%, 20+ trades | `trading/engine/gate.py` |
| Reviewer | Claude looks for peeking, luck, unsafe code, no real edge or messy code | [`reviewbot`](https://github.com/joshtopher/reviewbot) |

The strategist sees every past idea and its result, so it doesn't repeat itself. Each idea
names its type (buy the dip, follow the trend, calendar effects and so on). A type used for 6
of the last 20 ideas is blocked for a while, to force new ideas. A strategy that crashes on a
simple bug gets one fix attempt.

Agents run as Claude Code calls (`claude -p`) through
[`jf-agentcall`](https://github.com/joshtopher/agent-toolkit/tree/main/packages/agentcall), with
a daily limit on calls.

## The daily loop

Every weekday at 4:30 PM New York time, after the stock market closes, GitHub runs
`live_loop.py`:

1. **New ideas:** a few AI rounds.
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
- Orders under $50 are skipped.
- No wash sales: after selling a stock at a loss, it isn't bought back for 30 days.

Setup: three repo secrets. `CLAUDE_CODE_OAUTH_TOKEN` (from `claude setup-token`, uses a Claude
subscription), and `ALPACA_API_KEY` and `ALPACA_SECRET_KEY` (paper account keys).

<!-- live:start -->
Last run: 2026-12-22 02:50 UTC.
Paper account: $99,980.74 (-0.0% since the first run).

8 strategies trading, 6 on the bench. Gain is each sleeve's own return since it opened.

| Strategy | Status | Sleeve | Share | Gain | Sharpe today |
| --- | --- | --- | --- | --- | --- |
| volume_capitulation_reversal | live | $12,503 | 13% | +0.0% | 1.09 |
| fed_calm_five_day_low_rebound | live | $12,502 | 13% | +0.0% | 1.12 |
| market_ten_day_low_rebound | live | $12,502 | 13% | +0.0% | 2.43 |
| down_streak_reversal | live | $12,501 | 13% | -0.0% | 0.99 |
| idiosyncratic_lag_snapback | live | $12,497 | 12% | -0.0% | 1.39 |
| gap_down_uptrend_reversal | live | $12,495 | 12% | -0.1% | 0.98 |
| vol_scaled_weekly_drop_reversal | live | $12,494 | 12% | -0.1% | 1.78 |
| bollinger_lower_band_uptrend_snapback | live | $12,487 | 12% | -0.1% | 0.95 |
| Unused cash | | $0 | 0% | | |

**On the bench** (rechecked daily, back when a spot opens)

- fifteen_day_low_uptrend_bounce, since 2026-12-20: passes today
- turn_of_month_uptrend, since 2026-12-20: passes today
- prior_low_break_uptrend_snapback, since 2026-12-20: passes today
- intraday_selloff_uptrend_rebound, since 2026-12-20: passes today
- rsi2_pullback_uptrend, since 2026-12-20: passes today
- market_bollinger_stretch_rebound, since 2026-12-20: passes today

**Retired**

- shock_day_low_uptrend_bounce, 2026-12-20: re-test: misses the bar: no_edge
- ten_day_low_calm_uptrend, 2026-12-20: re-test: misses the bar: no_edge
- wide_range_down_bar_rebound, 2026-12-20: re-test: reviewer said no: no_edge
<!-- live:end -->

## Data beyond prices

Strategies can also use outside data. A collector in `trading/sources/` downloads it each run,
dated by the day it became public, so strategies can't see it early. A collector only runs
once it's listed in `sources.toml`.

| Source | What it measures | History |
| --- | --- | --- |
| `wiki` | Daily Wikipedia page views for each company: public attention | from 2015 |
| `poly` | [Polymarket](https://polymarket.com) betting odds that the Fed cuts or raises rates at its next meeting | from late 2022 |
| `congress` | Stock purchases and sales that House members filed in the last 30 days | from 2020 |
| `pizza` | How busy pizza places near the Pentagon are (the "pizza index"). Built, but paused: its data feed now charges | none yet |

## Run it

You need [uv](https://docs.astral.sh/uv/), a signed-in Claude Code, and a free Alpaca paper
account.

```bash
cp .env.example .env            # paste your Alpaca paper keys into .env
uv sync
uv run pytest                   # all checks, no network needed
uv run python live_loop.py --synthetic --dry-run   # the daily loop with fake data
uv run python run_round.py --rounds 10             # 10 real AI rounds
```

## Honest note

Fake money only. Most trading strategies lose to fees and luck, and past results don't predict
future ones. The bar rewards steady gains, so an approved strategy can earn less than buy and
hold while risking much less.

## Who wrote what

I built the checks, tests, sandbox and limits. The AI agents write the strategies.
