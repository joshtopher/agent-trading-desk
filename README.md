# agent-trading-desk

A team of AI agents invents, tests and reviews trading strategies, on paper money only.
The point is the engineering: AI writes the code, and nothing it writes is trusted until it
passes a sandbox, a lookahead test, a backtest bar on data it never saw, and a reviewer.

```
strategist (Claude)  ->  sandbox + contract + lookahead test  ->  backtest on held-out data
        ^                                                              |
        |                                                         bar: beat buy-and-hold
        +------ every rejection, with its reason, goes back ----  reviewer (Claude)
```

Two steps are plain code, so the AI never grades its own work alone.

## Results

<!-- results:start -->
53 rounds, 8 approved, estimated model spend $4.52.

| Strategy | Held-out return | Sharpe | Max drawdown | Trades |
| --- | --- | --- | --- | --- |
| Buy-and-hold (baseline) | 4.5% | 0.56 | 15.8% | 0 |
| rsi2_pullback_uptrend | 2.8% | 1.15 | 3.7% | 109 |
| down_streak_reversal | 1.0% | 0.73 | 1.2% | 94 |
| ten_day_low_calm_uptrend | 1.5% | 0.67 | 2.4% | 102 |
| turn_of_month_uptrend | 5.0% | 1.57 | 2.7% | 112 |
| bollinger_lower_band_uptrend_snapback | 3.5% | 1.83 | 1.7% | 39 |
| shock_day_low_uptrend_bounce | 1.3% | 0.91 | 1.4% | 116 |
| market_ten_day_low_rebound | 5.2% | 1.84 | 1.9% | 198 |
| market_bollinger_stretch_rebound | 3.1% | 1.07 | 2.0% | 48 |

**Recent rejections**

| Strategy | Caught at | Reason |
| --- | --- | --- |
| leader_laggard_rank_rebound | bar | no_edge |
| idiosyncratic_lag_snapback | review | no_edge |
| pullback_reclaim_breakout | bar | no_edge |
| intraday_selloff_uptrend_rebound | bar | no_edge |
| relative_ratio_low_leader_rebound | review | no_edge |
| leader_rsi14_oversold_hold | bar | no_edge |
| monthly_loser_uptrend_reversal | review | no_edge |
| momentum_stock_seven_day_low | bar | no_edge |
| prior_low_break_uptrend_snapback | bar | no_edge |
| fifteen_day_low_uptrend_bounce | review | no_edge |
<!-- results:end -->

## Agent pass rates

Each agent task runs 3 times and is graded on the result with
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

## How it works

| Step | What it is | Where |
| --- | --- | --- |
| Strategist | Claude writes one strategy file per round to a fixed interface | `trading/strategist/` |
| Sandbox | Import allowlist, banned calls, separate process, timeout, no network | [`jf-sandbox`](https://github.com/joshtopher/agent-toolkit/tree/main/packages/sandbox) |
| Lookahead test | Scrambles future bars; any change to a past signal fails the strategy | `trading/engine/evaluate.py` |
| Duplicate check | Rejects a strategy whose training-period trades match one already tried, before any backtest or review | `trading/engine/duplicates.py` |
| Backtest | Equal weight, long only, 1 bp fee + 5 bp slippage, last ~6 months held out | `trading/engine/backtest.py` |
| Bar | Beat buy-and-hold's held-out Sharpe, drawdown under 20%, 20+ trades | `trading/engine/gate.py` |
| Reviewer | Claude with fixed reason codes: lookahead, overfitting, unsafe, no edge, messy | [`reviewbot`](https://github.com/joshtopher/reviewbot) |

Agents run as headless Claude Code calls (`claude -p`) through
[`jf-agentcall`](https://github.com/joshtopher/agent-toolkit/tree/main/packages/agentcall),
with schema-checked JSON, no tools, a cost log and a daily cap. The strategist only ever sees
training-period results, never the held-out numbers. It also gets a one-line list of every idea
tried so far, with its outcome, so it doesn't resubmit old ideas under new names. Each idea
names its strategy family (dip buying, trend following, breakout, momentum across stocks,
relative strength, market regime, volatility, calendar, volume); a family used for 6 of the
last 20 ideas is rejected before testing, so the strategist has to try something new. Bars come
with market context (SPY's close and each stock's return rank against the others), so ideas
can look across stocks. A strategy that crashes on a plain code bug gets one fix attempt.

Files are the hand-offs: candidates land in `trading/strategies/candidates/`, approved ones
move to `trading/strategies/approved/`, and every round appends to `runs/rounds.jsonl`
(rejections also go to `runs/rejections.jsonl`).

## Paper trading

`plan_orders.py` reads the Alpaca **paper** account, turns the approved strategies' latest
signals into orders and writes them to `runs/order_plan.json`. It sends them only with `--submit`
and a yes at the prompt, and the client is hard-wired to paper trading. Hard limits, in plain code:

- At most 10% of the account in any one symbol, long only, whole shares.
- Down 3% since the last close: no new buys, sells only.
- Kill switch: create `runs/KILL_SWITCH` (or set `TRADING_KILL_SWITCH=1`) and no orders are planned.
- Orders under $50 are skipped, so small drifts don't pay fees for nothing.

## Live loop (version 3)

Every weekday after the US close, a scheduled GitHub Actions job (`.github/workflows/live.yml`)
runs `live_loop.py`:

1. **New strategies:** a few AI rounds, under the same daily cap.
2. **Recheck:** every live and benched strategy is tested again on the newest held-out window.
   A safety failure retires it at once; missing the bar three runs in a row retires it to
   `trading/strategies/retired/`.
3. **Roster:** at most 8 strategies trade at once (repo variable `ROSTER_CAP`). When a new one
   pushes the roster over, the one with the weakest held-out Sharpe moves to
   `trading/strategies/benched/`, still rechecked daily, and the best benched one comes back
   when a slot opens. Once the roster has been full, a strategy that joins it is on probation
   for 14 days at a fixed 3%; the first 8 start at full weight.
4. **Sleeves:** each live strategy owns a slice of the money that grows or shrinks with its own
   results only (`trading/live/sleeves.py`), so winners compound and a loser only loses its
   own money. A new strategy starts with 1/8 of the money (3% while on probation); no sleeve
   may pass 40% of the account, and the excess goes to a cash reserve. The reserve keeps only
   what's spoken for (empty slots and probation top-ups); the rest is shared among sleeves
   under the cap. A benched or retired strategy's sleeve is closed into the reserve.
5. **Order plan:** `plan_orders.py` plans paper orders to those weights under the limits
   above and commits them to `runs/order_plan.json`. The loop never sends orders.

Steps 2 to 5 are plain code with no AI in them. Each run commits the roster, sleeves and logs
back to `runs/`, and updates the table below.

Setup: three repository secrets, `CLAUDE_CODE_OAUTH_TOKEN` (from `claude setup-token`, so the
AI rounds count against a Claude subscription instead of API billing), `ALPACA_API_KEY` and
`ALPACA_SECRET_KEY` (paper keys). Without them the job skips what it can't do and says why.
**Sending is a separate workflow**, `.github/workflows/trade.yml`, which runs
`send_orders.py`. It runs after each scheduled live loop run once the repository variable
`LIVE_ORDERS` is `on`, or when you start it by hand. It refuses a plan more than 12 hours old,
a plan it already sent, a plan made before the account's positions changed, and everything
while the variable `TRADING_KILL_SWITCH` is `1`.

<!-- live:start -->
Last run: 2026-12-20 04:51 UTC.
Paper account: $100,000.00 (+0.0% since the first live run).

Roster: 8 live, 0 on the bench. Gain is the sleeve's own return since it opened.

| Strategy | Status | Sleeve | Share | Gain | Held-out Sharpe today |
| --- | --- | --- | --- | --- | --- |
| bollinger_lower_band_uptrend_snapback | live | $12,500 | 12% | +0.0% | 1.83 |
| down_streak_reversal | live | $12,500 | 12% | +0.0% | 0.73 |
| market_bollinger_stretch_rebound | live | $12,500 | 12% | +0.0% | 1.07 |
| market_ten_day_low_rebound | live | $12,500 | 12% | +0.0% | 1.84 |
| rsi2_pullback_uptrend | live | $12,500 | 12% | +0.0% | 1.15 |
| shock_day_low_uptrend_bounce | live | $12,500 | 12% | +0.0% | 0.91 |
| ten_day_low_calm_uptrend | live | $12,500 | 12% | +0.0% | 0.67 |
| turn_of_month_uptrend | live | $12,500 | 12% | +0.0% | 1.57 |
| Reserve (cash) | | $0 | 0% | | |
<!-- live:end -->

## Signal sources

Strategies can also trade on data beyond prices. A collector in `trading/sources/` is plain
code with no AI in it: the live loop runs it outside the sandbox and saves its data to
`signals/<name>.csv`, dated by when the information became public, not when it happened.
Strategies see it as extra `sig_<source>_<field>` columns, holding only what was public by that
day, and the lookahead test scrambles those columns too. A collector runs only once its name
is listed in `sources.toml`.

| Source | Collector | History | Status |
| --- | --- | --- | --- |
| Wikipedia page views per company | `wiki` | daily from July 2015, free | on (approved Dec 19) |
| Polymarket odds of a Fed cut or hike at the next meeting | `poly` | daily from late 2022, free | on (approved Dec 19) |
| House members' disclosed trades per stock, last 30 days | `congress` | official House filings, free | approved; being rebuilt on the official filings |

## Run it

You need [uv](https://docs.astral.sh/uv/), a signed-in Claude Code, and a free Alpaca paper
account. The shared libraries install from
[agent-toolkit](https://github.com/joshtopher/agent-toolkit) and
[reviewbot](https://github.com/joshtopher/reviewbot), pinned to commits in `pyproject.toml`.

```bash
cp .env.example .env            # paste your Alpaca PAPER keys into .env
uv sync
uv run pytest                   # all checks, no network needed
uv run python run_round.py --dry-run --synthetic --rounds 3   # pipeline check, no agents
uv run python run_round.py --rounds 10 --update-readme        # the real thing
uv run python run_evals.py --update-readme                    # agent pass rates, ~15 calls
uv run python live_loop.py --synthetic --dry-run              # the daily loop, no network
```

`--daily-cap` (default 40) limits agent calls per day so a loop can't use up a Claude plan.

## Honest note

Paper money only. Most retail strategies lose to fees and noise, and past backtests don't
predict returns. The bar rewards risk-adjusted return (Sharpe ratio), so an approved
strategy can earn less than buy-and-hold while taking far less risk. Version 1 uses daily bars from Alpaca's free IEX feed, which covers a slice of
market volume.

## What I wrote and what the AI wrote

I built the harness, tests, sandbox and guardrails. The agents write the strategies.
