# The options desk

The same AI agents as the stock desk, trading options instead of stocks. Fake money only.

## Words used here

- **Option:** a contract for the right to buy or sell 100 shares of a stock at a set price until
  a set date.
- **Call:** an option to buy. It gains when the stock rises. **Put:** an option to sell. It gains
  when the stock falls.
- **Strike:** the set price. **Expiry:** the last day the contract counts.
- **Premium:** the price of an option. A buyer pays it. A seller is paid it up front and takes on
  the risk.
- **Implied volatility:** how much the options market expects a stock to jump around. When it's
  high, options cost more.

## How it works

| Part | What it does | Where |
| --- | --- | --- |
| Daily run | On GitHub, every weekday after the stock desk's run: agents write strategies, each is tested on real past prices, the best 8 stay | `daily_loop.py` |
| Trading program | On a small server: checks prices every minute while the market is open and trades | `live/fast_loop.py` |
| Free trading program | On GitHub: trades Big bets and strategies on trial, see below | `live/free_run.py` |

A strategy names one kind of position (`structures.py` lists all ten) and says, minute by
minute, when to hold it. The desk picks the real contracts.

## Testing on the past

- 21 stocks: 20 big ones whose options trade heavily, plus SPY.
- Real option prices since February 2024, the oldest Alpaca has. Stock prices by the minute.
- A strategy decides on one minute's prices and trades at the next minute's, using only contracts
  that traded the day before.
- It buys above and sells below the last trade, and pays fees, so results aren't too rosy.
- The last 6 months are kept unseen, and a strategy has to beat just owning the stocks there. The
  agent that writes strategies is told only whether an idea passed, not its score.
- Each new idea gets two improvements first, using only the earlier months. An idea that still
  loses there never takes the final test.
- Each round asks for a different kind of position, so the ideas aren't all alike.
- After a position loses money, that stock is off limits for 30 days (the wash sale rule).

What it leaves out: past prices are trades, not the exact buying and selling prices, so costs are
an estimate. Dividends and early exercise aren't counted.

## Trading for free on GitHub

`live/free_run.py` runs on GitHub while the market is open and sends orders to the practice
account. GitHub starts it late on some days, so a trade can be missed or come later than in the
tests. The program keeps no notes: it reads its own past orders from the broker. Each order has a
name made from the strategy and the day, and the broker refuses the same name twice, so nothing is
ever bought twice.

It trades two groups:

- **On trial** (`runs/options/trials.json`): strategies that didn't pass every check but came
  close. Each has $12,500 and stops for good after losing a set share of it.
- **Big bets** (`bigbets/`): long shots, see the next part.

If one group loses money on a stock, both leave it alone for 30 days. The kill switch stops both:
add the file `runs/KILL_SWITCH`, or set `TRADING_KILL_SWITCH` to `1`.

## Big bets

A riskier group with its own prompt, rules and money.

- It only buys options, so a bet can lose what it cost and nothing more. Most do.
- It can put any share of its money into one bet, and there's no limit on how far it may fall.
- It's judged on money made: an idea passes if it ends the last 6 months with more than keeping
  the 21 stocks would have, after 10 bets or more.
- One lucky win can make a whole result. So every result also shows how many bets lost it all, how
  much of the winnings came from the best bet, and what would be left without it.
- Cheap options have wide gaps between buying and selling prices. The tests pay at least 2 cents a
  share each way, skip options under $0.05, and never buy more than a fifth of what was traded.

`bigbets/strategist.py` is the prompt, and `runs/bigbets/roster.json` lists what's trading.

## Practice first

`fast_loop.py` sends nothing unless it runs with `--send` **and** the repo variable
`OPTIONS_ORDERS` is `on`. Otherwise it practices: it makes every decision and keeps score, without
sending an order. `TRADING_KILL_SWITCH` set to `1` stops both desks.

```bash
uv run python -m trading.options.daily_loop --synthetic --dry-run   # the daily run on fake data
uv run python -m trading.options.live.fast_loop                     # practice; needs the keys
```

[`server/setup.sh`](../../server/setup.sh) sets up the server.
