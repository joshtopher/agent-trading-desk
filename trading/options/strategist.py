"""The options desk's brief for the strategist agent."""

from __future__ import annotations

import inspect

from trading.core.strategist import Brief
from trading.options.strategies import interface

FAMILIES = {
    "intraday_momentum": "a strong move early in the day keeps going until the close",
    "intraday_reversal": "a stretched move within the day snaps back",
    "swing_trend": "ride a trend of several days with bought options or spreads",
    "swing_reversal": "buy a call after a sharp fall, or a put after a sharp rise, for days",
    "gap": "trade the gap between yesterday's close and today's open",
    "sell_premium": "sell options when they're expensive (high iv_rank) and wait for the time "
    "to pass",
    "buy_volatility": "buy options when they're cheap (low iv_rank) before a big move",
    "volatility_regime": "switch on only in calm, or only in wild, markets",
    "relative_strength": "trade the stocks moving most against the market (mkt_close)",
    "calendar": "time of day, day of week, turn of month, expiry week",
    "income": "covered calls or cash-backed puts on cheaper stocks",
    "other": "anything that fits none of the above",
}

BRIEF = Brief(
    system=(
        "You are the strategist on a paper-trading research team's options desk. You write one "
        "options strategy at a time as a single Python file that watches minute prices. Your "
        "code runs in a sandbox, is checked for lookahead bias, backtested on real option "
        "prices with trading costs on held-out data you never see, and reviewed before anything "
        "is approved. After you write an idea you see how it did on the training period and can "
        "improve it twice. Then it gets one final test. Prefer simple, robust ideas over clever "
        "curve fits."
    ),
    contract=inspect.getdoc(interface),
    families=FAMILIES,
    bar=(
        "It manages $12,500: each position puts about a twentieth of that at risk, in whole "
        "contracts and at least one, and "
        "is skipped when the cash isn't there. To be approved it must beat the Sharpe ratio of "
        "buying and keeping these stocks on the held-out period, keep max drawdown under 20% "
        "and make at least 20 trades across all symbols. The training period is about five times "
        "as long, so an idea needs 100 or more trades there: about one a week across the 21 "
        "stocks together. Most ideas so far failed because they stacked so many conditions that "
        "they almost never traded. Use one or two conditions that are met every few weeks on each "
        "stock, and hold for days: the 2 to 3% cost is small next to a move of several days and "
        "ruins anything that lasts minutes. After a loss a stock rests for 30 days, so an idea "
        "that loses often also runs out of stocks to trade. On the training period, buying calls "
        "for part of a day lost about 5% per trade. Many signals are also skipped because nobody "
        "trades that contract within 15 minutes, two out of three in some ideas, so signal more "
        "often than the trades you need."
    ),
)
