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
        "is approved. Costs are high in options, so prefer few, well-chosen trades and simple, "
        "robust ideas over clever curve fits."
    ),
    contract=inspect.getdoc(interface),
    families=FAMILIES,
    bar=(
        "It manages $12,500: each position uses about a fifth of that, in whole contracts, and "
        "is skipped when the cash isn't there. To be approved it must beat the Sharpe ratio of "
        "buying and keeping these stocks on the held-out period, keep max drawdown under 20% "
        "and make at least 20 trades across all symbols."
    ),
)
