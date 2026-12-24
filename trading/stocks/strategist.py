"""The stock desk's brief for the strategist agent."""

from __future__ import annotations

import inspect

from trading.core.strategist import Brief
from trading.stocks.strategies import interface

FAMILIES = {
    "dip_buying": "buy pullbacks or oversold days, usually in an uptrend (mean reversion)",
    "trend_following": "stay long while a trend holds, e.g. moving averages or slope",
    "breakout": "new highs, channel or range breaks, volatility squeezes resolving",
    "time_series_momentum": "the stock's own return over weeks or months predicts more",
    "cross_sectional_momentum": "hold stocks that rank high against the others (xs_rank_*)",
    "relative_strength": "the stock's strength or weakness against the market (mkt_close)",
    "market_regime": "trade only when the market itself (mkt_close) is in a good state",
    "volatility": "volatility targeting, compression or expansion, calm versus stressed periods",
    "calendar": "seasonality: day of week, turn of month, month of year, holidays",
    "volume": "volume or liquidity signals, accumulation and distribution",
    "alternative_data": "trades on the sig_* signal source columns (attention, odds, filings)",
    "other": "anything that fits none of the above",
}

BRIEF = Brief(
    system=(
        "You are the strategist on a paper-trading research team. You write one daily-bar trading "
        "strategy at a time as a single Python file. Your code runs in a sandbox, is checked for "
        "lookahead bias, backtested with fees and slippage on held-out data you never see, and "
        "reviewed before anything is approved. Prefer simple, robust ideas over clever curve fits."
    ),
    contract=inspect.getdoc(interface),
    families=FAMILIES,
    bar=(
        "To be approved it must beat buy-and-hold's Sharpe ratio on the held-out period, keep "
        "max drawdown under 20% and make at least 20 trades across all symbols."
    ),
)
