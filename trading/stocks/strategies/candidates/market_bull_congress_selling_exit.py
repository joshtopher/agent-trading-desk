"""market_bull_congress_selling_exit: Hold stocks only when SPY and the stock are both above their 200d SMAs, a healthy bull regime.
Step aside while House members' 30d sales of the stock reach 3+ and outnumber purchases, since insider-style selling flags trouble."""

import numpy as np
import pandas as pd


def generate_signals(bars: pd.DataFrame) -> pd.Series:
    close = bars["close"]
    mkt = bars["mkt_close"]
    stock_up = close > close.rolling(200).mean()
    mkt_up = mkt > mkt.rolling(200).mean()

    if "sig_congress_sells_30d" in bars.columns:
        sells = bars["sig_congress_sells_30d"].fillna(0)
    else:
        sells = pd.Series(0.0, index=bars.index)
    if "sig_congress_buys_30d" in bars.columns:
        buys = bars["sig_congress_buys_30d"].fillna(0)
    else:
        buys = pd.Series(0.0, index=bars.index)

    selling_pressure = (sells >= 3) & (sells > buys)

    sig = (stock_up & mkt_up & ~selling_pressure).astype(float)
    return sig.fillna(0.0)
