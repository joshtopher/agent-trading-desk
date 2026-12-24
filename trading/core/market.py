"""What the whole market did over the same days as the account, so its results have something to
compare with. The dashboard draws both.

An index can't be bought, so each one is read from a fund that copies it, dividends included.

uv run python -m trading.core.market   # fill in the saved dashboard data, without a daily run
"""

from __future__ import annotations

import json
from datetime import UTC, date, datetime, timedelta
from zoneinfo import ZoneInfo

import pandas as pd

from trading.core.paths import Paths

FUNDS = {"SPY": "S&P 500", "QQQ": "Nasdaq 100"}
NEW_YORK = ZoneInfo("America/New_York")
DATA_DELAY = timedelta(minutes=16)  # the free plan refuses the last 15 minutes


def fetch_closes(start: date, now: datetime | None = None) -> dict[str, pd.Series]:
    """{fund: its closing price per day}, from a week before `start` to the last finished day."""
    from alpaca.data.enums import Adjustment, DataFeed
    from alpaca.data.historical import StockHistoricalDataClient
    from alpaca.data.requests import StockBarsRequest
    from alpaca.data.timeframe import TimeFrame

    from trading.core.alpaca_paper import require_keys

    now = now or datetime.now(UTC)
    request = StockBarsRequest(
        symbol_or_symbols=list(FUNDS),
        timeframe=TimeFrame.Day,
        start=datetime.combine(start - timedelta(days=7), datetime.min.time(), tzinfo=UTC),
        end=now - DATA_DELAY,
        adjustment=Adjustment.ALL,
        feed=DataFeed.SIP,
    )
    bars = StockHistoricalDataClient(*require_keys("stocks")).get_stock_bars(request).data
    return {
        fund: finished_days(
            pd.Series({pd.Timestamp(b.timestamp.date()): float(b.close) for b in bars[fund]}), now
        )
        for fund in FUNDS
    }


def finished_days(closes: pd.Series, now: datetime) -> pd.Series:
    """Leave out today while the market is still open."""
    ny = now.astimezone(NEW_YORK)
    return closes[closes.index < pd.Timestamp(ny.date() + timedelta(days=ny.hour >= 16))]


def lines(dates: list[str], closes: dict[str, pd.Series]) -> list[dict]:
    """Each fund's last close on each of the account's dates. On a weekend that's Friday's, just
    as the account keeps Friday's value."""
    out = []
    for fund, series in closes.items():
        prices = [series.sort_index().asof(pd.Timestamp(d)) for d in dates]
        if any(pd.isna(p) for p in prices):
            continue
        out.append(
            {"fund": fund, "name": FUNDS[fund], "closes": [round(float(p), 4) for p in prices]}
        )
    return out


def market_lines(dates: list[str]) -> list[dict]:
    """The market over the account's dates. Empty if prices can't be read: the daily run and the
    rest of the page don't depend on it."""
    if not dates:
        return []
    try:
        return lines(dates, fetch_closes(date.fromisoformat(dates[0])))
    except Exception as exc:
        print(f"No market comparison today: {type(exc).__name__}: {str(exc)[:200]}")
        return []


def main() -> int:
    from trading.core.history import account_by_day

    paths = Paths()
    path = paths.site / "strategies.json"
    history = json.loads(path.read_text("utf-8"))
    history["account"] = account_by_day(paths)
    history["market"] = market_lines([a["date"] for a in history["account"]])
    path.write_text(json.dumps(history, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({k: history[k] for k in ("account", "market")}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
