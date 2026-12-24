"""A stock split isn't a loss. Past prices are adjusted for it, and orders use the real price."""

import json
import os
from datetime import UTC, datetime

import numpy as np
import pandas as pd
import pytest

from trading.core import pipeline
from trading.core.paths import Paths
from trading.stocks import retest
from trading.stocks.engine import data
from trading.stocks.engine.backtest import run_backtest
from trading.stocks.engine.evaluate import evaluate_candidate

NOW = datetime(2026, 12, 11, 22, 0, tzinfo=UTC)
DAYS = pd.bdate_range(end="2026-12-11", periods=300)
SPLIT = 250  # a 10-for-1 split on this day
WORTH = 100 * 1.001 ** np.arange(len(DAYS))  # what one share bought on day one is worth
TREND = """
def generate_signals(bars):
    close = bars["close"]
    return (close > close.rolling(50).mean()).astype(float)
"""


class FakeAlpaca:
    """Answers as Alpaca does: raw prices drop on the split day, adjusted ones don't."""

    def __init__(self):
        self.requests = []

    def get_stock_bars(self, request):
        self.requests.append(request)
        raw = np.where(np.arange(len(DAYS)) < SPLIT, WORTH * 10, WORTH)
        close = raw if request.adjustment.value == "raw" else WORTH
        symbols = request.symbol_or_symbols
        frames = []
        for symbol in [symbols] if isinstance(symbols, str) else symbols:
            stamps = (DAYS + pd.Timedelta(hours=5)).tz_localize("UTC")
            index = pd.MultiIndex.from_product([[symbol], stamps], names=["symbol", "timestamp"])
            frames.append(
                pd.DataFrame(
                    {c: close for c in ("open", "high", "low", "close")} | {"volume": 1e6}, index
                )
            )
        df = pd.concat(frames)
        return type("Bars", (), {"df": df[df.index.get_level_values(1) >= stamp(request.start)]})


def stamp(when):
    when = pd.Timestamp(when)
    return when if when.tzinfo else when.tz_localize("UTC")


@pytest.fixture
def alpaca(monkeypatch):
    fake = FakeAlpaca()
    monkeypatch.setattr(data, "_client", lambda: fake)
    return fake


def test_holding_through_a_split_loses_nothing(alpaca, tmp_path):
    bars = data.load_bars(["AAA"], cache_dir=tmp_path)
    moves = bars["AAA"]["close"].pct_change().dropna()
    assert moves.min() > 0  # it rose every day, the split day too
    hold = pd.Series(1.0, index=bars["AAA"].index)
    result = run_backtest({"AAA": hold}, bars, fee_bps=0, slippage_bps=0)
    assert result.max_drawdown == 0
    assert result.total_return == pytest.approx(WORTH[-1] / WORTH[0] - 1)


def test_a_trend_strategy_stays_in_through_a_split(alpaca, tmp_path):
    bars = data.load_bars(["AAA"], cache_dir=tmp_path)
    result = evaluate_candidate(TREND, bars, signals=pd.DataFrame())
    assert result.ok, result.error
    assert (result.positions["AAA"].iloc[SPLIT - 5 : SPLIT + 20] == 1).all()


def test_past_prices_come_from_every_exchange(alpaca, tmp_path):
    data.load_bars(["AAA"], cache_dir=tmp_path)
    assert alpaca.requests[0].feed.value == "sip"
    assert alpaca.requests[0].start.year == 2018


def test_orders_are_sized_from_the_real_price(alpaca):
    prices = data.real_prices(["AAA", "BBB"], NOW)
    assert alpaca.requests[0].adjustment.value == "raw"
    assert prices == {"AAA": pytest.approx(WORTH[-1]), "BBB": pytest.approx(WORTH[-1])}


def test_prices_saved_on_an_earlier_day_are_downloaded_again(alpaca, tmp_path):
    data.load_bars(["AAA"], cache_dir=tmp_path)
    data.load_bars(["AAA"], cache_dir=tmp_path)
    assert len(alpaca.requests) == 1  # today's file is reused
    old = datetime(2026, 1, 2, tzinfo=UTC).timestamp()
    os.utime(tmp_path / "AAA.csv", (old, old))
    data.load_bars(["AAA"], cache_dir=tmp_path)
    assert len(alpaca.requests) == 2


def test_the_strategist_reads_the_rescored_training_results(tmp_path):
    paths = Paths(tmp_path)
    paths.candidates.mkdir(parents=True)
    paths.runs.mkdir(parents=True)
    (paths.candidates / "trend.py").write_text(TREND)
    row = {"name": "trend", "thesis": "t", "stage": "bar", "reason": "no_edge", "approved": False}
    row |= {"train": {"sharpe": 99.0}, "holdout": {"sharpe": 88.0}}
    for log in (paths.rounds, paths.rejections):
        log.write_text(json.dumps(row) + "\n")
    retest.main(["--synthetic", "--dry-run", "--root", str(tmp_path)])
    new = json.loads(paths.retest.read_text())["results"][0]
    (told,) = pipeline.recent_rejections(paths)
    assert told["train"] == new["train"] != row["train"]
    assert (paths.fingerprints / "trend.npz").stat().st_size > 0  # the copy check's record too
