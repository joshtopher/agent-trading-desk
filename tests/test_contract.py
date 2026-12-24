import pandas as pd
import pytest

from trading.stocks.engine.data import synthetic_bars
from trading.stocks.strategies.baselines import buy_and_hold, ma_cross
from trading.stocks.strategies.interface import ContractError, validate_positions


@pytest.mark.parametrize("strategy", [buy_and_hold, ma_cross])
def test_baselines_fill_the_contract(strategy):
    bars = synthetic_bars(300)
    out = validate_positions(strategy.generate_signals(bars), bars)
    assert out.between(0, 1).all()


def test_rejects_out_of_range():
    bars = synthetic_bars(10)
    with pytest.raises(ContractError):
        validate_positions(pd.Series(2.0, index=bars.index), bars)


def test_rejects_wrong_index():
    bars = synthetic_bars(10)
    with pytest.raises(ContractError):
        validate_positions(pd.Series([1.0] * 9), bars)
