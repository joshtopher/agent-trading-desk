import pytest

from trading.stocks.engine.data import synthetic_universe
from trading.stocks.planner import plan_orders, target_weights
from trading.stocks.risk import RiskLimits, daily_loss_hit
from trading.stocks.signals import latest_signals

LIMITS = RiskLimits()


def test_weights_average_and_cap():
    signals = {"a": {"X": 1.0, "Y": 0.0}, "b": {"X": 1.0, "Y": 1.0}}
    w = target_weights(signals, ["X", "Y"], RiskLimits(max_position_pct=0.3))
    assert w["X"] == pytest.approx(0.3)  # 0.5 share, capped at 30%
    assert w["Y"] == pytest.approx(0.25)


def test_no_approved_strategies_means_flat():
    assert target_weights({}, ["X"], LIMITS) == {"X": 0.0}


def test_buys_to_target_in_whole_shares(tmp_path):
    plan = plan_orders(
        equity=100_000,
        last_equity=100_000,
        positions={},
        prices={"X": 333.0},
        weights={"X": 0.10},
        limits=LIMITS,
        root=tmp_path,
    )
    assert [(o.side, o.qty) for o in plan.orders] == [("buy", 30)]


def test_sells_first_and_skips_tiny_orders(tmp_path):
    plan = plan_orders(
        equity=100_000,
        last_equity=100_000,
        positions={"X": 100, "Y": 10},
        prices={"X": 100.0, "Y": 100.0, "Z": 50.0},
        weights={"X": 0.05, "Y": 0.0105, "Z": 0.10},
        limits=LIMITS,
        root=tmp_path,
    )
    assert [(o.symbol, o.side, o.qty) for o in plan.orders] == [
        ("X", "sell", 50),
        ("Z", "buy", 200),
    ]


def test_position_outside_targets_is_sold(tmp_path):
    plan = plan_orders(
        equity=10_000,
        last_equity=10_000,
        positions={"OLD": 5},
        prices={"OLD": 20.0},
        weights={},
        limits=LIMITS,
        root=tmp_path,
    )
    assert [(o.symbol, o.side, o.qty) for o in plan.orders] == [("OLD", "sell", 5)]


def test_daily_loss_stop_allows_only_sells(tmp_path):
    assert daily_loss_hit(96_000, 100_000, LIMITS)
    plan = plan_orders(
        equity=96_000,
        last_equity=100_000,
        positions={"X": 100},
        prices={"X": 100.0, "Y": 100.0},
        weights={"X": 0.0, "Y": 0.1},
        limits=LIMITS,
        root=tmp_path,
    )
    assert [o.side for o in plan.orders] == ["sell"]
    assert "daily loss stop" in plan.notes[0]


def test_kill_switch_blocks_everything(tmp_path):
    (tmp_path / "runs").mkdir()
    (tmp_path / "runs/KILL_SWITCH").write_text("")
    plan = plan_orders(
        equity=100_000,
        last_equity=100_000,
        positions={"X": 10},
        prices={"X": 10.0},
        weights={"X": 0.1},
        limits=LIMITS,
        root=tmp_path,
    )
    assert plan.blocked and not plan.orders


def test_latest_signals_skips_strategies_that_now_fail(tmp_path):
    (tmp_path / "good.py").write_text(
        "import pandas as pd\n\ndef generate_signals(bars):\n"
        "    return pd.Series(1.0, index=bars.index)\n"
    )
    (tmp_path / "bad.py").write_text("import os\n\ndef generate_signals(bars):\n    return 1\n")
    signals, notes = latest_signals(tmp_path, synthetic_universe(("AAA", "BBB"), n=300))
    assert signals == {"good": {"AAA": 1.0, "BBB": 1.0}}
    assert "bad" in notes[0]


def test_each_strategy_invests_its_whole_share():
    # 100 stocks to choose from, but each strategy only wants a few: its money still goes in
    symbols = [f"S{i}" for i in range(100)]
    signals = {"a": {"S0": 1.0, "S1": 1.0, "S2": 0.0}, "b": {"S3": 1.0}}
    w = target_weights(signals, symbols, RiskLimits(max_position_pct=1.0), {"a": 0.5, "b": 0.5})
    assert w["S0"] == pytest.approx(0.25) and w["S1"] == pytest.approx(0.25)
    assert w["S3"] == pytest.approx(0.5)
    assert sum(w.values()) == pytest.approx(1.0)


def test_half_signal_keeps_half_in_cash():
    w = target_weights({"a": {"X": 0.5, "Y": 1.0}}, ["X", "Y"], RiskLimits(max_position_pct=1.0))
    assert w["X"] == pytest.approx(0.25) and w["Y"] == pytest.approx(0.5)


def test_capped_slices_add_up_to_the_capped_target():
    from trading.stocks.planner import capped_strategy_targets

    signals = {"a": {"X": 1.0}, "b": {"X": 1.0, "Y": 1.0}}
    limits = RiskLimits(max_position_pct=0.3)
    per = capped_strategy_targets(signals, ["X", "Y"], limits, {"a": 0.5, "b": 0.5})
    w = target_weights(signals, ["X", "Y"], limits, {"a": 0.5, "b": 0.5})
    assert per["a"]["X"] + per["b"]["X"] == pytest.approx(w["X"]) == pytest.approx(0.3)
    assert per["a"]["X"] / per["b"]["X"] == pytest.approx(2.0)  # same split as before the cap
    assert per["b"]["Y"] == pytest.approx(0.25)


def test_pricey_stock_gets_fractional_shares(tmp_path):
    plan = plan_orders(
        equity=100_000,
        last_equity=100_000,
        positions={},
        prices={"LLY": 950.0, "AAPL": 250.0},
        weights={"LLY": 0.005, "AAPL": 0.005},
        limits=LIMITS,
        root=tmp_path,
        fractionable={"LLY"},
    )
    buys = {o.symbol: o.qty for o in plan.orders}
    assert buys["LLY"] == pytest.approx(0.526)  # $500 / $950, down to 0.001 of a share
    assert buys["AAPL"] == 2  # not fractionable: whole shares


def test_selling_out_sells_every_fraction(tmp_path):
    plan = plan_orders(
        equity=10_000,
        last_equity=10_000,
        positions={"X": 1.2345},
        prices={"X": 100.0},
        weights={"X": 0.0},
        limits=LIMITS,
        root=tmp_path,
        fractionable={"X"},
    )
    [sell] = plan.orders
    assert sell.side == "sell" and sell.qty == 1.2345 and sell.closed_position
