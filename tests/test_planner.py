import pandas as pd
import pytest

from trading.stocks.desk import holdings
from trading.stocks.engine.data import stopped, synthetic_universe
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


def test_a_stock_that_no_longer_trades_takes_no_money(tmp_path):
    """A company that was bought keeps its last signal forever, so it has to be left out."""
    (tmp_path / "hold.py").write_text(
        "import pandas as pd\n\ndef generate_signals(bars):\n"
        "    return pd.Series(1.0, index=bars.index)\n"
    )
    bars = synthetic_universe(("AAA", "GONE", "HALTED", "REFUSED"), n=300)
    bars["GONE"] = bars["GONE"].iloc[:-30]
    bars["HALTED"] = bars["HALTED"].iloc[:-1]  # one day without a price is only a pause
    assert list(stopped(bars)) == ["GONE"]

    signals, notes = latest_signals(tmp_path, bars, tradable={"AAA", "GONE", "HALTED"})
    assert signals == {"hold": {"AAA": 1.0, "HALTED": 1.0}}
    assert "GONE: left out, no prices since" in notes[0] and "REFUSED: left out" in notes[1]
    weights = target_weights(signals, sorted(bars), RiskLimits(max_position_pct=1.0))
    assert weights == {"AAA": 0.5, "HALTED": 0.5, "GONE": 0.0, "REFUSED": 0.0}

    positions = {s: pd.Series(1.0, index=df.index) for s, df in bars.items()}
    assert {h["symbol"] for h in holdings(positions, bars, 300.0)} == set(bars) - {"GONE"}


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


def small_plan(tmp_path, positions, weights):
    return plan_orders(
        equity=100_000,
        last_equity=100_000,
        positions=positions,
        prices={"X": 200.0, "Y": 200.0},
        weights=weights,
        limits=LIMITS,
        root=tmp_path,
        fractionable={"X", "Y"},
    ).orders


def test_a_small_strategy_can_open_and_close_small_positions(tmp_path):
    # 3% of the account over 63 stocks is about $48 each, under the $50 minimum for changes
    [buy] = small_plan(tmp_path, {}, {"X": 0.03 / 63})
    assert buy.side == "buy" and buy.qty == pytest.approx(0.238)
    [sell] = small_plan(tmp_path, {"X": 0.238}, {"X": 0.0})
    assert sell.side == "sell" and sell.qty == 0.238 and sell.closed_position


def test_small_changes_to_a_held_stock_are_still_skipped(tmp_path):
    held = {"X": 5.0, "Y": 5.0}  # $1,000 of each
    assert small_plan(tmp_path, held, {"X": 0.01048, "Y": 0.00952}) == []


def test_orders_too_small_for_the_broker_are_skipped(tmp_path):
    assert small_plan(tmp_path, {"X": 0.004}, {"X": 0.0, "Y": 0.000008}) == []


def test_a_stock_with_an_order_waiting_gets_no_other(tmp_path):
    """After a holiday the last orders haven't filled, so the account still looks unchanged."""
    options = dict(
        equity=100_000,
        last_equity=100_000,
        positions={"SOLD": 10.0, "KEPT": 10.0},
        prices={"SOLD": 100.0, "KEPT": 100.0, "BOUGHT": 100.0, "NEW": 100.0},
        weights={"SOLD": 0.0, "KEPT": 0.0, "BOUGHT": 0.01, "NEW": 0.01},
        limits=LIMITS,
        root=tmp_path,
    )
    plan = plan_orders(**options, waiting={"SOLD", "BOUGHT"})
    assert [(o.side, o.symbol) for o in plan.orders] == [("sell", "KEPT"), ("buy", "NEW")]
    assert sum("still waiting" in n for n in plan.notes) == 2
    assert len(plan_orders(**options).orders) == 4
