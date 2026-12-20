import json
import shutil

import numpy as np
import pandas as pd
import pytest

import live_loop
from trading.broker.planner import target_weights
from trading.broker.risk import RiskLimits
from trading.engine.data import synthetic_universe
from trading.engine.gate import GateResult
from trading.live import recheck as recheck_mod
from trading.live.allocator import allocate, cap_weights
from trading.pipeline import Paths

BASELINES = "trading/strategies/baselines"
PEEKER = (
    "import pandas as pd\n\ndef generate_signals(bars):\n"
    "    return (bars['close'].shift(-1) > bars['close']).astype(float)\n"
)


def _returns(seed, mean, n=100):
    rng = np.random.default_rng(seed)
    return pd.Series(rng.normal(mean, 0.01, n))


# Allocator


def test_cap_weights_caps_and_redistributes():
    w = cap_weights({"a": 8, "b": 1, "c": 1}, cap=0.5)
    assert w["a"] == pytest.approx(0.5)
    assert w["b"] == pytest.approx(0.25) and w["c"] == pytest.approx(0.25)


def test_cap_weights_leaves_cash_when_everyone_is_capped():
    w = cap_weights({"a": 1, "b": 1}, cap=0.4)
    assert sum(w.values()) == pytest.approx(0.8)


def test_recent_winner_gets_more():
    a = allocate(
        {"win": _returns(1, 0.002), "meh": _returns(2, 0.0002)}, max_weight=1.0, min_weight=0
    )
    assert a.weights["win"] > a.weights["meh"]
    assert sum(a.weights.values()) == pytest.approx(1.0)


def test_losers_get_nothing_unless_everyone_loses():
    a = allocate(
        {"win": _returns(1, 0.002), "lose": _returns(2, -0.003)}, max_weight=1.0, min_weight=0
    )
    assert a.weights["lose"] == 0.0
    b = allocate({"x": _returns(1, -0.002), "y": _returns(2, -0.003)}, max_weight=1.0)
    assert b.weights["x"] == pytest.approx(0.5)


def test_copies_count_less_than_an_independent_strategy():
    base = _returns(1, 0.001)
    other = _returns(5, 0.001)
    same_sharpe = other / other.std() * base.std()
    same_sharpe = same_sharpe - same_sharpe.mean() + base.mean()
    a = allocate({"a": base, "a_copy": base * 1.0, "b": same_sharpe}, max_weight=1.0, min_weight=0)
    assert a.weights["b"] > a.weights["a"]


def test_passing_strategies_keep_a_minimum():
    rets = {
        "win": _returns(1, 0.002),
        "lose1": _returns(2, -0.003),
        "lose2": _returns(3, -0.003),
        "lose3": _returns(4, -0.003),
    }
    a = allocate(rets, max_weight=0.4, min_weight=0.1)
    assert a.weights["win"] == pytest.approx(0.4)
    for k in ("lose1", "lose2", "lose3"):
        assert a.weights[k] == pytest.approx(0.1)
    assert a.cash == pytest.approx(0.3)


def test_minimum_only_for_strategies_that_passed():
    rets = {"win": _returns(1, 0.002), "missed": _returns(2, -0.003)}
    a = allocate(rets, max_weight=1.0, min_weight=0.1, min_for={"win"})
    assert a.weights["missed"] == 0.0 and a.weights["win"] == pytest.approx(1.0)


def test_too_many_strategies_share_evenly():
    rets = {f"s{i}": _returns(i, -0.003) for i in range(20)}
    a = allocate(rets, max_weight=0.4, min_weight=0.1)
    assert all(w == pytest.approx(0.05) for w in a.weights.values())


def test_no_strategies_means_all_cash():
    a = allocate({})
    assert a.weights == {} and a.cash == 1.0


def test_planner_uses_strategy_weights():
    signals = {"a": {"X": 1.0, "Y": 0.0}, "b": {"X": 0.0, "Y": 1.0}}
    limits = RiskLimits(max_position_pct=1.0)
    w = target_weights(signals, ["X", "Y"], limits, {"a": 0.75, "b": 0.25})
    assert w["X"] == pytest.approx(0.375) and w["Y"] == pytest.approx(0.125)
    assert target_weights(signals, ["X", "Y"], limits, {}) == {"X": 0.0, "Y": 0.0}


# Recheck


@pytest.fixture
def paths(tmp_path):
    p = Paths(tmp_path)
    p.approved.mkdir(parents=True)
    return p


def test_safety_failure_retires_at_once(paths):
    (paths.approved / "peeker.py").write_text(PEEKER)
    [check] = recheck_mod.recheck(synthetic_universe(), paths)
    assert check.retired and check.stage == "lookahead"
    assert (paths.retired / "peeker.py").exists()
    assert not (paths.approved / "peeker.py").exists()
    assert json.loads(paths.roster.read_text())["retired"]["peeker"]["stage"] == "lookahead"


def test_missing_the_bar_retires_after_three_misses(paths):
    shutil.copy(f"{BASELINES}/buy_and_hold.py", paths.approved / "hold.py")
    bars = synthetic_universe()
    for expected in (1, 2):
        [check] = recheck_mod.recheck(bars, paths)
        assert check.stage == "bar" and check.strikes == expected and not check.retired
    [check] = recheck_mod.recheck(bars, paths)
    assert check.retired and (paths.retired / "hold.py").exists()
    assert len(paths.roster_log.read_text().splitlines()) == 3


def test_a_pass_clears_the_misses(paths, monkeypatch):
    shutil.copy(f"{BASELINES}/buy_and_hold.py", paths.approved / "hold.py")
    bars = synthetic_universe()
    recheck_mod.recheck(bars, paths)
    monkeypatch.setattr(recheck_mod, "check_bar", lambda c, b: GateResult(True, []))
    [check] = recheck_mod.recheck(bars, paths)
    assert check.passed and check.strikes == 0 and check.positions


# The whole loop


def test_live_loop_dry_run(tmp_path, monkeypatch):
    p = Paths(tmp_path)
    p.approved.mkdir(parents=True)
    shutil.copy(f"{BASELINES}/ma_cross.py", p.approved / "ma_cross.py")
    (p.approved / "peeker.py").write_text(PEEKER)
    readme = tmp_path / "README.md"
    readme.write_text("x\n<!-- live:start -->\n<!-- live:end -->\n")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(live_loop.run_round, "README", readme)
    code = live_loop.main(
        ["--synthetic", "--dry-run", "--ai-rounds", "2", "--update-readme", "--root", "."]
    )
    assert code == 0
    allocation = json.loads(p.allocation.read_text())
    assert "peeker" not in allocation["weights"]
    assert sum(allocation["weights"].values()) + allocation["cash"] == pytest.approx(1.0)
    assert (tmp_path / "runs/order_plan.json").exists()
    assert "Cash" in readme.read_text() and "peeker" in readme.read_text()


def test_live_loop_skips_without_alpaca_keys(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(live_loop, "have_alpaca_keys", lambda: False)
    assert live_loop.main(["--root", "."]) == 0
    assert not (tmp_path / "runs").exists()


def test_ai_rounds_need_the_token_in_actions(monkeypatch):
    monkeypatch.setattr(live_loop, "IN_ACTIONS", True)
    monkeypatch.delenv("CLAUDE_CODE_OAUTH_TOKEN", raising=False)
    ready, why = live_loop.claude_ready()
    assert not ready and "CLAUDE_CODE_OAUTH_TOKEN" in why
