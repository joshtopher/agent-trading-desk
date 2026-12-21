import json
import shutil

import pytest

import live_loop
from trading.broker.planner import target_weights
from trading.broker.risk import RiskLimits
from trading.engine.data import synthetic_universe
from trading.engine.gate import GateResult
from trading.live import recheck as recheck_mod
from trading.pipeline import Paths

BASELINES = "trading/strategies/baselines"
PEEKER = (
    "import pandas as pd\n\ndef generate_signals(bars):\n"
    "    return (bars['close'].shift(-1) > bars['close']).astype(float)\n"
)


def test_planner_uses_strategy_weights():
    signals = {"a": {"X": 1.0, "Y": 0.0}, "b": {"X": 0.0, "Y": 1.0}}
    limits = RiskLimits(max_position_pct=1.0)
    w = target_weights(signals, ["X", "Y"], limits, {"a": 0.75, "b": 0.25})
    # each strategy wants one stock, so its whole share goes into it
    assert w["X"] == pytest.approx(0.75) and w["Y"] == pytest.approx(0.25)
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
    assert "Unused cash" in readme.read_text()
    site = json.loads((tmp_path / "site/data/strategies.json").read_text())
    by_name = {row["name"]: row for row in site["strategies"]}
    assert by_name["ma_cross"]["status"] in {"live", "bench"}
    assert by_name["ma_cross"]["sleeve_usd"] > 0
    assert (
        tmp_path / "site/data/curves/ma_cross.live.json"
    ).exists() and "peeker" in readme.read_text()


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
