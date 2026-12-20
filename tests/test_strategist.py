import json

from run_round import dry_run_agents
from trading import pipeline
from trading.engine.data import synthetic_universe
from trading.strategist.agent import FAMILIES, Proposal, build_prompt

BARS = synthetic_universe(("AAA", "SPY"), n=500)
GOOD = (
    "import pandas as pd\n\ndef generate_signals(bars):\n"
    "    return (bars['close'] > bars['close'].rolling(30).mean()).astype(float)\n"
)
BUGGY = (
    "import numpy as np\n\ndef generate_signals(bars):\n"
    "    return pandas.Series(1.0, index=bars.index)\n"
)


def _propose(name, code, family):
    seen = {}

    def propose(leaderboard, rejections, symbols, **context):
        seen.update(context)
        return Proposal(name, f"thesis for {name}", code, 0.0, family)

    return propose, seen


def test_infer_family_for_old_ideas():
    assert pipeline.infer_family("Buy the dip when RSI2 is oversold in an uptrend") == "dip_buying"
    assert pipeline.infer_family("Turn of month inflows lift stocks") == "calendar"
    assert pipeline.infer_family("Donchian breakout to new highs") == "breakout"
    assert pipeline.infer_family("Something else entirely") == "other"


def test_overused_family_is_rejected_before_testing(tmp_path):
    paths = pipeline.Paths(tmp_path)
    paths.rounds.parent.mkdir(parents=True)
    rows = [
        {
            "name": f"d{i}",
            "thesis": "dip",
            "family": "dip_buying",
            "approved": False,
            "stage": "bar",
        }
        for i in range(6)
    ]
    paths.rounds.write_text("".join(json.dumps(r) + "\n" for r in rows))
    propose, seen = _propose("another_dip", GOOD, "dip_buying")
    _, review = dry_run_agents()
    record = pipeline.run_round(BARS, propose=propose, review=review, paths=paths)
    assert record.stage == "overused_family"
    assert seen["blocked_families"] == ["dip_buying"]
    assert seen["family_counts"]["dip_buying"] == 6


def test_prompt_lists_families_and_blocks():
    prompt = build_prompt([], [], ["AAA"], [], {"dip_buying": 20}, ["dip_buying"])
    assert "dip_buying" in prompt and "tried 20 times" in prompt
    assert "rejected without testing: dip_buying" in prompt
    assert all(f in prompt for f in FAMILIES)


def test_code_bug_gets_one_fix(tmp_path):
    paths = pipeline.Paths(tmp_path)
    propose, _ = _propose("buggy", BUGGY, "trend_following")
    _, review = dry_run_agents()
    calls = []

    def fix(name, thesis, code, error):
        calls.append(error)
        return GOOD, 0.01

    record = pipeline.run_round(BARS, propose=propose, review=review, paths=paths, fix=fix)
    assert len(calls) == 1 and "pandas" in calls[0]
    assert record.stage not in {"sandbox", "contract"}
    assert "pandas" in record.fixed
    assert record.family == "trend_following"


def test_a_failed_fix_is_still_rejected(tmp_path):
    paths = pipeline.Paths(tmp_path)
    propose, _ = _propose("buggy", BUGGY, "trend_following")
    _, review = dry_run_agents()
    record = pipeline.run_round(
        BARS, propose=propose, review=review, paths=paths, fix=lambda *a: (BUGGY, 0.0)
    )
    assert record.stage == "sandbox" and "after one fix" in record.notes
