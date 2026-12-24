import json

from trading.core import pipeline
from trading.core.paths import Paths
from trading.core.strategist import Proposal, build_prompt
from trading.stocks.desk import DESK
from trading.stocks.engine.data import synthetic_universe
from trading.stocks.run_round import dry_run_agents
from trading.stocks.strategist import BRIEF, FAMILIES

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
    paths = Paths(tmp_path)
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
    record = pipeline.run_round(DESK, BARS, propose=propose, review=review, paths=paths)
    assert record.stage == "overused_family"
    assert seen["blocked_families"] == ["dip_buying"]
    assert seen["family_counts"]["dip_buying"] == 6


def test_prompt_lists_families_and_blocks():
    prompt = build_prompt(BRIEF, [], [], ["AAA"], [], {"dip_buying": 20}, ["dip_buying"])
    assert "dip_buying" in prompt and "tried 20 times" in prompt
    assert "rejected without testing: dip_buying" in prompt
    assert all(f in prompt for f in FAMILIES)


def test_code_bug_gets_one_fix(tmp_path):
    paths = Paths(tmp_path)
    propose, _ = _propose("buggy", BUGGY, "trend_following")
    _, review = dry_run_agents()
    calls = []

    def fix(name, thesis, code, error):
        calls.append(error)
        return GOOD, 0.01

    record = pipeline.run_round(DESK, BARS, propose=propose, review=review, paths=paths, fix=fix)
    assert len(calls) == 1 and "pandas" in calls[0]
    assert record.stage not in {"sandbox", "contract"}
    assert "pandas" in record.fixed
    assert record.family == "trend_following"


def test_a_failed_fix_is_still_rejected(tmp_path):
    paths = Paths(tmp_path)
    propose, _ = _propose("buggy", BUGGY, "trend_following")
    _, review = dry_run_agents()
    record = pipeline.run_round(
        DESK, BARS, propose=propose, review=review, paths=paths, fix=lambda *a: (BUGGY, 0.0)
    )
    assert record.stage == "sandbox" and "after one fix" in record.notes


def test_required_source_must_be_used(tmp_path):
    paths = Paths(tmp_path)
    _, review = dry_run_agents()
    propose, seen = _propose("ignores_it", GOOD, "alternative_data")
    record = pipeline.run_round(
        DESK, BARS, propose=propose, review=review, paths=paths, required_source="wiki"
    )
    assert record.stage == "ignored_source" and record.source == "wiki"
    assert seen["required_source"] == "wiki"


def test_prompt_insists_on_the_required_source():
    prompt = build_prompt(
        BRIEF, [], [], ["AAA"], [], {}, [], ["sig_wiki_views: page views"], "wiki"
    )
    assert "MUST trade on the sig_wiki_* columns" in prompt


def test_rounds_cycle_through_required_sources(tmp_path):
    from trading.core.rounds import run_rounds

    paths = Paths(tmp_path)
    _, review = dry_run_agents()
    asked = []

    def propose(leaderboard, rejections, symbols, **context):
        asked.append(context.get("required_source"))
        return Proposal(f"idea{len(asked)}", "t", GOOD, 0.0, "alternative_data")

    run_rounds(
        DESK, BARS, 4, propose=propose, review=review, paths=paths, require_sources=["wiki", "poly"]
    )
    assert asked == ["wiki", "poly", "wiki", "poly"]


def test_rethink_after_three_same_rejections():
    same = [{"name": n, "reason": "no_edge"} for n in "abc"]
    prompt = build_prompt(BRIEF, [], same, ["AAA"])
    assert "last 3 ideas were all rejected for no_edge" in prompt
    mixed = same[:2] + [{"name": "d", "reason": "duplicate"}]
    assert "last 3 ideas" not in build_prompt(BRIEF, [], mixed, ["AAA"])
    assert "Done means" in prompt
