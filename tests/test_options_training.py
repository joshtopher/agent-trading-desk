"""The options strategist may improve an idea on the training months. Nothing it's shown while
doing so may come from the months of the final test."""

import re

import numpy as np
import pytest

from trading.core import pipeline
from trading.core.paths import Paths
from trading.options.desk import DESK
from trading.options.engine.synthetic import synthetic_market
from trading.options.strategies.interface import STRUCTURE_NAMES, Signals

IDEA = """import pandas as pd
STRUCTURE = "{structure}"
DAYS_TO_EXPIRY = 14
def generate_signals(bars):
    day = bars.index.normalize()
    on = day.day_of_week.isin({days})
    return pd.Series(on.astype(float), index=bars.index)
"""


@pytest.fixture(scope="module")
def market():
    return synthetic_market(("SPY", "AAA", "BBB"), n_days=200)


def idea(structure="long_call", days=(0, 1, 2)):
    return IDEA.format(structure=structure, days=list(days))


def test_training_notes_do_not_change_with_the_unseen_months(market):
    signals = DESK.evaluate(idea(), market).positions
    train, unseen = DESK.split(market)
    result, notes = DESK.training_report(signals, market)
    assert result.trades > 0 and "closed trades" in notes
    # Different signals in the unseen months: exactly the same report.
    other = Signals(
        {s: x.where(x.index < unseen[0], 1.0) for s, x in signals.items()}, "long_call", 14
    )
    again, same_notes = DESK.training_report(other, market)
    assert again.as_dict() == result.as_dict() and same_notes == notes
    last_quarter = str(train[-1].to_period("Q"))
    assert max(re.findall(r"\d{4}Q\d", notes)) <= last_quarter


def run(tmp_path, market, proposed, versions, **kwargs):
    from reviewbot import Verdict

    from trading.core.strategist import Proposal

    paths, seen = Paths(tmp_path, desk="options"), []
    versions = iter(versions)

    def improve(name, thesis, code, results):
        seen.append(results)
        return next(versions), 0.01

    record = pipeline.run_round(
        DESK,
        market,
        propose=lambda *a, **k: seen.append(k) or Proposal("idea", "t", proposed, 0.01, "other"),
        review=lambda code, report: Verdict(approved=True, reason=None, notes=""),
        paths=paths,
        improve=improve,
        **kwargs,
    )
    return record, seen


def test_the_best_version_on_the_training_months_is_the_one_tested(tmp_path, market, monkeypatch):
    scores = {}

    def report(positions, data):
        days = frozenset(
            np.unique(next(iter(positions.values())).loc[lambda x: x > 0].index.day_of_week)
        )
        from trading.core.metrics import BacktestResult

        sharpe = {frozenset({0}): 0.2, frozenset({1}): 0.9, frozenset({2}): 0.5}[days]
        scores[days] = sharpe
        fields = dict.fromkeys(BacktestResult.__dataclass_fields__, 0)
        return BacktestResult(**{**fields, "sharpe": sharpe, "trades": 500}), "notes"

    monkeypatch.setattr(DESK, "training_report", report, raising=False)
    record, seen = run(tmp_path, market, idea(days=[0]), [idea(days=[1]), idea(days=[2])])
    assert record.drafts == 3
    folder = Paths(tmp_path, desk="options")
    saved = next(folder.candidates.parent.rglob("idea.py")).read_text()
    assert "isin([1])" in saved
    assert len(scores) == 3 and seen[0]["required_kind"] == "long_call"


def test_an_idea_that_loses_in_training_never_reaches_the_final_test(tmp_path, market, monkeypatch):
    from trading.core.metrics import BacktestResult

    fields = dict.fromkeys(BacktestResult.__dataclass_fields__, 0)
    losing = BacktestResult(**{**fields, "sharpe": -1.0, "trades": 500})
    monkeypatch.setattr(DESK, "training_report", lambda *a: (losing, ""), raising=False)
    record, _ = run(tmp_path, market, idea(), [idea(days=[1]), idea(days=[2])])
    assert record.stage == "training" and not record.approved and not record.holdout


def test_each_round_asks_for_a_different_kind(tmp_path, market):
    paths = Paths(tmp_path, desk="options")
    asked = []
    for _ in range(len(STRUCTURE_NAMES)):
        kind = pipeline.next_kind(DESK, paths)
        asked.append(kind)
        pipeline.append_jsonl(paths.rounds, {"name": kind, "kind": kind})
    assert sorted(asked) == sorted(STRUCTURE_NAMES)


def test_an_idea_of_another_kind_is_turned_away(tmp_path, market):
    record, _ = run(tmp_path, market, idea("straddle"), [])
    assert record.stage == "ignored_kind"
