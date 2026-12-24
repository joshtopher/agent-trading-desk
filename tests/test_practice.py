import json

import numpy as np
import pandas as pd
import pytest

from trading.core import breeder
from trading.core.paths import Paths, read_jsonl
from trading.core.practice import CHECK_END, PRACTICE_END, beats_luck, in_step, judge
from trading.stocks import evolve_trial, random_check
from trading.stocks.engine import evaluate as stock_evaluate
from trading.stocks.engine.data import synthetic_universe
from trading.stocks.random_check import shuffled

DAYS = pd.bdate_range("2018-01-02", PRACTICE_END)


def noise(seed, mean=0.0, std=0.007):
    return pd.Series(np.random.default_rng(seed).normal(mean, std, len(DAYS)), index=DAYS)


def busy(changes_a_day=1):
    wave = np.tile([0.0, 1.0], len(DAYS))[: len(DAYS)]
    return pd.DataFrame({f"S{i}": wave for i in range(changes_a_day)}, index=DAYS)


def test_the_score_counts_every_year_alike():
    hold = noise(0, 0.0003)
    steady = judge(hold + 0.0004, hold + 0.0003, busy(), hold)
    assert len(steady.years) == 7 and steady.years[0]["year"] == "Jul 2018 to Jun 2019"
    assert steady.ok and steady.score > 0.3
    one_year = hold.copy()
    one_year[DAYS[-250:]] += 0.0028  # the same total lead, all in one year
    lucky = judge(one_year, one_year, busy(), hold)
    assert lucky.score < steady.score - 0.5


def test_each_rule_is_named_in_words():
    hold = noise(0, 0.0003)
    quiet = pd.DataFrame({"S": 1.0}, index=DAYS)
    falls = hold - 0.002
    broken = " ".join(judge(falls, falls, quiet, hold).broken)
    for words in ("from a high", "trades a year", "a year (at least 2%)", "costs double"):
        assert words in broken


def test_more_tries_need_a_bigger_lead():
    hold = noise(0, 0.0003)
    result = judge(noise(1, 0.0009), noise(1, 0.0008), busy(), hold)
    assert result.edge > 0
    passed = [beats_luck(result, n) for n in (2, 10, 100, 10_000, 1_000_000)]
    assert passed == sorted(passed, reverse=True) and not passed[-1]


def test_useless_ideas_rarely_beat_luck():
    hold = noise(0, 0.0003)
    results = [judge(noise(s, 0.0003), noise(s, 0.0003), busy(), hold) for s in range(1, 101)]
    assert np.std([r.edge for r in results]) == pytest.approx(1, abs=0.25)
    assert sum(beats_luck(r, 100) for r in results) <= 3


def test_in_step():
    a = noise(1)
    assert in_step(a, a * 0.5) and in_step(a, a + noise(2) * 0.5)
    assert not in_step(a, noise(2)) and not in_step(a, a * 0)


def test_random_prices_keep_the_days_but_not_their_order():
    bars = synthetic_universe(("AAA", "BBB", "SPY"), n=700)
    new = shuffled(bars, 1)
    ends = [np.log(df["close"].iloc[-1] / df["close"].iloc[0]) for df in new.values()]
    assert np.ptp(ends) == pytest.approx(0, abs=1e-9)  # no stock is a better bet than another
    for s, df in new.items():
        assert not df.isna().any().any()
        assert (df["high"] >= df["close"] - 1e-9).all() and (df["low"] <= df["close"] + 1e-9).all()
        old, new_spread = bars[s]["close"].pct_change().std(), df["close"].pct_change().std()
        assert new_spread == pytest.approx(old, rel=0.02)
    assert not np.allclose(new["AAA"]["close"], bars["AAA"]["close"])


def test_random_check_runs(tmp_path, capsys):
    out = tmp_path / "out.json"
    random_check.main(["--synthetic", "--shuffles", "1", "--limit", "2", "--out", str(out)])
    assert "2 strategies ran" in capsys.readouterr().out
    assert set(json.loads(out.read_text())) == {"random_1"}


@pytest.fixture(scope="module")
def pair(tmp_path_factory):
    """A whole pair with made-up ideas and prices, keeping every date a strategy was shown."""
    out = tmp_path_factory.mktemp("evolve")
    bars = evolve_trial.cut(synthetic_universe(("AAA", "BBB", "SPY"), n=1700), CHECK_END)
    shown, real = [], stock_evaluate.evaluate_candidate

    def spy(source, bars, **options):
        shown.append(max(df.index[-1] for df in bars.values()))
        return real(source, bars, **options)

    patch = pytest.MonkeyPatch()
    patch.setattr(stock_evaluate, "evaluate_candidate", spy)
    writer = evolve_trial.DryWriter(1)
    result = evolve_trial.run_pair(1, bars, writer, first=6, calls=9, out=out)
    patch.undo()
    return out, result, writer, shown


def test_both_sides_start_alike_and_get_the_same_calls(pair):
    out, result, writer, _ = pair
    assert writer.calls == 6 + 9 + 9
    logs = [read_jsonl(Paths(out / "pair_1" / s).rounds) for s in ("today", "evolving")]
    first = [[r for r in log if r["kind"] == "first"] for log in logs]
    assert first[0] == first[1] and len(first[0]) >= 4
    assert {r["kind"] for r in logs[0]} == {"first", "new"}
    assert "change" in {r["kind"] for r in logs[1]}
    for log in logs:
        spent = sum(1 + r["fixed"] for r in log)
        assert spent == 6 + 9
    assert result["winner"] in {"evolving", "today", "tie"}


def test_no_idea_sees_past_the_practice_years_until_both_sides_are_done(pair):
    out, result, _, shown = pair
    late = [i for i, day in enumerate(shown) if day > pd.Timestamp(PRACTICE_END)]
    checks = sum(len(result[s]["best"]) for s in ("today", "evolving"))
    assert late == list(range(len(shown) - checks, len(shown)))
    assert max(shown) <= pd.Timestamp(CHECK_END)


def test_the_summary_says_what_was_decided_in_advance(tmp_path):
    for pair, winner in enumerate(["evolving"] * 4 + ["today"], 1):
        side = {"check_average": 0.1}
        folder = tmp_path / f"pair_{pair}"
        folder.mkdir()
        result = {"pair": pair, "winner": winner, "evolving": side, "today": side}
        (folder / "result.json").write_text(json.dumps(result))
    text = evolve_trial.summary(tmp_path)
    assert "won 4 of 5" in text and "run 5 more pairs" in text


def test_the_breeding_prompts_hold_practice_results_only():
    result = {
        "score": 0.5,
        "broken": ["made 3 trades a year (at least 40)"],
        "years": [{"year": "Y1", "gain": 0.1, "sharpe": 1, "hold_sharpe": 0.4, "trades": 3}],
    }
    parent = breeder.describe("mom", "CODE", result)
    change = breeder.change_prompt(evolve_trial.TRIAL_BRIEF, parent, ["longer window"])
    both = breeder.combine_prompt(evolve_trial.TRIAL_BRIEF, parent, parent)
    for prompt in (change, both):
        assert "CODE" in prompt and "10.0%" in prompt and "3 trades a year" in prompt
        assert "check year" not in prompt and "exam" not in prompt
    assert "longer window" in change


def test_a_usage_limit_is_waited_out(tmp_path):
    waits, answers = [], iter([evolve_trial.AgentCallError("limit"), "ok"])

    def call():
        answer = next(answers)
        if isinstance(answer, Exception):
            raise answer
        return answer

    writer = evolve_trial.Writer(tmp_path / "log", sleep=waits.append)
    assert writer._patiently(call) == "ok" and waits == [600] and writer.calls == 1
