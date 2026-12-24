import json

import pandas as pd

from trading.core import duplicates, pipeline
from trading.core.paths import Paths
from trading.core.strategist import Proposal, build_prompt
from trading.stocks.desk import DESK
from trading.stocks.engine.data import synthetic_universe
from trading.stocks.run_round import dry_run_agents
from trading.stocks.strategist import BRIEF

MA_CROSS = open("trading/stocks/strategies/baselines/ma_cross.py", encoding="utf-8").read()
MA_CROSS_RENAMED = MA_CROSS.replace("fast", "quick").replace("slow", "lazy")
MEAN_REVERSION = (
    "import pandas as pd\n\ndef generate_signals(bars):\n"
    "    r = bars['close'].pct_change(3)\n"
    "    return (r < -0.03).astype(float)\n"
)


def _fp(values, symbols=("X",)):
    index = pd.bdate_range("2020-01-01", periods=len(values))
    pos = {s: pd.Series(values, index=index, dtype=float) for s in symbols}
    return duplicates.fingerprint(pos, index)


def test_identical_and_unrelated_positions():
    a = _fp([0, 1] * 100)
    assert duplicates.find_duplicate(a, {"same": _fp([0, 1] * 100)})[0] == "same"
    assert duplicates.find_duplicate(a, {"other": _fp([1, 1, 0, 0] * 50)}) is None


def test_too_little_overlap_is_not_judged():
    assert duplicates.compare(_fp([0, 1] * 20), _fp([0, 1] * 20)) is None


def test_fingerprint_round_trip(tmp_path):
    fp = _fp([0.0, 0.5, 1.0] * 50, ("X", "Y"))
    duplicates.save(fp, tmp_path / "a.npz")
    back = duplicates.load(tmp_path / "a.npz")
    assert back.symbols == ["X", "Y"] and back.frame().equals(fp.frame())


def _proposer(ideas):
    queue = list(ideas)

    def propose(leaderboard, rejections, symbols, **context):
        name, code = queue.pop(0)
        return Proposal(name, f"thesis for {name}", code, 0.0)

    return propose


def test_renamed_copy_is_rejected_as_duplicate(tmp_path):
    paths = Paths(tmp_path)
    bars = synthetic_universe(("AAA", "BBB", "SPY"), n=600)
    _, review = dry_run_agents()
    propose = _proposer(
        [("trend", MA_CROSS), ("trend_again", MA_CROSS_RENAMED), ("dip", MEAN_REVERSION)]
    )
    records = [
        pipeline.run_round(DESK, bars, propose=propose, review=review, paths=paths) for _ in "abc"
    ]
    assert records[0].stage != "duplicate"
    assert records[1].stage == "duplicate" and "trend" in records[1].notes
    assert records[2].stage != "duplicate"
    rejected = [json.loads(x)["name"] for x in paths.rejections.read_text().splitlines()]
    assert "trend_again" in rejected


def test_existing_files_get_fingerprints_once(tmp_path):
    paths = Paths(tmp_path)
    paths.approved.mkdir(parents=True)
    (paths.approved / "trend.py").write_text(MA_CROSS)
    (paths.approved / "broken.py").write_text("import os\n")
    bars = synthetic_universe(("AAA", "SPY"), n=500)
    known = pipeline.known_fingerprints(DESK, bars, paths)
    assert set(known) == {"trend"}
    assert (paths.fingerprints / "broken.npz").stat().st_size == 0


def test_strategist_sees_every_past_idea(tmp_path):
    paths = Paths(tmp_path)
    bars = synthetic_universe(("AAA", "SPY"), n=500)
    _, review = dry_run_agents()
    propose = _proposer([("trend", MA_CROSS), ("trend_again", MA_CROSS_RENAMED)])
    for _ in range(2):
        pipeline.run_round(DESK, bars, propose=propose, review=review, paths=paths)
    history = pipeline.idea_history(paths)
    assert history[0].startswith("trend (failed the final test)")
    assert history[1].startswith("trend_again (rejected at duplicate)")
    prompt = build_prompt(BRIEF, [], [], ["AAA"], history)
    assert "trend_again (rejected at duplicate)" in prompt
