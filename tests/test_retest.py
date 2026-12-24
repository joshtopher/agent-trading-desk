import json
import shutil

from trading.core.paths import Paths
from trading.core.recheck import load_state
from trading.stocks import retest

BASE = "trading/stocks/strategies/baselines"


def test_retest_picks_the_roster_from_scratch(tmp_path, monkeypatch):
    p = Paths(tmp_path)
    for folder in (p.approved, p.candidates):
        folder.mkdir(parents=True)
    shutil.copy(f"{BASE}/ma_cross.py", p.candidates / "trend.py")
    shutil.copy(f"{BASE}/buy_and_hold.py", p.approved / "hold.py")
    (p.candidates / "broken.py").write_text("import os\n")
    p.rounds.parent.mkdir(parents=True)
    rows = [
        {"name": "trend", "stage": "bar", "holdout": {"sharpe": 0.1}},
        {"name": "hold", "stage": "review", "holdout": {"sharpe": 0.5}},
        {"name": "broken", "stage": "static"},
    ]
    p.rounds.write_text("".join(json.dumps(r) + "\n" for r in rows))
    p.sleeves.write_text("{}")
    monkeypatch.setattr(
        retest, "check_bar", lambda c, b: type("G", (), {"passed": True, "reasons": []})()
    )
    assert (
        retest.main(["--synthetic", "--dry-run", "--roster-cap", "1", "--root", str(tmp_path)]) == 0
    )
    out = json.loads((tmp_path / "runs/stocks/retest.json").read_text())
    names = {r["name"] for r in out["results"]}
    assert names == {"trend", "hold"}  # the static failure is skipped
    live = {f.stem for f in p.approved.glob("*.py")}
    bench = {f.stem for f in p.benched.glob("*.py")}
    assert len(live) == 1 and len(bench) == 1 and live | bench == {"trend", "hold"}
    state = load_state(p)
    assert list(state["joined"].values()) == ["filled the roster"]
    assert not p.sleeves.exists()


def test_a_live_strategy_that_now_misses_the_bar_is_retired(tmp_path):
    p = Paths(tmp_path)
    p.approved.mkdir(parents=True)
    shutil.copy(f"{BASE}/buy_and_hold.py", p.approved / "hold.py")
    retest.main(["--synthetic", "--dry-run", "--root", str(tmp_path)])
    assert (p.retired / "hold.py").exists()
    assert "re-test" in load_state(p)["retired"]["hold"]["reason"]
