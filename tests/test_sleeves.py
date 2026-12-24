import pandas as pd
import pytest

from trading.core import sleeves
from trading.core.sleeves import Ledger, mark_to_market, reconcile, rescale


def _open(ledger, live, probation=None, cap=8):
    return reconcile(
        ledger,
        live,
        probation or {},
        cap=cap,
        today="2026-12-21",
        applied_through="2026-12-18",
    )


def test_first_strategies_get_equal_starting_sleeves_and_slots_stay_reserved():
    ledger = Ledger(reserve=100_000)
    _open(ledger, ["a", "b", "c", "d", "e"])
    assert all(s["dollars"] == pytest.approx(12_500) for s in ledger.sleeves.values())
    assert ledger.reserve == pytest.approx(37_500)  # three empty slots
    assert ledger.total == pytest.approx(100_000)


def test_full_roster_puts_all_the_money_to_work():
    ledger = Ledger(reserve=100_000)
    _open(ledger, list("abcdefgh"))
    assert ledger.reserve == pytest.approx(0)
    assert all(s["dollars"] == pytest.approx(12_500) for s in ledger.sleeves.values())


def test_spare_reserve_is_spread_to_sleeves_under_the_cap():
    ledger = Ledger(reserve=100_000)
    _open(ledger, list("abcd"), cap=4)
    ledger.reserve += 8_000  # e.g. a sleeve hit the cap earlier
    _open(ledger, list("abcd"), cap=4)
    assert ledger.reserve == pytest.approx(0)
    assert ledger.sleeves["a"]["dollars"] == pytest.approx(27_000)


def test_a_winner_compounds_and_a_loser_loses_only_its_own_money():
    ledger = Ledger(reserve=100_000)
    _open(ledger, ["win", "lose"], cap=2)
    days = pd.bdate_range("2026-12-18", periods=4)
    r = {
        "win": pd.Series([0.0, 0.10, 0.10, 0.0], index=days),
        "lose": pd.Series([0.0, -0.10, -0.10, 0.0], index=days),
    }
    mark_to_market(ledger, r, days[-1])
    win, lose = ledger.sleeves["win"]["dollars"], ledger.sleeves["lose"]["dollars"]
    assert win == pytest.approx(ledger.sleeves["win"]["invested"] * 1.21)
    assert lose == pytest.approx(ledger.sleeves["lose"]["invested"] * 0.81)
    mark_to_market(ledger, r, days[-1])  # running again the same day changes nothing
    assert ledger.sleeves["win"]["dollars"] == pytest.approx(win)


def test_sleeve_over_the_cap_spills_to_the_reserve():
    ledger = Ledger(
        sleeves={
            "big": {
                "dollars": 60_000,
                "invested": 10_000,
                "opened": "",
                "applied_through": "",
                "probation": False,
            }
        },
        reserve=40_000,
    )
    events = reconcile(ledger, ["big"], {}, cap=8, today="d", applied_through="d")
    assert ledger.sleeves["big"]["dollars"] == pytest.approx(40_000)
    assert any("cap" in e for e in events)


def test_benched_strategy_money_goes_to_a_newcomer_on_probation_then_full_size():
    ledger = Ledger(reserve=100_000)
    _open(ledger, list("abcdefgh"))
    total = ledger.total
    _open(ledger, list("abcdefg") + ["new"], probation={"new": "2027-01-05"})
    assert "h" not in ledger.sleeves
    assert ledger.sleeves["new"]["dollars"] == pytest.approx(0.03 * total)
    _open(ledger, list("abcdefg") + ["new"], probation={})
    assert ledger.sleeves["new"]["dollars"] == pytest.approx(total / 8, rel=0.01)
    assert ledger.total == pytest.approx(total)


def test_rescale_matches_the_account_and_keeps_shares():
    ledger = Ledger(reserve=100_000)
    _open(ledger, ["a", "b"])
    before = ledger.shares()
    rescale(ledger, 110_000)
    assert ledger.total == pytest.approx(110_000)
    assert ledger.shares() == pytest.approx(before)


def test_save_and_load(tmp_path):
    ledger = Ledger(reserve=100_000)
    _open(ledger, ["a"])
    sleeves.save(ledger, tmp_path / "s.json")
    back = sleeves.load(tmp_path / "s.json", 5)
    assert back.sleeves["a"]["dollars"] == pytest.approx(12_500)
    assert sleeves.load(tmp_path / "missing.json", 5).reserve == 5
