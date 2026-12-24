"""The dashboard's account overview (site/overview.js): every gain covers the days it says, and
no period shows days before the account started trading."""

import json
import shutil
import subprocess
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import pytest

OVERVIEW = Path(__file__).resolve().parent.parent / "site/overview.js"

HARNESS = """
globalThis.document = { getElementById: () => null };
const o = await import(process.argv[1]);
const { state, today } = JSON.parse(process.argv[2]);
const short = (p) => p && { base: p.base, from: p.from, to: p.to, first: p.points[0],
  last: p.points.at(-1), n: p.points.length };
console.log(JSON.stringify({
  day: o.dayGain(state),
  open: o.openPeriods(state, today).filter((p) => p.open).map((p) => p.key),
  ...Object.fromEntries(
    ["1d", "1w", "1m", "all"].map((k) => [k, short(o.stretch(state, k, today))]),
  ),
}));
"""


def ask(state, today):
    run = subprocess.run(
        ["node", "--input-type=module", "-e", HARNESS, OVERVIEW.as_uri()]
        + [json.dumps({"state": state, "today": today})],
        capture_output=True,
        text=True,
        check=True,
    )
    return json.loads(run.stdout)


def history(last: date, days: int):
    """One value a day, $100 more each day, and the last day in 15-minute steps."""
    dates = [last - timedelta(days=i) for i in range(days)][::-1]
    opens = [datetime(d.year, d.month, d.day, 15, tzinfo=UTC).timestamp() for d in dates]
    values = [100_000 + 100 * i for i in range(days)]
    fine = {"t": opens[-7:], "equity": values[-7:], "SPY": [500] * len(opens[-7:])}
    return {
        "day": {"t": [opens[-1], opens[-1] + 900], "equity": [values[-1]] * 2, "SPY": [505, 510]},
        "week": fine,
        "days": {
            "t": [d.isoformat() for d in dates[:-1]],  # today's isn't there until the evening
            "equity": values[:-1],
            "SPY": [500] * (days - 1),
        },
    }


needs_node = pytest.mark.skipif(not shutil.which("node"), reason="needs Node")


@needs_node
def test_each_gain_covers_the_days_it_says():
    last = date(2027, 3, 1)
    past = history(last, 60)
    live = {"source": "live", "equity": 106_000.0, "last_equity": 1.0, "cash": 0}
    live["market"] = {"SPY": 520.0}
    start = (last - timedelta(days=40)).isoformat()
    state = {"acct": live, "history": past, "saved": {"account": [{"date": start}]}}
    got = ask(state, last.isoformat())

    # Today: against the day before's close, not what the broker calls last_equity.
    assert got["1d"]["base"]["equity"] == 105_800 and got["day"]["gain"] == 200
    assert got["day"]["date"] == last.isoformat()
    # Every period ends on the live value, and starts from the close just before it.
    for key, days in (("1w", 7), ("1m", 30), ("all", 40)):
        begins = last - timedelta(days=days)
        assert got[key]["from"] == begins.isoformat()
        assert got[key]["last"]["equity"] == 106_000 and got[key]["last"]["SPY"] == 520
        before = past["days"]["t"].index((begins - timedelta(days=1)).isoformat())
        assert got[key]["base"]["equity"] == past["days"]["equity"][before]
    # Three months opens after one month, a year only after three.
    assert got["open"] == ["1d", "1w", "1m", "3m", "all"]


@needs_node
def test_nothing_from_before_the_account_started():
    last = date(2026, 12, 24)
    start = (last - timedelta(days=5)).isoformat()
    state = {
        "acct": {"source": "live", "equity": 105_000.0, "cash": 0, "market": {}},
        "history": history(last, 60),
        "saved": {"account": [{"date": start}]},
    }
    # On Christmas, with the market closed, the last market day is still the 24th.
    got = ask(state, "2026-12-25")
    assert got["day"]["date"] == "2026-12-24"
    assert got["open"] == ["1d", "1w", "all"]
    assert got["1m"]["from"] == got["1w"]["from"] == start

    # An account that has never traded has no gains to show.
    flat = {"t": ["2026-12-22", "2026-12-23"], "equity": [100_000, 100_000]}
    state = {
        "acct": {"source": "live", "equity": 100_000, "last_equity": 100_000, "cash": 100_000},
        "history": {"days": flat, "day": {"t": []}, "week": {"t": []}},
        "saved": {"account": []},
    }
    got = ask(state, "2026-12-24")
    assert got["day"] is None and got["all"] is None and got["open"] == []


@needs_node
def test_without_live_prices_it_shows_the_daily_values():
    saved = {
        "account": [{"date": f"2026-12-{d}", "equity": 100_000 + d} for d in (21, 22, 23)],
        "market": [{"fund": "SPY", "closes": [500, 505, 510]}],
    }
    acct = {"source": "daily run", "equity": 100_023, "last_equity": 100_022, "cash": 0}
    acct["updated"] = "2026-12-24T01:57:08+00:00"  # the evening of the 23rd in New York
    got = ask({"acct": acct, "history": None, "saved": saved}, "2026-12-24")
    assert got["day"] == {"gain": 1, "share": pytest.approx(1e-5, rel=0.01), "date": "2026-12-23"}
    assert got["open"] == ["all"] and got["all"]["n"] == 3
    assert got["all"]["last"]["SPY"] == 510
