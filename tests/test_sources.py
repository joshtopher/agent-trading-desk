import pandas as pd
import pytest

from trading.engine.data import synthetic_universe
from trading.engine.evaluate import add_context, evaluate_candidate
from trading.sources import base
from trading.sources.registry import collect_approved, describe_approved
from trading.sources.wikipedia import WikipediaViews, parse

PAYLOAD = {
    "items": [
        {"timestamp": "2020010100", "views": 100},
        {"timestamp": "2020010200", "views": 300},
    ]
}


def test_wikipedia_rows_use_the_next_day_as_public_date():
    rows = parse("NVDA", PAYLOAD)
    assert list(rows["date"]) == [pd.Timestamp("2020-01-02"), pd.Timestamp("2020-01-03")]
    assert list(rows["value"]) == [100.0, 300.0]


def test_collector_builds_urls_per_symbol_and_skips_unknown():
    urls = []

    def fake_get(url):
        urls.append(url)
        return PAYLOAD

    rows = WikipediaViews(get=fake_get).fetch(
        pd.Timestamp("2010-01-01").date(), pd.Timestamp("2020-01-05").date(), ["NVDA", "ZZZ"]
    )
    assert len(urls) == 1 and "/Nvidia/daily/20150701" in urls[0]
    assert set(rows["symbol"]) == {"NVDA"}


def test_columns_only_show_what_was_public_by_each_day():
    rows = pd.DataFrame(
        {
            "date": pd.to_datetime(["2020-01-02", "2020-01-06", "2020-01-03"]),
            "symbol": ["AAA", "AAA", "*"],
            "field": ["sig_x_views", "sig_x_views", "sig_y_level"],
            "value": [1.0, 2.0, 9.0],
        }
    )
    index = pd.bdate_range("2020-01-01", "2020-01-07")
    cols = base.columns_for("AAA", rows, index)
    assert cols["sig_x_views"].isna().iloc[0]
    assert cols.loc["2020-01-03", "sig_x_views"] == 1.0
    assert cols.loc["2020-01-06", "sig_x_views"] == 2.0
    assert cols.loc["2020-01-07", "sig_y_level"] == 9.0
    assert "sig_x_views" not in base.columns_for("BBB", rows, index)


def _signal_rows(bars):
    idx = next(iter(bars.values())).index
    return pd.DataFrame(
        {"date": idx, "symbol": "*", "field": "sig_fake_level", "value": range(len(idx))}
    )


def test_strategies_see_signal_columns_and_peeking_at_them_fails():
    bars = synthetic_universe(("AAA", "SPY"), n=400)
    rows = _signal_rows(bars)
    assert "sig_fake_level" in add_context(bars, rows)["AAA"].columns
    honest = (
        "import pandas as pd\n\ndef generate_signals(bars):\n"
        "    s = bars['sig_fake_level']\n"
        "    return (s.diff(5) > 0).astype(float)\n"
    )
    assert evaluate_candidate(honest, bars, signals=rows).ok
    peek = (
        "import pandas as pd\n\ndef generate_signals(bars):\n"
        "    s = bars['sig_fake_level']\n"
        "    return (s.shift(-1) > s).astype(float)\n"
    )
    assert evaluate_candidate(peek, bars, signals=rows).stage == "lookahead"


def test_nothing_runs_until_approved(tmp_path):
    assert collect_approved(["NVDA"], tmp_path) == []
    (tmp_path / "sources.toml").write_text('enabled = ["wiki", "nope"]\n')
    lines = describe_approved(tmp_path)
    assert lines and lines[0].startswith("sig_wiki_views")


def test_failed_download_keeps_saved_data(tmp_path, monkeypatch):
    from trading.sources import registry

    (tmp_path / "sources.toml").write_text('enabled = ["wiki"]\n')
    base.save("wiki", parse("NVDA", PAYLOAD), tmp_path)

    def broken(*a, **k):
        raise OSError("down")

    monkeypatch.setattr(registry.COLLECTORS["wiki"], "fetch", broken)
    lines = collect_approved(["NVDA"], tmp_path)
    assert "kept the saved data" in lines[0]
    assert len(pd.read_csv(tmp_path / "signals/wiki.csv")) == 2


@pytest.mark.parametrize("missing", [True])
def test_no_signals_means_no_extra_columns(missing, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    bars = synthetic_universe(("AAA", "SPY"), n=200)
    assert not [c for c in add_context(bars)["AAA"].columns if c.startswith("sig_")]


def test_one_missing_article_does_not_lose_the_others():
    def flaky(url):
        if "Nvidia" in url:
            raise OSError("HTTP Error 404: Not Found")
        return PAYLOAD

    c = WikipediaViews(get=flaky)
    rows = c.fetch(
        pd.Timestamp("2020-01-01").date(), pd.Timestamp("2020-01-05").date(), ["NVDA", "AAPL"]
    )
    assert set(rows["symbol"]) == {"AAPL"} and "NVDA" in c.errors[0]


def test_saved_rows_stay_when_a_symbol_fails_today():
    old = pd.DataFrame(
        {
            "date": pd.to_datetime(["2020-01-02", "2020-01-02"]),
            "symbol": ["AAPL", "NVDA"],
            "field": ["views", "views"],
            "value": [1.0, 2.0],
        }
    )
    new = pd.DataFrame(
        {
            "date": pd.to_datetime(["2020-01-02", "2020-01-03"]),
            "symbol": ["NVDA", "NVDA"],
            "field": ["views", "views"],
            "value": [5.0, 6.0],
        }
    )
    merged = base.merge(old, new).sort_values(["symbol", "date"])
    assert list(merged["symbol"]) == ["AAPL", "NVDA", "NVDA"]
    assert list(merged["value"]) == [1.0, 5.0, 6.0]


def test_wikipedia_pauses_between_articles_and_retries_when_told_to_wait(monkeypatch):
    import urllib.error

    from trading.sources import wikipedia

    waits = []
    rows = WikipediaViews(get=lambda url: PAYLOAD, sleep=waits.append).fetch(
        pd.Timestamp("2020-01-01").date(), pd.Timestamp("2020-01-05").date(), ["NVDA", "AAPL"]
    )
    assert waits == [wikipedia.PAUSE_S] and set(rows["symbol"]) == {"NVDA", "AAPL"}

    calls = []

    class Response:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def read(self):
            return b'{"items": []}'

    def fake_open(request, timeout):
        calls.append(1)
        if len(calls) < 3:
            raise urllib.error.HTTPError("u", 429, "Too Many Requests", {}, None)
        return Response()

    monkeypatch.setattr(wikipedia.urllib.request, "urlopen", fake_open)
    slept = []
    assert wikipedia._get("https://x", sleep=slept.append) == {"items": []}
    assert slept == [5, 15]
