"""How the desk uses outside data. The collectors have their own tests in agent-toolkit."""

import pandas as pd

from trading.core.sources import ARTICLES, collect_approved, describe_approved
from trading.stocks.engine.data import DEFAULT_SYMBOLS, synthetic_universe
from trading.stocks.engine.evaluate import add_context, evaluate_candidate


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


def test_every_stock_has_an_article():
    assert set(DEFAULT_SYMBOLS) == set(ARTICLES)


def test_no_signals_means_no_extra_columns(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    bars = synthetic_universe(("AAA", "SPY"), n=200)
    assert not [c for c in add_context(bars)["AAA"].columns if c.startswith("sig_")]
