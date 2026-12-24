from pathlib import Path

from trading.stocks.engine.data import synthetic_universe
from trading.stocks.engine.evaluate import evaluate_candidate

BARS = synthetic_universe(("AAA", "BBB"), n=400)


def test_honest_baseline_passes():
    src = Path("trading/stocks/strategies/baselines/ma_cross.py").read_text()
    result = evaluate_candidate(src, BARS)
    assert result.ok, result.error


def test_peeking_at_tomorrow_fails():
    src = (
        "import pandas as pd\n\ndef generate_signals(bars):\n"
        "    return (bars['close'].shift(-1) > bars['close']).astype(float)\n"
    )
    result = evaluate_candidate(src, BARS)
    assert result.stage == "lookahead"


def test_whole_series_threshold_fails():
    # Uses the full-history median, which leaks the future into every past day.
    src = (
        "import pandas as pd\n\ndef generate_signals(bars):\n"
        "    return (bars['close'] > bars['close'].median()).astype(float)\n"
    )
    assert evaluate_candidate(src, BARS).stage == "lookahead"


def test_forbidden_import_fails_static_check():
    src = "import os\n\ndef generate_signals(bars):\n    return bars['close'] * 0\n"
    result = evaluate_candidate(src, BARS)
    assert result.stage == "static" and result.violations


def test_contract_violation_caught():
    src = "import pandas as pd\n\ndef generate_signals(bars):\n    return bars['close']\n"
    assert evaluate_candidate(src, BARS).stage == "contract"


def test_peek_is_caught_on_many_datasets():

    from trading.stocks.engine.data import synthetic_bars

    src = (
        "import pandas as pd\n\ndef generate_signals(bars):\n"
        "    return (bars['close'].shift(-1) > bars['close']).astype(float)\n"
    )
    for seed in range(8):
        bars = {"X": synthetic_bars(400, seed=seed)}
        assert evaluate_candidate(src, bars).stage == "lookahead", seed


def test_context_columns_are_there_and_honest():
    src = (
        "import pandas as pd\n\ndef generate_signals(bars):\n"
        "    strong = (bars['xs_rank_63'] > 0.5) & (bars['close'] > bars['mkt_close'] * 0)\n"
        "    return strong.astype(float)\n"
    )
    assert evaluate_candidate(src, BARS).ok


def test_peeking_at_future_market_fails():
    src = (
        "import pandas as pd\n\ndef generate_signals(bars):\n"
        "    return (bars['mkt_close'].shift(-1) > bars['mkt_close']).astype(float)\n"
    )
    assert evaluate_candidate(src, BARS).stage == "lookahead"


def test_peeking_at_future_ranks_fails():
    src = (
        "import pandas as pd\n\ndef generate_signals(bars):\n"
        "    return (bars['xs_rank_21'].shift(-5) > 0.5).astype(float)\n"
    )
    assert evaluate_candidate(src, BARS).stage == "lookahead"


def test_lookahead_patterns_caught_before_running():
    from trading.core.checks import lookahead_patterns

    src = (
        "def signals(df):\n"
        "    a = df['close'].shift(-1)\n"
        "    b = df['close'].shift(periods=-2)\n"
        "    c = df['close'].rolling(5, center=True).mean()\n"
        "    d = df['close'].bfill()\n"
        "    e = df['close'].fillna(method='backfill')\n"
        "    ok = df['close'].shift(1).rolling(5).mean()\n"
        "    return ok\n"
    )
    found = lookahead_patterns(src)
    assert [f.split(":")[0] for f in found] == ["line 2", "line 3", "line 4", "line 5", "line 6"]
    assert lookahead_patterns("x = df.shift(1)\n") == []
