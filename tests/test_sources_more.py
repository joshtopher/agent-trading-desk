# ruff: noqa: E501
import json
from datetime import UTC, date, datetime

import pandas as pd

from trading.sources.congress import CongressTrades
from trading.sources.polymarket import PolymarketFed, fed_markets


def _ts(day):
    return int(datetime.fromisoformat(day).replace(tzinfo=UTC).timestamp())


EVENTS = {
    "events": [
        {
            "id": 1,
            "endDate": "2025-01-29T00:00:00Z",
            "markets": [
                {
                    "question": "Fed decreases interest rates by 25 bps after January 2025 meeting?",
                    "endDate": "2025-01-29T00:00:00Z",
                    "outcomes": '["Yes", "No"]',
                    "clobTokenIds": '["jan_cut25", "x1"]',
                },
                {
                    "question": "Fed decreases interest rates by 50+ bps after January 2025 meeting?",
                    "endDate": "2025-01-29T00:00:00Z",
                    "outcomes": '["Yes", "No"]',
                    "clobTokenIds": '["jan_cut50", "x2"]',
                },
                {
                    "question": "No change in Fed interest rates after January 2025 meeting?",
                    "endDate": "2025-01-29T00:00:00Z",
                    "outcomes": '["Yes", "No"]',
                    "clobTokenIds": '["jan_hold", "x3"]',
                },
            ],
        },
        {
            "id": 2,
            "endDate": "2025-03-19T00:00:00Z",
            "markets": [
                {
                    "question": "Fed increases interest rates by 25 bps after March 2025 meeting?",
                    "endDate": "2025-03-19T00:00:00Z",
                    "outcomes": '["Yes", "No"]',
                    "clobTokenIds": '["mar_hike", "x4"]',
                },
                {
                    "question": "Fed decreases interest rates by 25 bps after March 2025 meeting?",
                    "endDate": "2025-03-19T00:00:00Z",
                    "outcomes": '["Yes", "No"]',
                    "clobTokenIds": '["mar_cut", "x5"]',
                },
            ],
        },
    ],
    "pagination": {"hasMore": False},
}
PRICES = {
    "jan_cut25": [("2025-01-27", 0.10), ("2025-01-28", 0.20)],
    "jan_cut50": [("2025-01-27", 0.05), ("2025-01-28", 0.05)],
    "mar_cut": [("2025-01-28", 0.40), ("2025-02-03", 0.55)],
    "mar_hike": [("2025-01-28", 0.02), ("2025-02-03", 0.01)],
}


def fake_get(url):
    if "public-search" in url:
        return EVENTS
    token = url.split("token_id=")[1].split("&")[0]
    data = [
        {"timestamp": _ts(d), "price": p, "resolution_seconds": 86400}
        for d, p in PRICES.get(token, [])
    ]
    return {"data": data, "pagination": {"has_more": False, "next_cursor": None}}


def test_fed_markets_keep_cut_and_hike_yes_tokens_only():
    rows = fed_markets(EVENTS["events"])
    assert {r["token"] for r in rows} == {"jan_cut25", "jan_cut50", "mar_hike", "mar_cut"}


def test_odds_follow_the_next_meeting_and_are_dated_a_day_later():
    rows = PolymarketFed(get=fake_get).fetch(date(2024, 1, 1), date(2026, 1, 1), [])
    cut = rows[rows["field"] == "fed_cut"].set_index("date")["value"]
    assert cut[pd.Timestamp("2025-01-28")] == 0.15  # Jan 27 prices, 25 + 50 bps markets
    assert cut[pd.Timestamp("2025-01-29")] == 0.25  # Jan 28: January meeting still next
    assert cut[pd.Timestamp("2025-02-04")] == 0.55  # after January: March is next
    hike = rows[rows["field"] == "fed_hike"].set_index("date")["value"]
    assert hike[pd.Timestamp("2025-02-04")] == 0.01
    assert set(rows["symbol"]) == {"*"}


RECORDS = [
    {
        "ticker": "NVDA",
        "type": "purchase",
        "disclosure_date": "01/10/2025",
        "transaction_date": "2024-12-01",
    },
    {"ticker": "NVDA", "type": "sale_partial", "disclosure_date": "01/12/2025"},
    {"ticker": "NVDA", "type": "purchase", "disclosure_date": "01/20/2025"},
    {"ticker": "TSLA", "type": "purchase", "disclosure_date": "01/10/2025"},
    {"ticker": "--", "type": "purchase", "disclosure_date": "01/10/2025"},
]


def test_congress_counts_by_disclosure_date_over_30_days():
    c = CongressTrades(get=lambda url: RECORDS)
    rows = c.fetch(date(2025, 1, 1), date(2025, 3, 1), ["NVDA", "AAPL"])
    buys = rows[(rows["symbol"] == "NVDA") & (rows["field"] == "buys_30d")].set_index("date")
    values = buys["value"].reindex(pd.date_range("2025-01-01", "2025-03-01")).ffill()
    assert values[pd.Timestamp("2025-01-09")] == 0
    assert values[pd.Timestamp("2025-01-10")] == 1
    assert values[pd.Timestamp("2025-01-20")] == 2
    assert values[pd.Timestamp("2025-02-09")] == 1  # the Jan 10 buy has left the window
    assert values[pd.Timestamp("2025-02-19")] == 0
    assert "TSLA" not in set(rows["symbol"])
    assert json.dumps(sorted(set(rows["field"]))) == '["buys_30d", "sells_30d"]'


def test_settlement_point_and_pages():
    pages = {
        None: {
            "data": [{"timestamp": _ts("2025-01-27"), "price": 0.3, "resolution_seconds": 86400}],
            "pagination": {"has_more": True, "next_cursor": "abc"},
        },
        "abc": {
            "data": [
                {"timestamp": _ts("2025-01-28"), "price": 0.4, "resolution_seconds": 86400},
                {"timestamp": _ts("2025-01-29"), "price": 1.0, "resolution_seconds": 0},
            ],
            "pagination": {"has_more": False, "next_cursor": None},
        },
    }

    def get(url):
        cursor = url.split("cursor=")[1] if "cursor=" in url else None
        return pages[cursor]

    series = PolymarketFed(get=get)._history("tok")
    assert list(series.values) == [0.3, 0.4]
