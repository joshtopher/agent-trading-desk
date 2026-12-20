"""Daily Wikipedia page views for each company: a measure of public attention."""

from __future__ import annotations

import json
import urllib.request
from datetime import date, timedelta

import pandas as pd

from trading.sources.base import Collector

API = (
    "https://wikimedia.org/api/rest_v1/metrics/pageviews/per-article/en.wikipedia/"
    "all-access/user/{article}/daily/{start}00/{end}00"
)
USER_AGENT = "agent-trading-desk-collector/0.1"
FIRST_DAY = date(2015, 7, 1)  # the API's daily data starts here

ARTICLES = {
    "AAPL": "Apple_Inc.",
    "MSFT": "Microsoft",
    "AMZN": "Amazon_(company)",
    "GOOGL": "Alphabet_Inc.",
    "META": "Meta_Platforms",
    "NVDA": "Nvidia",
    "JPM": "JPMorgan_Chase",
    "XOM": "ExxonMobil",
    "JNJ": "Johnson_%26_Johnson",
    "SPY": "SPDR_S%26P_500_Trust_ETF",
    "TSLA": "Tesla,_Inc.",
    "V": "Visa_Inc.",
    "MA": "Mastercard",
    "UNH": "UnitedHealth_Group",
    "HD": "Home_Depot",
    "PG": "Procter_%26_Gamble",
    "KO": "The_Coca-Cola_Company",
    "PEP": "PepsiCo",
    "COST": "Costco",
    "WMT": "Walmart",
    "DIS": "The_Walt_Disney_Company",
    "NFLX": "Netflix",
    "AMD": "AMD",
    "INTC": "Intel",
    "CSCO": "Cisco",
    "ORCL": "Oracle_Corporation",
    "CRM": "Salesforce",
    "ADBE": "Adobe_Inc.",
    "BA": "Boeing",
    "CAT": "Caterpillar_Inc.",
    "GS": "Goldman_Sachs",
    "BAC": "Bank_of_America",
    "WFC": "Wells_Fargo",
    "CVX": "Chevron_Corporation",
    "PFE": "Pfizer",
    "MRK": "Merck_%26_Co.",
    "ABBV": "AbbVie",
    "LLY": "Eli_Lilly_and_Company",
    "NKE": "Nike,_Inc.",
    "MCD": "McDonald%27s",
    "SBUX": "Starbucks",
    "PYPL": "PayPal",
    "ETSY": "Etsy",
    "ROKU": "Roku,_Inc.",
    "LULU": "Lululemon_Athletica",
    "CMG": "Chipotle_Mexican_Grill",
    "F": "Ford_Motor_Company",
    "GM": "General_Motors",
    "AAL": "American_Airlines",
    "DAL": "Delta_Air_Lines",
    "CCL": "Carnival_Corporation_%26_plc",
    "EBAY": "EBay",
    "TGT": "Target_Corporation",
    "BBY": "Best_Buy",
    "MU": "Micron_Technology",
    "QCOM": "Qualcomm",
    "TXN": "Texas_Instruments",
    "AMAT": "Applied_Materials",
    "SHOP": "Shopify",
    "TWLO": "Twilio",
    "ZION": "Zions_Bancorporation",
    "KSS": "Kohl%27s",
    "M": "Macy%27s",
    "HAS": "Hasbro",
    "MAT": "Mattel",
    "WYNN": "Wynn_Resorts",
    "MGM": "MGM_Resorts_International",
    "EXPE": "Expedia_Group",
    "CLX": "Clorox",
}


def _get(url: str) -> dict:
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=30) as response:
        return json.loads(response.read().decode("utf-8"))


def parse(symbol: str, payload: dict) -> pd.DataFrame:
    """Views for day d count once day d is over, so the public date is d + 1."""
    rows = []
    for item in payload.get("items", []):
        day = pd.Timestamp(item["timestamp"][:8])
        rows.append(
            {
                "date": day + timedelta(days=1),
                "symbol": symbol,
                "field": "views",
                "value": float(item["views"]),
            }
        )
    return pd.DataFrame(rows, columns=["date", "symbol", "field", "value"])


class WikipediaViews(Collector):
    def __init__(self, get=_get):
        super().__init__(
            name="wiki",
            description="daily English Wikipedia page views of the company's article",
            history="from July 2015, free, no key",
            fields={"views": "page views on the previous day (attention, not sentiment)"},
        )
        self._get = get

    def fetch(self, start: date, end: date, symbols: list[str]) -> pd.DataFrame:
        start = max(start, FIRST_DAY)
        frames, self.errors = [], []
        for symbol in symbols:
            article = ARTICLES.get(symbol)
            if not article:
                continue
            url = API.format(
                article=article, start=start.strftime("%Y%m%d"), end=end.strftime("%Y%m%d")
            )
            try:
                frames.append(parse(symbol, self._get(url)))
            except Exception as exc:  # one missing article shouldn't lose the others
                self.errors.append(f"{symbol} ({article}): {str(exc)[:80]}")
        if not frames and self.errors:
            raise RuntimeError("; ".join(self.errors))
        return pd.concat(frames, ignore_index=True) if frames else parse("", {})
