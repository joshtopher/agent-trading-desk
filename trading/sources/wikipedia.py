"""Daily Wikipedia page views for each company: a measure of public attention."""

from __future__ import annotations

import json
import time
import urllib.error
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
    "ULTA": "Ulta_Beauty",
    "DPZ": "Domino%27s",
    "HOG": "Harley-Davidson",
    "WHR": "Whirlpool_Corporation",
    "URBN": "Urban_Outfitters",
    "AEO": "American_Eagle_Outfitters",
    "ANF": "Abercrombie_%26_Fitch",
    "DKS": "Dick%27s_Sporting_Goods",
    "RL": "Ralph_Lauren_Corporation",
    "TPR": "Tapestry,_Inc.",
    "YELP": "Yelp",
    "TRIP": "Tripadvisor",
    "LYV": "Live_Nation_Entertainment",
    "NCLH": "Norwegian_Cruise_Line_Holdings",
    "RCL": "Royal_Caribbean_Group",
    "UAL": "United_Airlines_Holdings",
    "LUV": "Southwest_Airlines",
    "JBLU": "JetBlue",
    "HLT": "Hilton_Worldwide",
    "MAR": "Marriott_International",
    "DRI": "Darden_Restaurants",
    "TXRH": "Texas_Roadhouse",
    "WEN": "Wendy%27s",
    "KR": "Kroger",
    "DG": "Dollar_General",
    "DLTR": "Dollar_Tree",
    "AZO": "AutoZone",
    "ORLY": "O%27Reilly_Auto_Parts",
    "WSM": "Williams-Sonoma,_Inc.",
    "W": "Wayfair",
    "CROX": "Crocs",
}


PAUSE_S = 1.0  # between articles, so Wikimedia doesn't turn us away
RETRY_WAITS_S = (5, 15, 45)  # waits after "too many requests"


def _get(url: str, sleep=time.sleep) -> dict:
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    for wait in (*RETRY_WAITS_S, None):
        try:
            with urllib.request.urlopen(request, timeout=30) as response:
                return json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            if exc.code != 429 or wait is None:
                raise
            sleep(wait)
    raise RuntimeError("unreachable")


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
    def __init__(self, get=_get, pause=PAUSE_S, sleep=time.sleep):
        super().__init__(
            name="wiki",
            description="daily English Wikipedia page views of the company's article",
            history="from July 2015, free, no key",
            fields={"views": "page views on the previous day (attention, not sentiment)"},
        )
        self._get = get
        self._pause = pause
        self._sleep = sleep

    def fetch(self, start: date, end: date, symbols: list[str]) -> pd.DataFrame:
        start = max(start, FIRST_DAY)
        frames, self.errors = [], []
        first = True
        for symbol in symbols:
            article = ARTICLES.get(symbol)
            if not article:
                continue
            if not first:
                self._sleep(self._pause)
            first = False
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
