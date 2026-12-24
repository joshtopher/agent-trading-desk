"""The outside data strategies can use. The collectors are signalkit's (agent-toolkit); this
file says which ones exist here, which article belongs to each stock, and which are approved.

A collector runs only when its name is listed in sources.toml, so each new source needs
Josh's approval. Strategies get the data as extra columns named sig_<source>_<field>: on day t,
the newest value published on or before day t.
"""

from __future__ import annotations

import os
import tomllib
from datetime import date
from pathlib import Path

import signalkit
from signalkit import CongressTrades, PizzaIndex, PolymarketFed, WikipediaViews, columns_for, load

__all__ = ["approved", "collect_approved", "columns_for", "describe_approved", "load"]

APPROVALS = Path("sources.toml")
PIZZA_SNAPSHOTS = Path(os.environ.get("PIZZA_SNAPSHOTS", "data/pizza_snapshots.jsonl"))
STILL_COLLECTING = {"pizza"}  # started with no history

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

COLLECTORS = {
    c.name: c
    for c in (
        WikipediaViews(ARTICLES),
        PolymarketFed(),
        CongressTrades(),
        PizzaIndex(PIZZA_SNAPSHOTS),
    )
}


def approved(root: Path = Path(".")) -> list[str]:
    path = root / APPROVALS
    if not path.exists():
        return []
    return list(tomllib.loads(path.read_text(encoding="utf-8")).get("enabled", []))


def collect_approved(
    symbols: list[str], root: Path = Path("."), start: date = date(2018, 1, 1)
) -> list[str]:
    """Refresh every approved source's file. Returns a line per source on what happened."""
    return signalkit.collect(approved(root), COLLECTORS, symbols, root, start)


def describe_approved(root: Path = Path(".")) -> list[str]:
    """One line per column a strategy can use, for the strategist's prompt. A source that is
    still building its history is left out, so no Claude calls go to ideas we can't test."""
    return signalkit.describe(approved(root), COLLECTORS, root, STILL_COLLECTING)
