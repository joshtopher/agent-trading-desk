import json
from types import SimpleNamespace

import pytest

from trading.core.alpaca_paper import read_account
from trading.stocks.orders import submit
from trading.stocks.planner import Order, OrderPlan


class FakeClient:
    def __init__(self, fail_symbol=None):
        self.sent = []
        self.fail_symbol = fail_symbol

    def get_account(self):
        return SimpleNamespace(equity="101000.5", last_equity="100000")

    def get_all_positions(self):
        return [SimpleNamespace(symbol="AAPL", qty="12")]

    def submit_order(self, request):
        if request.symbol == self.fail_symbol:
            raise RuntimeError("insufficient buying power")
        self.sent.append(request)
        return SimpleNamespace(id="abc", status="accepted")


def test_read_account():
    acct = read_account(FakeClient())
    assert acct.equity == 101000.5 and acct.last_equity == 100000
    assert acct.positions == {"AAPL": 12.0}


def test_submit_logs_every_order_and_keeps_going(tmp_path):
    plan = OrderPlan(orders=[Order("MSFT", "sell", 3, 900, "r"), Order("NVDA", "buy", 5, 600, "r")])
    client = FakeClient(fail_symbol="MSFT")
    log = tmp_path / "orders.jsonl"
    results = submit(plan, client, log=log)
    assert [r["ok"] for r in results] == [False, True]
    assert client.sent[0].symbol == "NVDA" and client.sent[0].qty == 5
    assert len(log.read_text().splitlines()) == 2
    assert json.loads(log.read_text().splitlines()[0])["error"] == "insufficient buying power"


def test_blocked_plan_sends_nothing(tmp_path):
    client = FakeClient()
    assert submit(OrderPlan(blocked="kill switch is on"), client, log=tmp_path / "o.jsonl") == []
    assert client.sent == []


def test_fractional_order_request(tmp_path):
    plan = OrderPlan(orders=[Order("LLY", "buy", 0.526, 500, "r")])
    client = FakeClient()
    submit(plan, client, log=tmp_path / "o.jsonl")
    assert client.sent[0].qty == 0.526


def test_account_snapshot_and_fractionable():
    from trading.core.alpaca_paper import account_snapshot, tradable_symbols

    class Client(FakeClient):
        def get_account(self):
            return SimpleNamespace(equity="100010", last_equity="100000", cash="97800.5")

        def get_all_positions(self):
            return [
                SimpleNamespace(
                    symbol="CMG",
                    qty="10",
                    avg_entry_price="35.7",
                    current_price="36.1",
                    market_value="361",
                    cost_basis="357",
                    unrealized_pl="4",
                    unrealized_plpc="0.0112",
                )
            ]

        def get_all_assets(self, request):
            return [
                SimpleNamespace(symbol="CMG", fractionable=True, tradable=True),
                SimpleNamespace(symbol="XYZ", fractionable=False, tradable=True),
                SimpleNamespace(symbol="OTHER", fractionable=True, tradable=True),
            ]

    snap = account_snapshot(Client())
    assert snap["cash"] == 97800.5 and snap["positions"][0]["unrealized_pl"] == 4
    assert "id" not in snap and "account_number" not in snap
    assert tradable_symbols(Client(), ["CMG", "XYZ", "GONE"]) == ({"CMG", "XYZ"}, {"CMG"})


def test_waiting_symbols():
    from trading.core.alpaca_paper import waiting_symbols

    class Client(FakeClient):
        count = 2

        def get_orders(self, request):
            assert request.status.value == "open"
            return [SimpleNamespace(symbol=f"S{i % 2}") for i in range(self.count)]

    client = Client()
    assert waiting_symbols(client) == {"S0", "S1"}
    client.count = 500  # maybe more than it listed, so don't guess
    with pytest.raises(RuntimeError):
        waiting_symbols(client)
