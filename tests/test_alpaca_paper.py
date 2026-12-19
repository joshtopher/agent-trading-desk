import json
from types import SimpleNamespace

from trading.broker.alpaca_paper import read_account, submit
from trading.broker.planner import Order, OrderPlan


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
