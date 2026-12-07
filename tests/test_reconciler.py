"""Trade reconciliation: fills, exits and realised results read back from the broker."""
from __future__ import annotations

import pytest

from app.execution.reconciler import TradeReconciler, summarize_closed_trades


class FakeRepository:
    def __init__(self, trades):
        self.trades = trades
        self.events = []

    def recent_trades(self, limit=500):
        return list(self.trades)

    def update_trade(self, broker_order_id, updates):
        for row in self.trades:
            if row["broker_order_id"] == broker_order_id:
                row.update(updates)

    def log_learning_event(self, record):
        self.events.append(record)


class FakeBroker:
    def __init__(self, orders):
        self.orders = orders

    def get_order(self, order_id):
        order = self.orders.get(order_id)
        if isinstance(order, Exception):
            raise order
        return order


def _entry(order_id="e1", status="accepted", **extra):
    row = dict(
        created_at="2026-01-05T15:00:00+00:00", symbol="AAPL", direction="long", quantity=10,
        risk_amount=50.0, broker_order_id=order_id, status=status, payload={},
    )
    row.update(extra)
    return row


def _order(status="filled", filled_qty=10.0, price=100.0, legs=()):
    return {
        "status": status, "filled_qty": filled_qty, "filled_avg_price": price,
        "filled_at": "2026-01-05T15:00:01+00:00", "legs": list(legs),
    }


def _leg(kind, status, price=None):
    return {"type": kind, "status": status, "filled_avg_price": price, "filled_qty": 10.0 if price else 0.0,
            "filled_at": "2026-01-06T15:00:00+00:00" if price else None}


def _run(trades, orders, positions=None):
    repository = FakeRepository(trades)
    changed = TradeReconciler(repository, FakeBroker(orders)).reconcile(positions or {})
    return repository, changed


def test_stop_out_is_recorded_with_its_loss():
    legs = [_leg("limit", "canceled"), _leg("stop", "filled", 95.0)]
    repository, _ = _run([_entry()], {"e1": _order(legs=legs)})

    row = repository.trades[0]
    assert row["status"] == "closed"
    assert row["payload"]["exit"]["reason"] == "stop_loss"
    assert row["payload"]["realized_pnl"] == pytest.approx(-50.0)
    assert row["payload"]["r_multiple"] == pytest.approx(-1.0)
    assert repository.events[0]["event_type"] == "trade_closed"


def test_target_hit_on_a_short_is_a_profit():
    legs = [_leg("limit", "filled", 90.0), _leg("stop", "canceled")]
    repository, _ = _run([_entry(direction="short")], {"e1": _order(legs=legs)})

    payload = repository.trades[0]["payload"]
    assert payload["exit"]["reason"] == "take_profit"
    assert payload["realized_pnl"] == pytest.approx(100.0)


def test_filled_entry_with_working_bracket_is_open():
    legs = [_leg("limit", "new"), _leg("stop", "held")]
    repository, changed = _run([_entry()], {"e1": _order(legs=legs)}, positions={"AAPL": 10.0})

    assert repository.trades[0]["status"] == "open"
    assert repository.trades[0]["payload"]["fill"]["price"] == 100.0
    assert len(changed) == 1
    # A second pass finds nothing new to write.
    assert TradeReconciler(repository, FakeBroker({"e1": _order(legs=legs)})).reconcile({"AAPL": 10.0}) == []


def test_agent_exit_closes_the_entry_at_the_exit_fill():
    legs = [_leg("limit", "canceled"), _leg("stop", "canceled")]
    exit_row = _entry("x1", status="exit_submitted", payload={"action": "exit"},
                      created_at="2026-01-07T15:00:00+00:00")
    exit_order = _order(price=104.0)
    exit_order["filled_at"] = "2026-01-07T15:00:02+00:00"
    repository, _ = _run([_entry(), exit_row], {"e1": _order(legs=legs), "x1": exit_order})

    entry, exit_ = repository.trades
    assert exit_["status"] == "exit_filled"
    assert entry["status"] == "closed"
    assert entry["payload"]["exit"]["reason"] == "opposing_signal"
    assert entry["payload"]["realized_pnl"] == pytest.approx(40.0)


def test_never_filled_and_unknown_orders_are_finished():
    repository, _ = _run(
        [_entry("e1"), _entry("e2")],
        {"e1": _order(status="canceled", filled_qty=0.0, price=None), "e2": None},
    )

    assert [row["status"] for row in repository.trades] == ["canceled", "not_found"]


def test_flat_with_no_bracket_and_no_exit_has_no_invented_result():
    legs = [_leg("limit", "canceled"), _leg("stop", "canceled")]
    repository, _ = _run([_entry()], {"e1": _order(legs=legs)})

    payload = repository.trades[0]["payload"]
    assert repository.trades[0]["status"] == "closed"
    assert payload["exit"]["reason"] == "closed_outside_agent"
    assert payload["realized_pnl"] is None


def test_broker_outage_leaves_rows_untouched_and_simulated_rows_are_skipped():
    trades = [_entry("e1"), _entry("sim-AAPL", status="simulated")]
    repository, changed = _run(trades, {"e1": RuntimeError("timeout")})

    assert changed == []
    assert [row["status"] for row in repository.trades] == ["accepted", "simulated"]


def test_summary_of_realised_results():
    trades = [
        {"status": "closed", "payload": {"realized_pnl": 100.0, "r_multiple": 2.0, "exit": {"reason": "take_profit"}}},
        {"status": "closed", "payload": {"realized_pnl": -50.0, "r_multiple": -1.0, "exit": {"reason": "stop_loss"}}},
        {"status": "closed", "payload": {"realized_pnl": None, "exit": {"reason": "closed_outside_agent"}}},
        {"status": "open", "payload": {}},
        {"status": "canceled", "payload": {}},
    ]

    summary = summarize_closed_trades(trades)

    assert summary["closed_trades"] == 2
    assert summary["open_trades"] == 1
    assert summary["win_rate"] == pytest.approx(0.5)
    assert summary["realized_pnl"] == pytest.approx(50.0)
    assert summary["profit_factor"] == pytest.approx(2.0)
    assert summary["average_r_multiple"] == pytest.approx(0.5)
    assert summary["by_exit_reason"]["closed_outside_agent"]["trades"] == 1
