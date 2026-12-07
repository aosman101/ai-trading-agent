"""Regression tests for order-placement safety.

Each test here pins down a way the agent could previously send orders it
should not have sent (or fail to send ones it should).
"""
from __future__ import annotations

from datetime import datetime, timezone
from types import SimpleNamespace

import pytest

from app.execution.alpaca_broker import AlpacaBroker, regular_session_open
from app.types import RiskPlan
from tests.test_orchestrator import (
    FakeBroker,
    FakeModelTrainer,
    FakePredictor,
    FakeRLAgent,
    FakeBacktester,
    _build_orchestrator,
    _history_frame,
)


def _flat_broker(**overrides) -> FakeBroker:
    broker = FakeBroker()
    broker.positions = {}
    for key, value in overrides.items():
        setattr(broker, key, value)
    return broker


# ---------------------------------------------------------------------------
# Duplicate / mistimed entries
# ---------------------------------------------------------------------------


def test_entry_is_placed_when_flat_and_market_open():
    orchestrator = _build_orchestrator()
    orchestrator.broker = _flat_broker()

    result = orchestrator.run_cycle_for_symbol("AAPL")

    assert result["risk_plan"]["approved"] is True
    assert len(orchestrator.broker.orders) == 1


def test_no_new_entry_while_already_holding_the_symbol():
    orchestrator = _build_orchestrator()
    orchestrator.broker = _flat_broker(positions={"AAPL": 10.0})

    result = orchestrator.run_cycle_for_symbol("AAPL")

    assert result["decision"]["direction"] == "long"
    assert orchestrator.broker.orders == []
    assert result["risk_plan"]["approved"] is False
    assert any("Already holding" in reason for reason in result["risk_plan"]["reasons"])


def test_no_new_entry_while_an_order_is_still_working():
    orchestrator = _build_orchestrator()
    orchestrator.broker = _flat_broker(working_symbols={"AAPL"})

    result = orchestrator.run_cycle_for_symbol("AAPL")

    assert orchestrator.broker.orders == []
    assert any("open order" in reason for reason in result["risk_plan"]["reasons"])


def test_no_entry_when_market_is_closed():
    orchestrator = _build_orchestrator()
    orchestrator.broker = _flat_broker(market_open=False)

    result = orchestrator.run_cycle_for_symbol("AAPL")

    assert orchestrator.broker.orders == []
    assert any("Market is closed" in reason for reason in result["risk_plan"]["reasons"])


def test_market_closed_gate_can_be_disabled(monkeypatch):
    orchestrator = _build_orchestrator()
    monkeypatch.setattr(orchestrator.settings, "trade_only_when_market_open", False)
    orchestrator.broker = _flat_broker(market_open=False)

    orchestrator.run_cycle_for_symbol("AAPL")

    assert len(orchestrator.broker.orders) == 1


def test_clock_failure_is_treated_as_market_closed():
    orchestrator = _build_orchestrator()

    class BrokenClockBroker(FakeBroker):
        def is_market_open(self):
            raise RuntimeError("clock endpoint down")

    broker = BrokenClockBroker()
    broker.positions = {}
    orchestrator.broker = broker

    orchestrator.run_cycle_for_symbol("AAPL")

    assert broker.orders == []


def test_only_one_entry_per_symbol_per_bar():
    """Simulated fills never show up as positions, so the bar guard must stop repeats."""
    orchestrator = _build_orchestrator()
    orchestrator.broker = _flat_broker()

    orchestrator.run_cycle_for_symbol("AAPL")
    second = orchestrator.run_cycle_for_symbol("AAPL")

    assert len(orchestrator.broker.orders) == 1
    assert any("already placed on this bar" in reason for reason in second["risk_plan"]["reasons"])


def test_entry_carries_idempotent_client_order_id():
    orchestrator = _build_orchestrator()
    orchestrator.broker = _flat_broker()

    orchestrator.run_cycle_for_symbol("AAPL")

    plan = orchestrator.broker.orders[0]
    assert plan.metadata["client_order_id"].startswith("agent-AAPL-")


def test_unfilled_entries_count_towards_heat_and_position_limits():
    orchestrator = _build_orchestrator()
    orchestrator.broker = _flat_broker(working_symbols={"MSFT"})
    orchestrator._pending_entries = {"MSFT": {"quantity": 10.0, "notional": 9_000.0}}

    result = orchestrator.run_cycle_for_symbol("AAPL")

    metadata = result["risk_plan"]["metadata"]
    assert metadata["current_open_notional"] == pytest.approx(9_000.0)
    # The MSFT order is still working at the broker, so it stays tracked.
    assert "MSFT" in orchestrator._pending_entries


def test_pending_entry_is_forgotten_once_filled_or_cancelled():
    orchestrator = _build_orchestrator()
    orchestrator.broker = _flat_broker()
    orchestrator._pending_entries = {"MSFT": {"quantity": 10.0, "notional": 9_000.0}}

    result = orchestrator.run_cycle_for_symbol("AAPL")

    assert "MSFT" not in orchestrator._pending_entries
    assert result["risk_plan"]["metadata"]["current_open_notional"] == pytest.approx(0.0)


# ---------------------------------------------------------------------------
# Runtime kill switch
# ---------------------------------------------------------------------------


def test_runtime_kill_switch_stops_cycle_without_restart():
    orchestrator = _build_orchestrator()
    orchestrator.broker = _flat_broker()
    orchestrator.repository.runtime_state["controls"] = {"kill_switch": True}

    results = orchestrator.run_cycle(["AAPL"])

    assert results == []
    assert orchestrator.broker.orders == []
    assert "Kill switch" in orchestrator.repository.runtime_state["worker_status"]["last_error"]


# ---------------------------------------------------------------------------
# Exits
# ---------------------------------------------------------------------------


def _bearish_models():
    return SimpleNamespace(
        finbert=FakePredictor("finbert", "short", -0.9, 0.9),
        ppo=FakeRLAgent("ppo", "short"),
        dqn=FakeRLAgent("dqn", "short"),
        itransformer=None,
        backtester=FakeBacktester(),
    )


def test_long_position_is_closed_when_ensemble_turns_short():
    orchestrator = _build_orchestrator()
    orchestrator.models = _bearish_models()
    orchestrator.rule_strategies = []
    orchestrator.repository.recent_predictions = lambda limit=100: []
    orchestrator.broker = _flat_broker(positions={"AAPL": 10.0})

    result = orchestrator.run_cycle_for_symbol("AAPL")

    assert result["decision"]["direction"] == "short"
    assert orchestrator.broker.closed == ["AAPL"]
    assert orchestrator.broker.orders == []
    assert result["exit_response"]["status"] == "submitted"
    assert orchestrator.repository.journal_entries[-1]["event_type"] == "position_closed"
    exit_trade = orchestrator.repository.trades_logged[-1]
    assert exit_trade["status"] == "exit_submitted"
    assert exit_trade["quantity"] == 10


def test_exit_waits_for_market_open():
    orchestrator = _build_orchestrator()
    orchestrator.models = _bearish_models()
    orchestrator.rule_strategies = []
    orchestrator.repository.recent_predictions = lambda limit=100: []
    orchestrator.broker = _flat_broker(positions={"AAPL": 10.0}, market_open=False)

    result = orchestrator.run_cycle_for_symbol("AAPL")

    assert orchestrator.broker.closed == []
    assert result["exit_response"] is None


def test_exit_on_opposing_signal_can_be_disabled(monkeypatch):
    orchestrator = _build_orchestrator()
    monkeypatch.setattr(orchestrator.settings, "exit_on_opposing_signal", False)
    orchestrator.models = _bearish_models()
    orchestrator.rule_strategies = []
    orchestrator.repository.recent_predictions = lambda limit=100: []
    orchestrator.broker = _flat_broker(positions={"AAPL": 10.0})

    orchestrator.run_cycle_for_symbol("AAPL")

    assert orchestrator.broker.closed == []


# ---------------------------------------------------------------------------
# Live-trading gate
# ---------------------------------------------------------------------------


def test_live_gate_counts_real_broker_statuses(monkeypatch):
    orchestrator = _build_orchestrator()
    monkeypatch.setattr(orchestrator.settings, "trading_mode", "live")
    monkeypatch.setattr(orchestrator.settings, "enable_live_trading", True)
    monkeypatch.setattr(orchestrator.settings, "paper_days_required", 2)
    orchestrator.repository.recent_trades = lambda limit=100: [
        {"created_at": "2026-01-05T15:00:00+00:00", "status": "accepted"},
        # Rows written before statuses were normalised look like this.
        {"created_at": "2026-01-06T15:00:00+00:00", "status": "OrderStatus.PENDING_NEW"},
        {"created_at": "2026-01-07T15:00:00+00:00", "status": "rejected"},
    ]

    assert orchestrator._can_place_order() is True

    monkeypatch.setattr(orchestrator.settings, "paper_days_required", 3)
    assert orchestrator._can_place_order() is False


# ---------------------------------------------------------------------------
# Retraining evaluation
# ---------------------------------------------------------------------------


def test_rl_evaluation_does_not_need_target_columns():
    """Live history has no forward_return_* columns; evaluation used to score all zeros."""
    orchestrator = _build_orchestrator()
    orchestrator.model_trainer = FakeModelTrainer(None)
    history = _history_frame().drop(
        columns=[
            "forward_return_1",
            "forward_return_5",
            "forward_return_10",
            "target_up_1",
            "target_up_5",
            "target_up_10",
        ]
    )
    bundle = SimpleNamespace(ppo=FakeRLAgent("ppo", "long"), dqn=FakeRLAgent("dqn", "short"))

    long_metrics = orchestrator._evaluate_rl_component(bundle, "ppo", "AAPL", history)
    short_metrics = orchestrator._evaluate_rl_component(bundle, "dqn", "AAPL", history)

    assert long_metrics["total_return"] == pytest.approx(0.10)
    assert long_metrics["accuracy"] == pytest.approx(1.0)
    assert short_metrics["total_return"] < 0
    assert short_metrics["accuracy"] == pytest.approx(0.0)


def test_rl_evaluation_scores_only_the_holdout_window(monkeypatch):
    orchestrator = _build_orchestrator()
    orchestrator.model_trainer = FakeModelTrainer(None)
    monkeypatch.setattr(orchestrator.settings, "backtest_test_window_bars", 2)
    bundle = SimpleNamespace(ppo=FakeRLAgent("ppo", "long"))

    metrics = orchestrator._evaluate_rl_component(bundle, "ppo", "AAPL", _history_frame())

    assert metrics["samples"] == pytest.approx(2.0)
    assert metrics["total_return"] == pytest.approx(110 / 106 - 1.0)


def test_retrain_trains_candidate_without_the_holdout_window(monkeypatch):
    orchestrator = _build_orchestrator()
    monkeypatch.setattr(orchestrator.settings, "backtest_test_window_bars", 63)
    trainer = FakeModelTrainer(
        SimpleNamespace(ppo=FakeRLAgent("ppo", "long"), dqn=FakeRLAgent("dqn", "long"))
    )
    orchestrator.model_trainer = trainer

    orchestrator.retrain(["AAPL"])

    assert trainer.bootstrap_calls == [{"symbols": ["AAPL"], "persist": False, "holdout_bars": 63}]


# ---------------------------------------------------------------------------
# Model performance bookkeeping
# ---------------------------------------------------------------------------


def _prediction(created_at: str, direction: str) -> dict:
    return {
        "created_at": created_at,
        "symbol": "AAPL",
        "payload": {"model_signals": [{"name": "nhits", "direction": direction, "confidence": 0.8}]},
    }


def test_repeated_predictions_on_one_bar_count_once():
    orchestrator = _build_orchestrator()
    # Newest first, exactly as the repository returns them. Three of them were
    # made on the same daily bar by hourly cycles.
    orchestrator.repository.recent_predictions = lambda limit=100: [
        _prediction("2024-01-04T20:00:00+00:00", "long"),
        _prediction("2024-01-04T19:00:00+00:00", "long"),
        _prediction("2024-01-04T18:00:00+00:00", "long"),
        _prediction("2024-01-03T18:00:00+00:00", "long"),
    ]

    orchestrator._refresh_model_performance("AAPL", _history_frame().reset_index(names="ds"))

    metrics = orchestrator.repository.runtime_state["model_performance"]["global"]["nhits"]
    assert metrics["samples"] == pytest.approx(2.0)


def test_recent_predictions_carry_the_most_weight():
    orchestrator = _build_orchestrator()
    # Prices only rise in the fixture, so "long" is right and "short" is wrong.
    orchestrator.repository.recent_predictions = lambda limit=100: [
        _prediction("2024-01-05T18:00:00+00:00", "long"),  # newest: correct
        _prediction("2024-01-04T18:00:00+00:00", "short"),
        _prediction("2024-01-03T18:00:00+00:00", "short"),
        _prediction("2024-01-02T18:00:00+00:00", "short"),  # oldest: wrong
    ]

    orchestrator._refresh_model_performance("AAPL", _history_frame().reset_index(names="ds"))

    metrics = orchestrator.repository.runtime_state["model_performance"]["global"]["nhits"]
    # Unweighted accuracy would be 0.25; the newest (correct) call must count for more.
    assert metrics["accuracy"] > 0.25


def test_unavailable_placeholders_are_not_scored():
    orchestrator = _build_orchestrator()
    orchestrator.repository.recent_predictions = lambda limit=100: [
        {
            "created_at": "2024-01-03T18:00:00+00:00",
            "symbol": "AAPL",
            "payload": {
                "model_signals": [
                    {"name": "nhits", "direction": "flat", "confidence": 0.0, "metadata": {"unavailable": True}},
                    {"name": "finbert", "direction": "long", "confidence": 0.6},
                ]
            },
        }
    ]

    orchestrator._refresh_model_performance("AAPL", _history_frame().reset_index(names="ds"))

    global_metrics = orchestrator.repository.runtime_state["model_performance"]["global"]
    assert "finbert" in global_metrics
    assert "nhits" not in global_metrics


def test_unconfigured_dsi_models_do_not_dilute_the_ensemble():
    orchestrator = _build_orchestrator()
    orchestrator.broker = _flat_broker()

    result = orchestrator.run_cycle_for_symbol("AAPL")

    weights = result["decision"]["weights"]
    assert not {"nhits", "tft", "lightgbm"} & set(weights)
    assert sum(weights.values()) == pytest.approx(1.0)


def test_duplicate_external_sources_collapse_to_latest():
    orchestrator = _build_orchestrator()
    orchestrator.broker = _flat_broker()
    orchestrator.repository._external_signals = [
        {"id": 1, "symbol": "AAPL", "direction": "short", "score": -0.9, "confidence": 0.9, "source": "site_a"},
        {"id": 2, "symbol": "AAPL", "direction": "long", "score": 0.7, "confidence": 0.8, "source": "site_a"},
    ]

    orchestrator.run_cycle_for_symbol("AAPL")

    logged = orchestrator.repository.predictions_logged[0]
    external = [s for s in logged["payload"]["model_signals"] if s["name"] == "external:site_a"]
    assert len(external) == 1
    assert external[0]["direction"] == "long"
    assert {"1", "2"} <= orchestrator.repository._consumed_signal_ids


# ---------------------------------------------------------------------------
# Broker adapter
# ---------------------------------------------------------------------------


def _plan(**overrides) -> RiskPlan:
    values = dict(
        approved=True,
        symbol="AAPL",
        direction="long",
        quantity=5,
        entry_price=100.0,
        stop_loss=95.0,
        take_profit=110.0,
        metadata={"client_order_id": "agent-AAPL-20240109"},
    )
    values.update(overrides)
    return RiskPlan(**values)


class RecordingAlpacaClient:
    def __init__(self, open_orders=None):
        self.submitted = []
        self.cancelled = []
        self.closed = []
        self._open_orders = list(open_orders or [])

    def submit_order(self, order_data):
        from alpaca.trading.enums import OrderStatus

        self.submitted.append(order_data)
        return SimpleNamespace(id="abc-123", symbol=order_data.symbol, qty=order_data.qty, status=OrderStatus.ACCEPTED)

    def get_clock(self):
        return SimpleNamespace(is_open=True)

    def get_orders(self, filter=None):
        symbols = set(getattr(filter, "symbols", None) or [])
        return [o for o in self._open_orders if not symbols or o.symbol in symbols]

    def cancel_order_by_id(self, order_id):
        self.cancelled.append(order_id)
        self._open_orders = [o for o in self._open_orders if o.id != order_id]

    def close_position(self, symbol):
        from alpaca.trading.enums import OrderStatus

        self.closed.append(symbol)
        return SimpleNamespace(id="close-1", symbol=symbol, qty="10", status=OrderStatus.PENDING_NEW)


def _broker_with(client) -> AlpacaBroker:
    broker = AlpacaBroker.__new__(AlpacaBroker)
    broker.settings = SimpleNamespace(environment="dev", paper_equity_fallback=100_000.0)
    broker.client = client
    return broker


def test_bracket_order_survives_overnight_and_reports_plain_status():
    pytest.importorskip("alpaca")
    from alpaca.trading.enums import OrderClass, TimeInForce

    client = RecordingAlpacaClient()
    broker = _broker_with(client)

    response = broker.place_bracket_order(_plan())

    request = client.submitted[0]
    # A DAY bracket cancels its stop and target at the close, leaving a swing
    # position unprotected overnight.
    assert request.time_in_force == TimeInForce.GTC
    assert request.order_class == OrderClass.BRACKET
    assert request.client_order_id == "agent-AAPL-20240109"
    assert response["status"] == "accepted"


def test_close_position_cancels_bracket_legs_first():
    pytest.importorskip("alpaca")
    legs = [SimpleNamespace(id="leg-1", symbol="AAPL"), SimpleNamespace(id="leg-2", symbol="AAPL")]
    client = RecordingAlpacaClient(open_orders=legs + [SimpleNamespace(id="other", symbol="MSFT")])
    broker = _broker_with(client)

    response = broker.close_position("AAPL")

    assert client.cancelled == ["leg-1", "leg-2"]
    assert client.closed == ["AAPL"]
    assert response["status"] == "pending_new"


def test_open_order_symbols_lists_symbols_with_working_orders():
    pytest.importorskip("alpaca")
    client = RecordingAlpacaClient(open_orders=[SimpleNamespace(id="1", symbol="AAPL"), SimpleNamespace(id="2", symbol="aapl")])
    broker = _broker_with(client)

    assert broker.open_order_symbols() == {"AAPL"}


def test_simulated_broker_uses_regular_session_hours():
    monday_open = datetime(2026, 1, 5, 15, 0, tzinfo=timezone.utc)  # 10:00 New York
    monday_late = datetime(2026, 1, 5, 22, 0, tzinfo=timezone.utc)  # 17:00 New York
    saturday = datetime(2026, 1, 3, 15, 0, tzinfo=timezone.utc)

    assert regular_session_open(monday_open) is True
    assert regular_session_open(monday_late) is False
    assert regular_session_open(saturday) is False
