from __future__ import annotations

import os
from unittest.mock import patch

import pytest

os.environ.setdefault("TRADING_MODE", "paper")

from app.risk.risk_manager import RiskManager
from app.types import EnsembleDecision


def _make_decision(**overrides) -> EnsembleDecision:
    defaults = dict(
        symbol="AAPL",
        direction="long",
        confidence=0.75,
        weighted_score=0.5,
        weights={"nhits": 0.2, "lightgbm": 0.2},
        contributions={"nhits": 0.1, "lightgbm": 0.1},
    )
    defaults.update(overrides)
    return EnsembleDecision(**defaults)


@pytest.fixture
def risk_manager():
    return RiskManager()


class TestBuildTradePlan:
    def test_approved_long_trade(self, risk_manager):
        decision = _make_decision(direction="long", confidence=0.75)
        plan = risk_manager.build_trade_plan(
            symbol="AAPL",
            decision=decision,
            price=150.0,
            atr=3.0,
            interval_width=2.0,
            equity=100_000.0,
            current_daily_pnl=0.0,
        )
        assert plan.approved is True
        assert plan.quantity > 0
        assert plan.stop_loss < plan.entry_price
        assert plan.take_profit > plan.entry_price
        assert plan.direction == "long"

    def test_approved_short_trade(self, risk_manager):
        risk_manager.settings.allow_shorting = True
        decision = _make_decision(direction="short", confidence=0.75)
        plan = risk_manager.build_trade_plan(
            symbol="AAPL",
            decision=decision,
            price=150.0,
            atr=3.0,
            interval_width=2.0,
            equity=100_000.0,
            current_daily_pnl=0.0,
        )
        assert plan.approved is True
        assert plan.stop_loss > plan.entry_price
        assert plan.take_profit < plan.entry_price

    def test_rejected_flat_direction(self, risk_manager):
        decision = _make_decision(direction="flat", confidence=0.75)
        plan = risk_manager.build_trade_plan(
            symbol="AAPL",
            decision=decision,
            price=150.0,
            atr=3.0,
            interval_width=2.0,
            equity=100_000.0,
            current_daily_pnl=0.0,
        )
        assert plan.approved is False
        assert "flat" in " ".join(plan.reasons).lower()

    def test_rejected_low_confidence(self, risk_manager):
        decision = _make_decision(direction="long", confidence=0.30)
        plan = risk_manager.build_trade_plan(
            symbol="AAPL",
            decision=decision,
            price=150.0,
            atr=3.0,
            interval_width=2.0,
            equity=100_000.0,
            current_daily_pnl=0.0,
        )
        assert plan.approved is False
        assert any("confidence" in r.lower() for r in plan.reasons)

    def test_rejected_daily_loss_limit(self, risk_manager):
        decision = _make_decision(direction="long", confidence=0.75)
        plan = risk_manager.build_trade_plan(
            symbol="AAPL",
            decision=decision,
            price=150.0,
            atr=3.0,
            interval_width=2.0,
            equity=100_000.0,
            current_daily_pnl=-5000.0,
        )
        assert plan.approved is False
        assert any("daily loss" in r.lower() for r in plan.reasons)

    def test_rejected_kill_switch(self, risk_manager):
        risk_manager.settings.kill_switch = True
        decision = _make_decision(direction="long", confidence=0.75)
        plan = risk_manager.build_trade_plan(
            symbol="AAPL",
            decision=decision,
            price=150.0,
            atr=3.0,
            interval_width=2.0,
            equity=100_000.0,
            current_daily_pnl=0.0,
        )
        assert plan.approved is False
        assert any("kill switch" in r.lower() for r in plan.reasons)
        risk_manager.settings.kill_switch = False

    def test_rejected_max_positions(self, risk_manager):
        decision = _make_decision(direction="long", confidence=0.75)
        open_positions = {f"SYM{i}": 10.0 for i in range(risk_manager.settings.max_open_positions)}
        plan = risk_manager.build_trade_plan(
            symbol="AAPL",
            decision=decision,
            price=150.0,
            atr=3.0,
            interval_width=2.0,
            equity=100_000.0,
            current_daily_pnl=0.0,
            open_positions=open_positions,
        )
        assert plan.approved is False
        assert any("positions" in r.lower() for r in plan.reasons)

    def test_shorting_disabled_rejects_short(self, risk_manager):
        risk_manager.settings.allow_shorting = False
        decision = _make_decision(direction="short", confidence=0.75)
        plan = risk_manager.build_trade_plan(
            symbol="AAPL",
            decision=decision,
            price=150.0,
            atr=3.0,
            interval_width=2.0,
            equity=100_000.0,
            current_daily_pnl=0.0,
        )
        assert plan.approved is False
        assert any("shorting" in r.lower() for r in plan.reasons)

    def test_adversarial_review_veto_rejects_trade(self, risk_manager):
        decision = _make_decision(
            direction="long",
            confidence=0.80,
            risk_flags=["Risk review vetoed trade setup"],
            debate={"risk_veto": True},
        )
        plan = risk_manager.build_trade_plan(
            symbol="AAPL",
            decision=decision,
            price=150.0,
            atr=3.0,
            interval_width=2.0,
            equity=100_000.0,
            current_daily_pnl=0.0,
        )
        assert plan.approved is False
        assert any("adversarial" in r.lower() for r in plan.reasons)
        assert plan.metadata["decision_risk_flags"] == ["Risk review vetoed trade setup"]

    def _plan(self, risk_manager, **overrides):
        values = dict(
            symbol="AAPL",
            decision=_make_decision(direction="long", confidence=1.0, market_regime="bull_trend_low_vol"),
            price=100.0,
            atr=2.0,
            interval_width=1.0,
            equity=100_000.0,
            current_daily_pnl=0.0,
        )
        values.update(overrides)
        return risk_manager.build_trade_plan(**values)

    def test_trade_risks_about_one_percent_of_equity(self, risk_manager):
        plan = self._plan(risk_manager)

        # stop distance 3.0, 1% of 100k = 1,000 at risk, scaled by ~0.99 uncertainty
        assert plan.approved is True
        assert plan.quantity == 330
        assert plan.risk_amount == pytest.approx(990.0)
        assert plan.risk_amount <= 100_000.0 * risk_manager.settings.max_risk_per_trade

    def test_heat_is_measured_at_the_stops_not_by_position_value(self, risk_manager):
        # 60% of equity is already invested, but only 2% of equity is at risk.
        plan = self._plan(risk_manager, current_open_notional=60_000.0, current_open_risk=2_000.0)

        assert plan.approved is True
        assert plan.quantity == 330
        assert plan.metadata["projected_portfolio_heat"] == pytest.approx(0.0299)

    def test_heat_cap_shrinks_trade_to_remaining_risk_budget(self, risk_manager):
        plan = self._plan(risk_manager, current_open_risk=9_700.0)

        assert plan.approved is True
        assert plan.quantity == 100  # 300 of risk left / 3.0 stop distance
        assert plan.metadata["projected_portfolio_heat"] <= risk_manager.settings.max_portfolio_heat
        assert "Portfolio heat cap reduced position size" in plan.metadata["notes"]

    def test_heat_cap_blocks_trade_when_budget_is_spent(self, risk_manager):
        plan = self._plan(risk_manager, current_open_risk=10_000.0)

        assert plan.approved is False
        assert plan.quantity == 0
        assert "Portfolio heat cap reduced quantity to zero" in plan.reasons

    def test_position_size_cap_limits_tight_stop_trades(self, risk_manager):
        # A very tight stop would otherwise buy far more than 20% of equity.
        plan = self._plan(risk_manager, symbol="PENNY", price=0.50, atr=0.001, interval_width=0.0005)

        assert plan.approved is True
        assert plan.notional <= 100_000.0 * risk_manager.settings.max_position_pct
        assert "Position size cap reduced position size" in plan.metadata["notes"]

    def test_gross_exposure_cap_prevents_leverage(self, risk_manager):
        plan = self._plan(risk_manager, current_open_notional=95_000.0)

        assert plan.approved is True
        assert plan.notional <= 5_000.0
        assert plan.metadata["projected_gross_exposure"] <= risk_manager.settings.max_gross_exposure

    def test_fully_invested_account_takes_no_new_trade(self, risk_manager):
        plan = self._plan(risk_manager, current_open_notional=100_000.0)

        assert plan.approved is False
        assert "Gross exposure cap reduced quantity to zero" in plan.reasons

    def test_notional_and_risk_amount_positive(self, risk_manager):
        decision = _make_decision(direction="long", confidence=0.75)
        plan = risk_manager.build_trade_plan(
            symbol="AAPL",
            decision=decision,
            price=150.0,
            atr=3.0,
            interval_width=2.0,
            equity=100_000.0,
            current_daily_pnl=0.0,
        )
        assert plan.notional >= 0
        assert plan.risk_amount >= 0

    def test_drawdown_circuit_breaker_blocks_trade(self, risk_manager):
        decision = _make_decision(direction="long", confidence=0.85)
        plan = risk_manager.build_trade_plan(
            symbol="AAPL",
            decision=decision,
            price=150.0,
            atr=3.0,
            interval_width=2.0,
            equity=85_000.0,
            current_daily_pnl=0.0,
            peak_equity=100_000.0,
        )
        assert plan.approved is False
        assert any("circuit breaker" in r.lower() for r in plan.reasons)

    def test_drawdown_scales_position_down(self, risk_manager):
        decision = _make_decision(direction="long", confidence=0.85, market_regime="bull_trend_low_vol")
        plan_no_dd = risk_manager.build_trade_plan(
            symbol="AAPL",
            decision=decision,
            price=150.0,
            atr=3.0,
            interval_width=2.0,
            equity=100_000.0,
            current_daily_pnl=0.0,
            peak_equity=100_000.0,
        )
        plan_with_dd = risk_manager.build_trade_plan(
            symbol="AAPL",
            decision=decision,
            price=150.0,
            atr=3.0,
            interval_width=2.0,
            equity=95_000.0,
            current_daily_pnl=0.0,
            peak_equity=100_000.0,
        )
        assert plan_with_dd.quantity < plan_no_dd.quantity

    def test_regime_scales_bear_smaller_than_bull(self, risk_manager):
        decision_bull = _make_decision(direction="long", confidence=0.85, market_regime="bull_trend_low_vol")
        decision_bear = _make_decision(direction="long", confidence=0.85, market_regime="bear_trend_high_vol")
        plan_bull = risk_manager.build_trade_plan(
            symbol="AAPL", decision=decision_bull, price=150.0,
            atr=3.0, interval_width=2.0, equity=100_000.0, current_daily_pnl=0.0,
        )
        plan_bear = risk_manager.build_trade_plan(
            symbol="AAPL", decision=decision_bear, price=150.0,
            atr=3.0, interval_width=2.0, equity=100_000.0, current_daily_pnl=0.0,
        )
        assert plan_bear.quantity < plan_bull.quantity
