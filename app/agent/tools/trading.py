from __future__ import annotations

import math
from typing import Any, Dict, List, Literal, Optional

from pydantic import Field, field_validator

from app.agent.errors import ToolError
from app.agent.tools.base import Tool, ToolContext, ToolInput
from app.utils.time import utc_now_iso

_SYMBOL_PATTERN = r"^[A-Za-z][A-Za-z0-9.\-]{0,9}$"
_AGENT_SIGNAL_SOURCE = "general_agent"
_SNAPSHOT_COLUMNS = (
    "close",
    "return_1",
    "return_5",
    "rsi_14",
    "macd_hist",
    "atr_14",
    "realized_vol_20",
    "price_zscore_20",
    "volume_zscore_20",
    "trend_strength",
    "drawdown_252",
)


def _clean(value: Any, digits: int = 4) -> Any:
    """Round floats and turn NaN/inf into None so results are valid, compact JSON."""
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, str)) or value is None:
        return value
    try:
        number = float(value)
    except (TypeError, ValueError):
        return str(value)
    if math.isnan(number) or math.isinf(number):
        return None
    return round(number, digits)


def _live(ctx: ToolContext) -> bool:
    return ctx.settings.trading_mode == "live"


# ----------------------------------------------------------------------
# Reads
# ----------------------------------------------------------------------


class NoInput(ToolInput):
    pass


def _status(ctx: ToolContext, args: NoInput) -> Dict[str, Any]:
    settings = ctx.settings
    repository = ctx.resources.repository
    worker = repository.read_runtime_state("worker_status") or {}
    controls = repository.read_runtime_state("controls") or {}
    status: Dict[str, Any] = {
        "trading_mode": settings.trading_mode,
        "live_trading_enabled": settings.enable_live_trading,
        "kill_switch": bool(settings.kill_switch or controls.get("kill_switch")),
        "kill_switch_reason": controls.get("kill_switch_reason"),
        "universe": settings.symbols,
        "risk_limits": {
            "max_risk_per_trade": settings.max_risk_per_trade,
            "max_daily_loss_pct": settings.max_daily_loss_pct,
            "max_portfolio_heat": settings.max_portfolio_heat,
            "max_position_pct": settings.max_position_pct,
            "max_open_positions": settings.max_open_positions,
        },
        "last_cycle_at": worker.get("last_cycle_at"),
        "last_error": worker.get("last_error"),
        "market_regime": worker.get("market_regime"),
        "current_portfolio_heat": _clean(worker.get("current_portfolio_heat")),
        "gross_exposure": _clean(worker.get("gross_exposure")),
    }
    broker = ctx.resources.broker
    if not broker.is_enabled:
        status["broker"] = "not connected: orders are simulated and no account equity is available"
        status["account_equity"] = _clean(worker.get("account_equity"), 2)
        status["open_positions"] = worker.get("open_positions", {})
        return status
    try:
        status["broker"] = "alpaca paper" if settings.alpaca_paper else "alpaca live"
        status["account_equity"] = _clean(broker.account_equity(), 2)
        status["day_pnl"] = _clean(broker.day_pnl(), 2)
        status["market_open"] = bool(broker.is_market_open())
        status["open_positions"] = {
            symbol: {key: _clean(value, 2) for key, value in detail.items()}
            for symbol, detail in broker.position_details().items()
        }
    except Exception as exc:
        status["broker_error"] = f"{type(exc).__name__}: {exc}"
    return status


class RecentActivityInput(ToolInput):
    limit: int = Field(default=10, ge=1, le=50)
    symbol: Optional[str] = Field(default=None, pattern=_SYMBOL_PATTERN)


def _recent_activity(ctx: ToolContext, args: RecentActivityInput) -> Dict[str, Any]:
    repository = ctx.resources.repository
    symbol = args.symbol.upper() if args.symbol else None
    trades = repository.recent_trades(limit=200 if symbol else args.limit)
    if symbol:
        trades = [row for row in trades if str(row.get("symbol", "")).upper() == symbol][-args.limit:]
    journal = repository.recent_journal(limit=args.limit, symbol=symbol)
    return {
        "trades": [
            {key: _clean(value) for key, value in row.items() if key not in {"model_weights", "payload"}}
            for row in trades
        ],
        # The journal payload repeats every model signal; the headline and body say it in prose.
        "journal": [{key: value for key, value in row.items() if key != "payload"} for row in journal],
    }


class SymbolInput(ToolInput):
    symbol: str = Field(pattern=_SYMBOL_PATTERN, description="Ticker, e.g. AAPL or SPY.")


def _analyze_symbol(ctx: ToolContext, args: SymbolInput) -> Dict[str, Any]:
    from app.backtesting.engine import WalkForwardBacktester
    from app.utils.regime import classify_market_regime

    symbol = args.symbol.upper()
    try:
        history = ctx.resources.market_data.fetch_symbol_history(symbol)
    except Exception as exc:
        raise ToolError(f"No market data for {symbol}: {exc}") from exc
    if history.empty:
        raise ToolError(f"No market data for {symbol}.")

    latest = history.iloc[-1]
    backtester = WalkForwardBacktester()
    backtester.market_data = ctx.resources.market_data
    rule_signals = {}
    for strategy in backtester.strategies:
        signal = strategy.generate_latest(history)
        rule_signals[strategy.name] = {"direction": signal.direction, "confidence": _clean(signal.confidence)}
    backtests = {
        name: {key: _clean(value) for key, value in result.metrics.items()}
        for name, result in backtester.run_for_symbol(symbol, frame=history).items()
    }
    return {
        "symbol": symbol,
        "as_of": str(history.index[-1]),
        "bars": int(len(history)),
        "market_regime": classify_market_regime(history),
        "latest": {column: _clean(latest.get(column)) for column in _SNAPSHOT_COLUMNS if column in history.columns},
        "rule_strategy_signals": rule_signals,
        "walk_forward_backtests": backtests,
        "note": (
            "Backtests are after the configured fees and slippage but are still history, not a "
            "forecast. The forecasting, sentiment and RL models are only consulted by trading_run_cycle."
        ),
    }


# ----------------------------------------------------------------------
# Actions
# ----------------------------------------------------------------------


class SubmitViewInput(ToolInput):
    symbol: str = Field(pattern=_SYMBOL_PATTERN)
    direction: Literal["long", "short", "flat"]
    confidence: float = Field(ge=0.0, le=1.0, description="How sure you are, 0 to 1. Be calibrated, not bold.")
    reasoning: str = Field(min_length=10, max_length=1000, description="The evidence behind the view.")


def _submit_view_gate(ctx: ToolContext, args: SubmitViewInput) -> str | None:
    if _live(ctx):
        return "live trading: this view feeds real-money decisions"
    if ctx.settings.agent_approval_mode == "strict":
        return "strict approval mode: every trading input is confirmed"
    return None


def _submit_view(ctx: ToolContext, args: SubmitViewInput) -> Dict[str, Any]:
    score = {"long": 1.0, "short": -1.0, "flat": 0.0}[args.direction] * args.confidence
    ctx.resources.repository.submit_external_signal(
        {
            "created_at": utc_now_iso(),
            "symbol": args.symbol.upper(),
            "direction": args.direction,
            "score": score,
            "confidence": args.confidence,
            "source": _AGENT_SIGNAL_SOURCE,
            "reasoning": args.reasoning,
            "consumed_at": None,
            "payload": {"caller_id": _AGENT_SIGNAL_SOURCE, "task_id": ctx.task_id},
        }
    )
    return {
        "status": "accepted",
        "symbol": args.symbol.upper(),
        "note": (
            "The view is one input to the ensemble on the next cycle for this symbol. The other "
            "models, the adversarial review and the risk manager still decide whether anything trades."
        ),
    }


class RunCycleInput(ToolInput):
    symbols: Optional[List[str]] = Field(
        default=None, description="Subset of the configured universe. Omit to run every symbol."
    )

    @field_validator("symbols")
    @classmethod
    def _upper(cls, value: Optional[List[str]]) -> Optional[List[str]]:
        return [symbol.strip().upper() for symbol in value] if value else value


def _run_cycle_gate(ctx: ToolContext, args: RunCycleInput) -> str | None:
    if _live(ctx):
        return "live trading: this cycle can place real-money orders"
    if ctx.settings.agent_approval_mode == "strict":
        return "strict approval mode: every trading action is confirmed"
    return None


def _run_cycle(ctx: ToolContext, args: RunCycleInput) -> Dict[str, Any]:
    universe = ctx.settings.symbols
    symbols = args.symbols or universe
    outside = [symbol for symbol in symbols if symbol not in universe]
    if outside:
        raise ToolError(
            f"{outside} are not in the configured universe {universe}. The universe is the owner's "
            "setting (UNIVERSE in .env); use request_owner_action if it should change."
        )
    results = ctx.resources.orchestrator().run_cycle(symbols)
    summaries = []
    for result in results:
        decision = result.get("decision") or {}
        plan = result.get("risk_plan") or {}
        summaries.append(
            {
                "symbol": result.get("symbol"),
                "direction": decision.get("direction"),
                "rating": decision.get("rating"),
                "confidence": _clean(decision.get("confidence")),
                "market_regime": decision.get("market_regime"),
                "risk_flags": decision.get("risk_flags"),
                "explanation": decision.get("explanation"),
                "risk_approved": plan.get("approved"),
                "quantity": plan.get("quantity"),
                "entry_price": _clean(plan.get("entry_price"), 2),
                "stop_loss": _clean(plan.get("stop_loss"), 2),
                "take_profit": _clean(plan.get("take_profit"), 2),
                "risk_reasons": plan.get("reasons"),
                "order": result.get("order_response"),
                "exit": result.get("exit_response"),
            }
        )
    missing = [symbol for symbol in symbols if symbol not in {item["symbol"] for item in summaries}]
    return {
        "trading_mode": ctx.settings.trading_mode,
        "results": summaries,
        "symbols_without_result": missing,
        "note": "A symbol without a result failed or was halted by the kill switch; see trading_status.",
    }


class KillSwitchInput(ToolInput):
    enabled: bool = Field(description="true stops new orders; false lets the engine trade again.")
    reason: str = Field(min_length=3, max_length=500)


def _kill_switch_gate(ctx: ToolContext, args: KillSwitchInput) -> str | None:
    # Stopping is always allowed. Starting again is the owner's call.
    return None if args.enabled else "it lets the trading engine place orders again"


def _set_kill_switch(ctx: ToolContext, args: KillSwitchInput) -> Dict[str, Any]:
    repository = ctx.resources.repository
    controls = dict(repository.read_runtime_state("controls") or {})
    controls.update(
        {
            "kill_switch": args.enabled,
            "kill_switch_reason": args.reason,
            "kill_switch_updated_at": utc_now_iso(),
        }
    )
    repository.write_runtime_state("controls", controls)
    repository.log_learning_event(
        {
            "created_at": utc_now_iso(),
            "event_type": "kill_switch_engaged" if args.enabled else "kill_switch_released",
            "message": f"General agent: {args.reason}",
            "payload": {"enabled": args.enabled, "task_id": ctx.task_id},
        }
    )
    return {
        "kill_switch": args.enabled,
        "note": "Open positions keep their stop and target orders; only new orders are affected.",
    }


TRADING_TOOLS: List[Tool] = [
    Tool(
        name="trading_status",
        description=(
            "Read the trading engine's state: paper or live mode, kill switch, account equity, open "
            "positions, risk limits and the last cycle's outcome. Call it before any trading decision."
        ),
        input_model=NoInput,
        handler=_status,
    ),
    Tool(
        name="trading_recent_activity",
        description="Read the engine's recent trades and its journal entries explaining each decision.",
        input_model=RecentActivityInput,
        handler=_recent_activity,
    ),
    Tool(
        name="trading_analyze_symbol",
        description=(
            "Fetch price history for one ticker and return the latest indicators, the market regime, "
            "what each rule-based strategy currently signals and how each has backtested. Read-only "
            "and works for any ticker, not just the trading universe."
        ),
        input_model=SymbolInput,
        handler=_analyze_symbol,
    ),
    Tool(
        name="trading_submit_view",
        description=(
            "Give the trading engine your own directional view on a ticker, with the evidence. It is "
            "blended into the ensemble as one voice on the next cycle; it cannot place an order by "
            "itself. Use it when research gives you a reasoned edge, not to force a trade."
        ),
        input_model=SubmitViewInput,
        handler=_submit_view,
        gate=_submit_view_gate,
        describe=lambda args: f"Submit a {args.direction} view on {args.symbol.upper()} to the trading engine",
    ),
    Tool(
        name="trading_run_cycle",
        description=(
            "Run one full decision cycle of the trading engine now: models, ensemble, risk sizing and, "
            "if every gate passes, a bracket order. This is the only way an order is placed. Runs "
            "unasked in paper mode; in live mode it waits for the owner. The first call in a process "
            "loads the model stack and can take minutes."
        ),
        input_model=RunCycleInput,
        handler=_run_cycle,
        gate=_run_cycle_gate,
        describe=lambda args: f"Run a trading cycle for {', '.join(args.symbols) if args.symbols else 'the whole universe'}",
    ),
    Tool(
        name="trading_set_kill_switch",
        description=(
            "Stop the engine from opening new positions (enabled=true), or let it trade again "
            "(enabled=false, which needs the owner's approval). Engage it whenever something looks wrong."
        ),
        input_model=KillSwitchInput,
        handler=_set_kill_switch,
        gate=_kill_switch_gate,
        describe=lambda args: ("Engage" if args.enabled else "Release") + " the trading kill switch",
    ),
]
