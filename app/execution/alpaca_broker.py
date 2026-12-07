from __future__ import annotations

import time
from datetime import datetime, time as clock_time
from typing import Any, Dict
from zoneinfo import ZoneInfo

from app.config import get_settings
from app.types import RiskPlan
from app.utils.logging import get_logger
from app.utils.time import utc_now

logger = get_logger(__name__)

_NEW_YORK = ZoneInfo("America/New_York")
_SESSION_OPEN = clock_time(9, 30)
_SESSION_CLOSE = clock_time(16, 0)
_CANCEL_WAIT_SECONDS = 5.0
_CANCEL_POLL_SECONDS = 0.25


def regular_session_open(now: datetime) -> bool:
    """Approximate US equity regular hours. Used only when no broker is connected.

    It knows nothing about exchange holidays or half days; with a real broker
    connection the exchange clock is used instead.
    """
    local = now.astimezone(_NEW_YORK)
    if local.weekday() >= 5:
        return False
    return _SESSION_OPEN <= local.time() < _SESSION_CLOSE


def _plain(value: Any) -> str:
    """Render an SDK enum (or plain string) as its lowercase wire value."""
    return str(getattr(value, "value", value) or "").lower()


def _number(value: Any) -> float | None:
    if value is None or value == "":
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _timestamp(value: Any) -> str | None:
    if value is None:
        return None
    return value.isoformat() if hasattr(value, "isoformat") else str(value)


def _order_summary(order: Any) -> Dict[str, Any]:
    """Flatten an SDK order (and any bracket legs) into plain values."""
    return {
        "id": str(order.id),
        "client_order_id": getattr(order, "client_order_id", None),
        "symbol": str(order.symbol).upper(),
        "side": _plain(getattr(order, "side", None)),
        "type": _plain(getattr(order, "order_type", None) or getattr(order, "type", None)),
        "status": _plain(getattr(order, "status", None)),
        "qty": _number(getattr(order, "qty", None)),
        "filled_qty": _number(getattr(order, "filled_qty", None)),
        "filled_avg_price": _number(getattr(order, "filled_avg_price", None)),
        "filled_at": _timestamp(getattr(order, "filled_at", None)),
        "stop_price": _number(getattr(order, "stop_price", None)),
        "limit_price": _number(getattr(order, "limit_price", None)),
        "legs": [_order_summary(leg) for leg in (getattr(order, "legs", None) or [])],
    }


class AlpacaBroker:
    def __init__(self) -> None:
        self.settings = get_settings()
        self.client = None
        if self.settings.alpaca_api_key and self.settings.alpaca_secret_key:
            try:
                from alpaca.trading.client import TradingClient  # type: ignore
            except Exception as exc:
                raise ImportError("alpaca-py is required for AlpacaBroker") from exc

            self.client = TradingClient(
                api_key=self.settings.alpaca_api_key,
                secret_key=self.settings.alpaca_secret_key,
                paper=self.settings.alpaca_paper,
            )

    @property
    def is_enabled(self) -> bool:
        return self.client is not None

    def account_equity(self) -> float:
        if not self.client:
            if self.settings.environment != "dev":
                raise RuntimeError(
                    "Alpaca broker is not configured. Refusing to return paper_equity_fallback "
                    "outside dev to avoid sizing trades against phantom capital."
                )
            return self.settings.paper_equity_fallback
        account = self.client.get_account()
        return float(account.equity)

    def day_pnl(self) -> float:
        if not self.client:
            return 0.0
        account = self.client.get_account()
        return float(account.equity) - float(account.last_equity)

    def list_open_positions(self) -> Dict[str, float]:
        if not self.client:
            return {}
        positions = self.client.get_all_positions()
        return {position.symbol: float(position.qty) for position in positions}

    def position_details(self) -> Dict[str, Dict[str, float]]:
        """Open positions with the broker's own prices, so no extra price lookups are needed."""
        if not self.client:
            return {}
        details: Dict[str, Dict[str, float]] = {}
        for position in self.client.get_all_positions():
            qty = float(position.qty)
            current_price = _number(getattr(position, "current_price", None))
            entry_price = _number(getattr(position, "avg_entry_price", None))
            market_value = _number(getattr(position, "market_value", None))
            if market_value is None and current_price is not None:
                market_value = qty * current_price
            details[str(position.symbol).upper()] = {
                "qty": qty,
                "avg_entry_price": entry_price or 0.0,
                "current_price": current_price or entry_price or 0.0,
                "market_value": market_value or 0.0,
                "unrealized_pl": _number(getattr(position, "unrealized_pl", None)) or 0.0,
            }
        return details

    def is_market_open(self) -> bool:
        if not self.client:
            return regular_session_open(utc_now())
        return bool(self.client.get_clock().is_open)

    def _open_orders(self, symbol: str | None = None) -> list[Any]:
        if not self.client:
            return []
        from alpaca.trading.enums import QueryOrderStatus  # type: ignore
        from alpaca.trading.requests import GetOrdersRequest  # type: ignore

        request = GetOrdersRequest(
            status=QueryOrderStatus.OPEN,
            limit=500,
            symbols=[symbol] if symbol else None,
        )
        return list(self.client.get_orders(filter=request))

    def open_order_symbols(self) -> set[str]:
        """Symbols with any working order: unfilled entries and live bracket legs."""
        return {str(order.symbol).upper() for order in self._open_orders()}

    def working_orders(self) -> list[Dict[str, Any]]:
        """Every working order, bracket legs included, as plain dictionaries."""
        flattened: list[Dict[str, Any]] = []
        for order in self._open_orders():
            summary = _order_summary(order)
            legs = summary.pop("legs")
            flattened.append(summary)
            for leg in legs:
                leg.pop("legs", None)
                flattened.append(leg)
        return flattened

    def get_order(self, order_id: str) -> Dict[str, Any] | None:
        """One order with its bracket legs, or None if the broker does not know it."""
        if not self.client:
            return None
        from alpaca.common.exceptions import APIError  # type: ignore
        from alpaca.trading.requests import GetOrderByIdRequest  # type: ignore

        try:
            order = self.client.get_order_by_id(order_id, filter=GetOrderByIdRequest(nested=True))
        except APIError as exc:
            if getattr(exc, "status_code", None) == 404:
                return None
            raise
        return _order_summary(order)

    def place_bracket_order(self, trade_plan: RiskPlan) -> Dict[str, Any]:
        if not trade_plan.approved:
            raise ValueError("Trade plan was not approved by risk manager")

        if not self.client:
            logger.info("Alpaca disabled. Returning simulated order for %s", trade_plan.symbol)
            return {
                "id": f"sim-{trade_plan.symbol}",
                "symbol": trade_plan.symbol,
                "qty": trade_plan.quantity,
                "status": "simulated",
            }

        from alpaca.trading.enums import OrderClass, OrderSide, TimeInForce  # type: ignore
        from alpaca.trading.requests import (  # type: ignore
            MarketOrderRequest,
            StopLossRequest,
            TakeProfitRequest,
        )

        side = OrderSide.BUY if trade_plan.direction == "long" else OrderSide.SELL
        order_data = MarketOrderRequest(
            symbol=trade_plan.symbol,
            qty=trade_plan.quantity,
            side=side,
            # GTC, not DAY: a DAY bracket cancels its stop and target legs at the
            # close, which would leave a multi-day position with no protection.
            time_in_force=TimeInForce.GTC,
            order_class=OrderClass.BRACKET,
            take_profit=TakeProfitRequest(limit_price=trade_plan.take_profit),
            stop_loss=StopLossRequest(stop_price=trade_plan.stop_loss),
            # The broker rejects a repeated client_order_id, so a retried or
            # duplicated submission for the same bar cannot double the position.
            client_order_id=trade_plan.metadata.get("client_order_id") or None,
        )
        response = self.client.submit_order(order_data=order_data)
        return {
            "id": str(response.id),
            "symbol": response.symbol,
            "qty": float(response.qty),
            "status": _plain(response.status),
        }

    def _cancel_open_orders(self, symbol: str) -> None:
        orders = self._open_orders(symbol)
        for order in orders:
            try:
                self.client.cancel_order_by_id(order.id)
            except Exception as exc:  # one leg of a bracket cancels the other
                logger.info("Cancel of order %s for %s did not apply: %s", order.id, symbol, exc)
        if not orders:
            return
        deadline = time.monotonic() + _CANCEL_WAIT_SECONDS
        while time.monotonic() < deadline:
            if not self._open_orders(symbol):
                return
            time.sleep(_CANCEL_POLL_SECONDS)
        logger.warning("Orders for %s were still open %.0fs after cancelling", symbol, _CANCEL_WAIT_SECONDS)

    def close_position(self, symbol: str) -> Dict[str, Any]:
        """Flatten one symbol. Bracket legs hold the shares, so they are cancelled first."""
        if not self.client:
            logger.info("Alpaca disabled. Returning simulated close for %s", symbol)
            return {"id": f"sim-close-{symbol}", "symbol": symbol, "qty": 0.0, "status": "simulated"}

        self._cancel_open_orders(symbol)
        response = self.client.close_position(symbol)
        return {
            "id": str(response.id),
            "symbol": str(response.symbol),
            "qty": float(response.qty or 0.0),
            "status": _plain(response.status),
        }

    def cancel_all_orders(self) -> None:
        if self.client:
            self.client.cancel_orders()

    def close_all_positions(self) -> None:
        if self.client:
            self.client.close_all_positions(cancel_orders=True)
