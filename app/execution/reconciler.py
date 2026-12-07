"""Bring the trade log in line with what actually happened at the broker.

The orchestrator records an order the moment it is submitted. This module
follows up: was it filled and at what price, is the position still open, and
when it closed, which leg closed it and for how much. Without that the log
only shows intentions and there is no realised profit and loss per trade.

Trade lifecycle, stored in the ``status`` column::

    accepted / new / pending_new      submitted, not yet filled
    open                              entry filled, position live
    closed                            exit filled (stop, target or agent exit)
    canceled / rejected / expired     never filled
    not_found                         the broker has no record of the order

Exit orders the agent sends itself are separate rows that move from
``exit_submitted`` to ``exit_filled``. Fill details and results live under the
row's ``payload`` (``fill``, ``exit``, ``realized_pnl``, ``realized_return``,
``r_multiple``), so no database migration is needed.
"""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Dict, Iterable, Mapping

from app.utils.logging import get_logger
from app.utils.time import utc_now_iso

logger = get_logger(__name__)

_NEVER_FILLED = frozenset({"canceled", "cancelled", "rejected", "expired"})
_FINISHED = _NEVER_FILLED | frozenset({"closed", "not_found", "simulated", "exit_filled"})
_WORKING_LEG = frozenset({"new", "accepted", "held", "pending_new", "partially_filled", "pending_replace", "replaced"})
_STOP_ORDER_TYPES = frozenset({"stop", "stop_limit", "trailing_stop"})
_MAX_LOOKUPS_PER_RUN = 60


def normalise_order_status(status: Any) -> str:
    """'OrderStatus.ACCEPTED' (how older rows were stored) and 'accepted' both become 'accepted'."""
    return str(status or "").strip().lower().rsplit(".", 1)[-1]


def _is_exit_row(row: Mapping[str, Any]) -> bool:
    payload = row.get("payload") or {}
    return payload.get("action") == "exit" or normalise_order_status(row.get("status")).startswith("exit_")


def _parse_time(value: Any) -> datetime | None:
    if not value:
        return None
    try:
        parsed = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    except ValueError:
        return None
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc)


def _trade_result(
    direction: str,
    entry_price: float | None,
    exit_price: float | None,
    quantity: float,
    planned_risk: float | None,
) -> Dict[str, float | None]:
    if not entry_price or exit_price is None or quantity <= 0:
        return {"realized_pnl": None, "realized_return": None, "r_multiple": None}
    sign = -1.0 if direction == "short" else 1.0
    pnl = (exit_price - entry_price) * quantity * sign
    return {
        "realized_pnl": round(pnl, 2),
        "realized_return": round(((exit_price / entry_price) - 1.0) * sign, 6),
        "r_multiple": round(pnl / planned_risk, 3) if planned_risk and planned_risk > 0 else None,
    }


class TradeReconciler:
    def __init__(self, repository, broker) -> None:
        self.repository = repository
        self.broker = broker

    def _save(self, row: Mapping[str, Any], status: str, payload: Dict[str, Any] | None = None) -> Dict[str, Any]:
        updates: Dict[str, Any] = {"status": status}
        if payload is not None:
            updates["payload"] = payload
        self.repository.update_trade(str(row["broker_order_id"]), updates)
        return {**row, **updates}

    def reconcile(self, open_positions: Mapping[str, float]) -> list[Dict[str, Any]]:
        """Update unfinished trade rows. Returns the rows that changed."""
        rows = [
            row
            for row in self.repository.recent_trades(limit=500)
            if row.get("broker_order_id")
            and not str(row["broker_order_id"]).startswith("sim-")
            and normalise_order_status(row.get("status")) not in _FINISHED
        ]
        rows.sort(key=lambda row: str(row.get("created_at", "")))
        rows = rows[-_MAX_LOOKUPS_PER_RUN:]

        changed: list[Dict[str, Any]] = []
        exit_fills: dict[str, Dict[str, Any]] = {}

        # Exits first: an entry whose bracket was cancelled so the agent could
        # close it needs the exit's fill price to compute its result.
        for row in (item for item in rows if _is_exit_row(item)):
            updated = self._reconcile_exit(row, exit_fills)
            if updated:
                changed.append(updated)
        for row in (item for item in rows if not _is_exit_row(item)):
            updated = self._reconcile_entry(row, exit_fills, open_positions)
            if updated:
                changed.append(updated)
        return changed

    def _lookup(self, row: Mapping[str, Any]) -> tuple[bool, Dict[str, Any] | None]:
        """Returns (reachable, order). A transport error leaves the row for the next run."""
        try:
            return True, self.broker.get_order(str(row["broker_order_id"]))
        except Exception as exc:
            logger.warning("Could not look up order %s: %s", row.get("broker_order_id"), exc)
            return False, None

    def _reconcile_exit(self, row: Mapping[str, Any], exit_fills: dict[str, Dict[str, Any]]) -> Dict[str, Any] | None:
        reachable, order = self._lookup(row)
        if not reachable:
            return None
        if order is None:
            return self._save(row, "not_found")
        status = order["status"]
        payload = dict(row.get("payload") or {})
        if status == "filled" and order.get("filled_avg_price"):
            fill = {
                "price": order["filled_avg_price"],
                "quantity": order.get("filled_qty") or 0.0,
                "filled_at": order.get("filled_at"),
            }
            payload["fill"] = fill
            exit_fills[str(row.get("symbol", "")).upper()] = fill
            return self._save(row, "exit_filled", payload)
        if status in _NEVER_FILLED:
            return self._save(row, f"exit_{status}", payload)
        return None

    def _reconcile_entry(
        self,
        row: Mapping[str, Any],
        exit_fills: Mapping[str, Dict[str, Any]],
        open_positions: Mapping[str, float],
    ) -> Dict[str, Any] | None:
        reachable, order = self._lookup(row)
        if not reachable:
            return None
        if order is None:
            return self._save(row, "not_found")

        current_status = normalise_order_status(row.get("status"))
        broker_status = order["status"]
        filled_quantity = float(order.get("filled_qty") or 0.0)
        symbol = str(row.get("symbol", "")).upper()
        direction = str(row.get("direction", "long"))

        if filled_quantity <= 0:
            if broker_status in _NEVER_FILLED or broker_status != current_status:
                return self._save(row, broker_status)
            return None

        entry_price = order.get("filled_avg_price")
        payload = dict(row.get("payload") or {})
        payload["fill"] = {
            "price": entry_price,
            "quantity": filled_quantity,
            "filled_at": order.get("filled_at"),
        }

        exit_info: Dict[str, Any] | None = None
        legs = order.get("legs") or []
        for leg in legs:
            if leg.get("status") == "filled" and leg.get("filled_avg_price"):
                exit_info = {
                    "price": leg["filled_avg_price"],
                    "quantity": leg.get("filled_qty") or filled_quantity,
                    "filled_at": leg.get("filled_at"),
                    "reason": "stop_loss" if leg.get("type") in _STOP_ORDER_TYPES else "take_profit",
                }
                break

        agent_exit = exit_fills.get(symbol)
        if exit_info is None and agent_exit is not None:
            entered_at = _parse_time(order.get("filled_at"))
            exited_at = _parse_time(agent_exit.get("filled_at"))
            if entered_at is None or exited_at is None or exited_at >= entered_at:
                exit_info = {**agent_exit, "quantity": filled_quantity, "reason": "opposing_signal"}

        legs_working = any(leg.get("status") in _WORKING_LEG for leg in legs)
        if exit_info is None and not legs_working and float(open_positions.get(symbol, 0.0)) == 0.0:
            # Flat with no bracket left and no exit of ours: closed by hand or by
            # another system. The exit price is unknown, so no result is recorded.
            exit_info = {"price": None, "quantity": filled_quantity, "filled_at": None, "reason": "closed_outside_agent"}

        if exit_info is None:
            if current_status == "open" and (row.get("payload") or {}).get("fill") == payload["fill"]:
                return None
            return self._save(row, "open", payload)

        result = _trade_result(
            direction=direction,
            entry_price=entry_price,
            exit_price=exit_info.get("price"),
            quantity=float(exit_info.get("quantity") or filled_quantity),
            planned_risk=float(row.get("risk_amount") or 0.0) or None,
        )
        payload["exit"] = exit_info
        payload.update(result)
        updated = self._save(row, "closed", payload)
        self.repository.log_learning_event(
            {
                "created_at": utc_now_iso(),
                "event_type": "trade_closed",
                "message": (
                    f"{symbol} {direction} closed by {exit_info['reason']}"
                    + (f": P&L {result['realized_pnl']:+,.2f}" if result["realized_pnl"] is not None else "")
                ),
                "payload": {
                    "symbol": symbol,
                    "broker_order_id": row.get("broker_order_id"),
                    "entry_price": entry_price,
                    "exit": exit_info,
                    **result,
                },
            }
        )
        return updated


def summarize_closed_trades(trades: Iterable[Mapping[str, Any]]) -> Dict[str, Any]:
    """Realised results across reconciled trades."""
    open_count = 0
    results: list[float] = []
    r_multiples: list[float] = []
    by_reason: dict[str, Dict[str, float]] = {}
    for row in trades:
        status = normalise_order_status(row.get("status"))
        if status == "open":
            open_count += 1
        if status != "closed":
            continue
        payload = row.get("payload") or {}
        pnl = payload.get("realized_pnl")
        reason = str((payload.get("exit") or {}).get("reason") or "unknown")
        bucket = by_reason.setdefault(reason, {"trades": 0, "realized_pnl": 0.0})
        bucket["trades"] += 1
        if pnl is None:
            continue
        results.append(float(pnl))
        bucket["realized_pnl"] = round(bucket["realized_pnl"] + float(pnl), 2)
        if payload.get("r_multiple") is not None:
            r_multiples.append(float(payload["r_multiple"]))

    wins = [value for value in results if value > 0]
    losses = [value for value in results if value < 0]
    gross_loss = abs(sum(losses))
    return {
        "open_trades": open_count,
        "closed_trades": len(results),
        "wins": len(wins),
        "losses": len(losses),
        "win_rate": round(len(wins) / len(results), 4) if results else None,
        "realized_pnl": round(sum(results), 2),
        "average_pnl": round(sum(results) / len(results), 2) if results else None,
        "average_win": round(sum(wins) / len(wins), 2) if wins else None,
        "average_loss": round(sum(losses) / len(losses), 2) if losses else None,
        "profit_factor": round(sum(wins) / gross_loss, 3) if gross_loss > 0 else None,
        "average_r_multiple": round(sum(r_multiples) / len(r_multiples), 3) if r_multiples else None,
        "by_exit_reason": by_reason,
    }
