from __future__ import annotations

from typing import Any, Dict

from app.agent.errors import InboxError
from app.agent.store import DONE, EXECUTED, EXECUTING, FAILED, PENDING, REJECTED, AgentStore
from app.agent.tools import tools_by_name
from app.agent.tools.base import AgentResources, ToolContext, run_tool
from app.config import Settings
from app.utils.logging import get_logger
from app.utils.time import utc_now_iso

logger = get_logger(__name__)

DECISIONS = ("approve", "reject", "done")


def decide(
    item_id: str,
    decision: str,
    note: str | None = None,
    *,
    settings: Settings,
    store: AgentStore,
    resources: AgentResources | None = None,
) -> Dict[str, Any]:
    """Apply the owner's decision to one inbox item and return the updated item.

    approve  runs the parked tool call exactly as it was requested, once.
    reject   closes an approval or an action without doing anything.
    done     marks an action the owner has carried out themselves.
    """
    if decision not in DECISIONS:
        raise InboxError(f"Unknown decision {decision!r}; use one of {', '.join(DECISIONS)}.")
    item = store.get_inbox_item(item_id)
    if item is None:
        raise InboxError(f"No inbox item {item_id}.")
    if item["status"] != PENDING:
        raise InboxError(f"{item_id} is already {item['status']}.")

    if decision == "reject":
        return _transition(store, item_id, REJECTED, note=note)

    if decision == "done":
        if item["kind"] != "action":
            raise InboxError(f"{item_id} is a tool call waiting for approval; approve or reject it.")
        return _transition(store, item_id, DONE, note=note)

    if item["kind"] != "approval":
        raise InboxError(f"{item_id} is something for you to do; mark it done or reject it.")
    tool = tools_by_name().get(str(item.get("tool")))
    if tool is None:
        raise InboxError(f"{item_id} refers to a tool that no longer exists: {item.get('tool')}.")

    # Claim the item before running anything, so two approvals of the same
    # item (two browser tabs, a double click) cannot both execute it.
    claimed = store.transition_inbox_item(item_id, expected=PENDING, status=EXECUTING, decided_at=utc_now_iso(), note=note)
    if claimed is None:
        raise InboxError(f"{item_id} was decided by someone else a moment ago.")

    ctx = ToolContext(
        settings=settings,
        store=store,
        resources=resources or AgentResources(settings),
        task_id=item.get("task_id"),
        approved=True,
    )
    with store.inbox_keep_alive(item_id):
        outcome = run_tool(tool, ctx, item.get("tool_input") or {})
    final_status = FAILED if outcome.is_error else EXECUTED
    logger.info("Inbox item %s (%s) %s", item_id, tool.name, final_status)
    updated = store.transition_inbox_item(item_id, expected=EXECUTING, status=final_status, result=outcome.content)
    return updated or {**claimed, "status": final_status, "result": outcome.content}


def _transition(store: AgentStore, item_id: str, status: str, note: str | None) -> Dict[str, Any]:
    updated = store.transition_inbox_item(
        item_id, expected=PENDING, status=status, decided_at=utc_now_iso(), note=note
    )
    if updated is None:
        raise InboxError(f"{item_id} was decided by someone else a moment ago.")
    return updated
