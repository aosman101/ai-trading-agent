from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional

from pydantic import Field

from app.agent.tools.base import Tool, ToolContext, ToolInput


class OwnerActionInput(ToolInput):
    title: str = Field(min_length=5, max_length=120, description="The ask in one line.")
    details: str = Field(
        min_length=10,
        max_length=3000,
        description="Exact steps, what it costs if anything, and what it unblocks.",
    )


def _request_action(ctx: ToolContext, args: OwnerActionInput) -> Dict[str, Any]:
    item = ctx.store.add_inbox_item(
        kind="action",
        title=args.title,
        detail=args.details,
        task_id=ctx.task_id,
    )
    return {
        "inbox_id": item["id"],
        "status": "waiting for the owner",
        "note": "Carry on with whatever does not depend on this.",
    }


class InboxInput(ToolInput):
    status: Optional[Literal["pending", "executed", "failed", "rejected", "done"]] = Field(
        default=None, description="Filter by status. Omit for the most recent items of every status."
    )
    limit: int = Field(default=20, ge=1, le=50)


def _list_inbox(ctx: ToolContext, args: InboxInput) -> List[Dict[str, Any]]:
    return [
        {
            key: item.get(key)
            for key in ("id", "kind", "status", "title", "tool", "created_at", "decided_at", "note", "result")
        }
        for item in ctx.store.list_inbox(status=args.status, limit=args.limit)
    ]


OWNER_TOOLS: List[Tool] = [
    Tool(
        name="request_owner_action",
        description=(
            "Ask the owner to do something only a person can or should do: open or verify an "
            "account, pay for anything, supply credentials, sign or agree to terms, make a legal or "
            "tax decision, or choose between options that are theirs to choose. It goes to their "
            "inbox. Use this instead of guessing, faking or working around a missing permission."
        ),
        input_model=OwnerActionInput,
        handler=_request_action,
    ),
    Tool(
        name="inbox_list",
        description=(
            "See what you have already asked the owner for and what happened: approved calls with "
            "their results, rejections with the owner's note, and actions the owner has completed. "
            "Check it before asking for something again."
        ),
        input_model=InboxInput,
        handler=_list_inbox,
    ),
]
