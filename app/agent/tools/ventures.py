from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional

from pydantic import Field

from app.agent.tools.base import Tool, ToolContext, ToolInput


class NoInput(ToolInput):
    pass


class VentureInput(ToolInput):
    name: str = Field(min_length=2, max_length=80, description="Short stable name; reuse it to update the venture.")
    kind: Optional[Literal["trading", "ecommerce", "content", "services", "digital_product", "affiliate", "other"]] = None
    status: Optional[Literal["idea", "researching", "building", "live", "paused", "dropped"]] = None
    summary: Optional[str] = Field(
        default=None,
        max_length=2000,
        description="What it is, who pays and why, the evidence so far, and the main risk.",
    )
    next_steps: Optional[List[str]] = Field(default=None, description="Replaces the venture's next steps.")


def _upsert(ctx: ToolContext, args: VentureInput) -> Dict[str, Any]:
    return ctx.store.upsert_venture(
        args.name,
        kind=args.kind,
        status=args.status,
        summary=args.summary,
        next_steps=args.next_steps,
    )


def _list(ctx: ToolContext, args: NoInput) -> Dict[str, Any]:
    return {"ventures": ctx.store.list_ventures(), "ledger": ctx.store.ledger_summary()["by_venture"]}


class LedgerInput(ToolInput):
    venture: str = Field(min_length=2, max_length=80)
    type: Literal["revenue", "expense"]
    amount: float = Field(gt=0)
    currency: str = Field(pattern=r"^[A-Za-z]{3}$", description="ISO code, e.g. GBP or USD.")
    note: str = Field(min_length=3, max_length=500, description="What the money was for.")
    source: str = Field(
        min_length=3,
        max_length=200,
        description="Where the figure comes from: a tool result (e.g. 'shopify_list_orders') or 'owner reported'.",
    )


def _record(ctx: ToolContext, args: LedgerInput) -> Dict[str, Any]:
    return ctx.store.add_ledger_entry(
        venture=args.venture,
        entry_type=args.type,
        amount=args.amount,
        currency=args.currency,
        note=args.note,
        source=args.source,
    )


VENTURE_TOOLS: List[Tool] = [
    Tool(
        name="venture_list",
        description=(
            "List every venture with its status, summary and next steps, plus revenue and expenses so "
            "far. This is your memory between tasks: read it at the start of any task about income."
        ),
        input_model=NoInput,
        handler=_list,
    ),
    Tool(
        name="venture_upsert",
        description=(
            "Create or update a venture (an income idea being researched, built or run). Keep it "
            "current as you work: a later task starts with only what is written here and in the workspace."
        ),
        input_model=VentureInput,
        handler=_upsert,
    ),
    Tool(
        name="ledger_record",
        description=(
            "Record money that has actually moved: revenue received or an expense paid. Only record "
            "figures you got from a tool result or from the owner, never estimates or projections."
        ),
        input_model=LedgerInput,
        handler=_record,
    ),
]
