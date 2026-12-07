from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Optional

from pydantic import BaseModel, ConfigDict, ValidationError

from app.agent.errors import ToolError
from app.agent.store import AgentStore
from app.config import Settings
from app.utils.logging import get_logger

logger = get_logger(__name__)

# A tool result longer than this is cut, and the cut is stated in the result so
# the model knows to ask for less rather than trusting a partial answer.
MAX_RESULT_CHARS = 20_000


class ToolInput(BaseModel):
    """Base for tool inputs. Unknown fields are rejected rather than ignored."""

    model_config = ConfigDict(extra="forbid")


class AgentResources:
    """Process-wide handles the tools share, each built on first use.

    The trading orchestrator loads the model stack, so nothing here is created
    until a tool actually needs it.
    """

    def __init__(
        self,
        settings: Settings,
        orchestrator: Any = None,
        repository: Any = None,
        broker: Any = None,
    ) -> None:
        self.settings = settings
        self._orchestrator = orchestrator
        self._repository: Any = repository
        self._broker: Any = broker
        self._shopify: Any = None
        self._market_data: Any = None

    @property
    def repository(self) -> Any:
        if self._orchestrator is not None:
            return self._orchestrator.repository
        if self._repository is None:
            from app.db.supabase_client import TradeRepository

            self._repository = TradeRepository()
        return self._repository

    @property
    def broker(self) -> Any:
        if self._orchestrator is not None:
            return self._orchestrator.broker
        if self._broker is None:
            from app.execution.alpaca_broker import AlpacaBroker

            self._broker = AlpacaBroker()
        return self._broker

    @property
    def market_data(self) -> Any:
        if self._orchestrator is not None:
            return self._orchestrator.market_data
        if self._market_data is None:
            from app.data.market_data import MarketDataService

            self._market_data = MarketDataService()
        return self._market_data

    @property
    def shopify(self) -> Any:
        if self._shopify is None:
            from app.agent.shopify_client import ShopifyClient

            self._shopify = ShopifyClient(self.settings)
        return self._shopify

    def orchestrator(self) -> Any:
        if self._orchestrator is None:
            from app.orchestrator import TradingOrchestrator

            self._orchestrator = TradingOrchestrator()
        return self._orchestrator


@dataclass
class ToolContext:
    settings: Settings
    store: AgentStore
    resources: AgentResources
    task_id: Optional[str] = None
    # True only while running a call the owner approved from the inbox.
    approved: bool = False


Gate = Callable[[ToolContext, Any], Optional[str]]


@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    input_model: type[ToolInput]
    handler: Callable[[ToolContext, Any], Any]
    # Returns why the owner must approve this particular call, or None to run it.
    gate: Optional[Gate] = None
    # One line for the inbox describing what the call would do.
    describe: Optional[Callable[[Any], str]] = None

    def definition(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "description": self.description,
            "input_schema": _compact_schema(self.input_model.model_json_schema()),
            # Requests are streamed; this lets a long file body arrive as it is
            # written. The input is validated in run_tool before anything runs.
            "eager_input_streaming": True,
        }


def _compact_schema(schema: Any) -> Any:
    """Drop pydantic's auto-generated titles: they cost tokens and say nothing."""
    if isinstance(schema, dict):
        return {
            key: _compact_schema(value)
            for key, value in schema.items()
            if not (key == "title" and isinstance(value, str))
        }
    if isinstance(schema, list):
        return [_compact_schema(item) for item in schema]
    return schema


def always(reason: str) -> Gate:
    """Gate for calls that are public, move real money or are hard to undo."""
    return lambda ctx, args: reason


def strict_only(reason: str) -> Gate:
    """Gate for drafts and other easily undone changes: asked for only in strict mode."""
    return lambda ctx, args: reason if ctx.settings.agent_approval_mode == "strict" else None


@dataclass
class ToolOutcome:
    status: str  # ok | error | queued
    content: str
    inbox_id: Optional[str] = None
    summary: str = field(default="")

    @property
    def is_error(self) -> bool:
        return self.status == "error"


def render_result(result: Any) -> str:
    text = result if isinstance(result, str) else json.dumps(result, default=str, ensure_ascii=False)
    if len(text) > MAX_RESULT_CHARS:
        omitted = len(text) - MAX_RESULT_CHARS
        text = (
            text[:MAX_RESULT_CHARS]
            + f"\n[Result cut: {omitted} more characters not shown. Ask for a narrower slice.]"
        )
    return text


def validate_input(tool: Tool, raw_input: Any) -> Any:
    try:
        return tool.input_model.model_validate(raw_input if raw_input is not None else {})
    except ValidationError as exc:
        problems = "; ".join(
            f"{'.'.join(str(part) for part in error['loc']) or 'input'}: {error['msg']}"
            for error in exc.errors()
        )
        raise ToolError(f"Invalid input for {tool.name}: {problems}") from exc


def run_tool(tool: Tool, ctx: ToolContext, raw_input: Any) -> ToolOutcome:
    """Validate, gate and run one tool call. Never raises."""
    try:
        args = validate_input(tool, raw_input)
    except ToolError as exc:
        return ToolOutcome(status="error", content=str(exc), summary="invalid input")

    summary = tool.describe(args) if tool.describe else tool.name

    if not ctx.approved and tool.gate is not None:
        try:
            reason = tool.gate(ctx, args)
        except Exception as exc:  # a gate that cannot decide must not wave the call through
            logger.warning("Gate for %s failed; asking the owner: %s", tool.name, exc)
            reason = f"Could not check whether this is safe to run unasked ({exc})."
        if reason and tool.name not in ctx.settings.agent_auto_approved_tools:
            item = ctx.store.add_inbox_item(
                kind="approval",
                title=summary,
                detail=reason,
                task_id=ctx.task_id,
                tool=tool.name,
                tool_input=args.model_dump(mode="json"),
            )
            return ToolOutcome(
                status="queued",
                inbox_id=item["id"],
                summary=summary,
                content=(
                    f"NOT EXECUTED. This needs the owner's approval ({reason}) and is waiting in "
                    f"their inbox as {item['id']}. Do not repeat the call. Carry on with whatever "
                    "does not depend on it, and say in your final report that it is waiting."
                ),
            )

    try:
        result = tool.handler(ctx, args)
    except ToolError as exc:
        return ToolOutcome(status="error", content=str(exc), summary=summary)
    except Exception as exc:
        logger.exception("Tool %s failed", tool.name)
        return ToolOutcome(status="error", content=f"{type(exc).__name__}: {exc}", summary=summary)
    return ToolOutcome(status="ok", content=render_result(result), summary=summary)
