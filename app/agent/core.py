from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional

from app.agent.errors import AgentConfigError
from app.agent.prompt import SYSTEM_PROMPT
from app.agent.store import PENDING, AgentStore
from app.agent.tools import all_tools
from app.agent.tools.base import AgentResources, Tool, ToolContext, ToolOutcome, run_tool
from app.config import Settings, get_settings
from app.utils.logging import get_logger
from app.utils.time import utc_now, utc_now_iso

logger = get_logger(__name__)

EventHandler = Callable[[Dict[str, Any]], None]

_FALLBACK_BETA = "server-side-fallback-2026-07-01"
# Models whose safety classifiers can decline a request and that accept the
# server-side fallback parameter.
_FALLBACK_MODEL_PREFIXES = ("claude-opus-5", "claude-fable-5", "claude-sonnet-5-5")
_MAX_TOKENS_CEILING = 128_000
_MAX_PAUSED_TURNS = 8
_MAX_UNPARSEABLE_TURNS = 2
_WEB_TOOL_MAX_USES = 10
_USAGE_FIELDS = (
    "input_tokens",
    "output_tokens",
    "cache_read_input_tokens",
    "cache_creation_input_tokens",
)
_NO_CREDENTIALS = "No Anthropic credentials found. Run `ant auth login`, or set ANTHROPIC_API_KEY in .env."
_WRAP_UP_NOTE = (
    "This task is at its turn limit. Do not call any more tools. Update nothing further; write "
    "your final report now, including what is unfinished."
)


def build_client(settings: Settings) -> Any:
    try:
        import anthropic
    except ImportError as exc:
        raise AgentConfigError(
            "The general agent needs the Anthropic SDK: pip install -r requirements.txt"
        ) from exc
    key = settings.anthropic_api_key.strip()
    try:
        return anthropic.Anthropic(api_key=key) if key else anthropic.Anthropic()
    except Exception as exc:
        raise AgentConfigError(_NO_CREDENTIALS) from exc


class GeneralAgent:
    """Runs one task to completion: Claude decides, the tools act, the owner approves what matters."""

    def __init__(
        self,
        settings: Settings | None = None,
        store: AgentStore | None = None,
        client: Any = None,
        tools: List[Tool] | None = None,
        orchestrator: Any = None,
        resources: AgentResources | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.store = store or AgentStore(self.settings)
        self.resources = resources or AgentResources(self.settings, orchestrator=orchestrator)
        self._client = client
        self.tools = tools if tools is not None else all_tools()
        self._tools_by_name = {tool.name: tool for tool in self.tools}
        self._tool_definitions = self._build_tool_definitions()

    # ------------------------------------------------------------------
    # Request construction
    # ------------------------------------------------------------------

    @property
    def client(self) -> Any:
        if self._client is None:
            self._client = build_client(self.settings)
        return self._client

    def _build_tool_definitions(self) -> List[Dict[str, Any]]:
        definitions = [tool.definition() for tool in self.tools]
        if self.settings.agent_web_tools:
            definitions.append(
                {"type": "web_search_20260318", "name": "web_search", "max_uses": _WEB_TOOL_MAX_USES}
            )
            definitions.append(
                {"type": "web_fetch_20260318", "name": "web_fetch", "max_uses": _WEB_TOOL_MAX_USES}
            )
        return definitions

    def _opening_message(self, goal: str) -> str:
        settings = self.settings
        broker = "connected" if (settings.alpaca_api_key and settings.alpaca_secret_key) else "not connected (orders are simulated)"
        shopify = "connected" if settings.shopify_configured else "not connected"
        pending = len(self.store.list_inbox(status=PENDING, limit=500))
        return (
            f"Task from the owner:\n{goal}\n\n"
            "Where things stand:\n"
            f"- Date: {utc_now().date().isoformat()}\n"
            f"- Trading: {settings.trading_mode} mode, broker {broker}, universe {', '.join(settings.symbols)}\n"
            f"- Shopify store: {shopify}\n"
            f"- Web research: {'available' if settings.agent_web_tools else 'switched off'}\n"
            f"- Approval mode: {settings.agent_approval_mode}\n"
            f"- Items already waiting in the owner's inbox: {pending}"
        )

    def _request(self, messages: List[Dict[str, Any]], max_tokens: int, container: str | None) -> Any:
        settings = self.settings
        params: Dict[str, Any] = {
            "model": settings.agent_model,
            "max_tokens": max_tokens,
            # One breakpoint on the frozen prefix (tools + system); the top-level
            # setting below moves a second one along the growing conversation.
            "system": [{"type": "text", "text": SYSTEM_PROMPT, "cache_control": {"type": "ephemeral"}}],
            "cache_control": {"type": "ephemeral"},
            "tools": self._tool_definitions,
            "messages": messages,
            "output_config": {"effort": settings.agent_effort},
        }
        if settings.agent_refusal_fallback and settings.agent_model.startswith(_FALLBACK_MODEL_PREFIXES):
            params["betas"] = [_FALLBACK_BETA]
            params["fallbacks"] = "default"
        if container:
            params["container"] = container
        # Streamed so a long turn cannot hit an HTTP timeout; only the finished
        # message is used.
        with self.client.beta.messages.stream(**params) as stream:
            return stream.get_final_message()

    # ------------------------------------------------------------------
    # The loop
    # ------------------------------------------------------------------

    def run(self, goal: str, source: str = "cli", on_event: Optional[EventHandler] = None) -> Dict[str, Any]:
        """Run one task and return its stored record. Does not raise for model or tool failures."""
        goal = goal.strip()
        if not goal:
            raise ValueError("The task needs a goal.")
        task = self.store.create_task(goal, source=source)
        return self.run_task(task["id"], on_event=on_event)

    def run_task(self, task_id: str, on_event: Optional[EventHandler] = None) -> Dict[str, Any]:
        """Run a task that has already been created (the API creates it first to return its id)."""
        task = self.store.get_task(task_id)
        if task is None:
            raise ValueError(f"No task {task_id}.")
        # Anything an earlier process left half done is closed first, so the
        # model's opening view of the inbox is true.
        self.store.recover_interrupted()
        ctx = ToolContext(settings=self.settings, store=self.store, resources=self.resources, task_id=task_id)
        usage: Dict[str, int] = {field: 0 for field in _USAGE_FIELDS}
        # The heartbeat ends before the final status is written, so a late
        # beat can never land on a finished task.
        with self.store.task_keep_alive(task_id):
            try:
                outcome = self._loop(task["goal"], ctx, usage, on_event or (lambda event: None))
            except AgentConfigError as exc:
                outcome = {"status": "failed", "error": str(exc)}
            except Exception as exc:
                message = _describe_api_error(exc)
                # A known API failure is fully described by its message; only an
                # unexpected one needs the stack trace in the log.
                logger.error("Agent task %s failed: %s", task_id, message, exc_info=message.startswith(type(exc).__name__))
                outcome = {"status": "failed", "error": message}
        updated = self.store.update_task(task_id, finished_at=utc_now_iso(), usage=usage, **outcome)
        return updated or {**task, **outcome, "usage": usage}

    def _loop(
        self,
        goal: str,
        ctx: ToolContext,
        usage: Dict[str, int],
        emit: EventHandler,
    ) -> Dict[str, Any]:
        messages: List[Dict[str, Any]] = [{"role": "user", "content": self._opening_message(goal)}]
        max_tokens = self.settings.agent_max_tokens
        max_turns = max(1, self.settings.agent_max_turns)
        container: str | None = None
        paused_turns = 0
        unparseable_turns = 0
        last_text = ""

        for turn in range(max_turns):
            try:
                response = self._request(messages, max_tokens, container)
            except ValueError as exc:
                # The SDK could not parse a streamed tool input. Nothing was
                # appended, so the same request can simply be sent again.
                unparseable_turns += 1
                if unparseable_turns > _MAX_UNPARSEABLE_TURNS:
                    return {"status": "failed", "error": f"The model kept producing unreadable tool input: {exc}"}
                continue

            for field in _USAGE_FIELDS:
                usage[field] += int(getattr(response.usage, field, 0) or 0)
            response_container = getattr(response, "container", None)
            if response_container is not None and getattr(response_container, "id", None):
                container = response_container.id

            text = "\n".join(block.text for block in response.content if block.type == "text").strip()
            last_text = text or last_text
            stop_reason = response.stop_reason

            # Check these two before touching any tool call: a refusal or a
            # cut-off turn can leave a tool input half written.
            if stop_reason == "refusal":
                details = getattr(response, "stop_details", None)
                explanation = getattr(details, "explanation", None) or "The model declined this request."
                return {"status": "refused", "result": text or None, "error": explanation}
            if stop_reason == "max_tokens":
                if max_tokens >= _MAX_TOKENS_CEILING:
                    return {"status": "failed", "result": text or None, "error": "A reply exceeded the largest output size."}
                max_tokens = min(max_tokens * 2, _MAX_TOKENS_CEILING)
                continue

            if stop_reason == "pause_turn":
                # A server-side tool (web search) is still working. Send the
                # turn back unchanged and the server carries on.
                paused_turns += 1
                if paused_turns > _MAX_PAUSED_TURNS:
                    return {"status": "failed", "result": text or None, "error": "Web research kept pausing without finishing."}
                messages.append({"role": "assistant", "content": response.content})
                continue

            tool_calls = [block for block in response.content if block.type == "tool_use"]
            if not tool_calls:
                return {"status": "completed", "result": text, "error": None}

            if text:
                emit({"type": "text", "text": text})
            messages.append({"role": "assistant", "content": response.content})
            results: List[Dict[str, Any]] = []
            for call in tool_calls:
                outcome = self._execute(ctx, call.name, call.input)
                emit({"type": "tool", "name": call.name, "status": outcome.status, "summary": outcome.summary})
                result: Dict[str, Any] = {"type": "tool_result", "tool_use_id": call.id, "content": outcome.content}
                if outcome.is_error:
                    result["is_error"] = True
                results.append(result)
            if turn == max_turns - 2:
                results.append({"type": "text", "text": _WRAP_UP_NOTE})
            # Every result goes back in one message, in the order the calls were made.
            messages.append({"role": "user", "content": results})

        return {
            "status": "stopped",
            "result": last_text or None,
            "error": f"Stopped at the {max_turns}-turn limit (AGENT_MAX_TURNS) before finishing.",
        }

    def _execute(self, ctx: ToolContext, name: str, raw_input: Any) -> ToolOutcome:
        tool = self._tools_by_name.get(name)
        if tool is None:
            outcome = ToolOutcome(status="error", content=f"There is no tool named {name}.", summary=name)
        else:
            outcome = run_tool(tool, ctx, raw_input)
        step: Dict[str, Any] = {"tool": name, "status": outcome.status, "summary": outcome.summary}
        if outcome.inbox_id:
            step["inbox_id"] = outcome.inbox_id
        if outcome.is_error:
            step["error"] = outcome.content[:300]
        try:
            self.store.append_task_step(ctx.task_id or "", step)
        except Exception as exc:  # the activity log must never break the task
            logger.warning("Could not record task step: %s", exc)
        return outcome


def _describe_api_error(exc: Exception) -> str:
    """Turn an SDK exception into one line the owner can act on."""
    if isinstance(exc, TypeError) and "authentication method" in str(exc):
        # The SDK only looks for credentials when the first request is sent.
        return _NO_CREDENTIALS
    try:
        import anthropic
    except ImportError:
        return f"{type(exc).__name__}: {exc}"
    if isinstance(exc, anthropic.AuthenticationError):
        return "Anthropic rejected the credentials. Run `ant auth login` or check ANTHROPIC_API_KEY."
    if isinstance(exc, anthropic.PermissionDeniedError):
        return f"The Anthropic account is not allowed to do this: {exc.message}"
    if isinstance(exc, anthropic.NotFoundError):
        return f"Anthropic does not know this model or endpoint; check AGENT_MODEL: {exc.message}"
    if isinstance(exc, anthropic.RateLimitError):
        return "Anthropic rate limit reached even after retries. Try again in a few minutes."
    if isinstance(exc, anthropic.BadRequestError):
        return f"Anthropic rejected the request: {exc.message}"
    if isinstance(exc, anthropic.APIStatusError):
        return f"Anthropic returned an error (HTTP {exc.status_code}): {exc.message}"
    if isinstance(exc, anthropic.APIConnectionError):
        return "Could not reach Anthropic. Check the internet connection."
    return f"{type(exc).__name__}: {exc}"
