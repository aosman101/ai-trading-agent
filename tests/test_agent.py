"""General agent: store, tool gating, the model loop and the approval flow.

The model is replaced by a scripted fake client, so nothing here calls the
Anthropic API or spends money.
"""
from __future__ import annotations

from types import SimpleNamespace
from typing import Any, Dict, List

import pytest
from pydantic import Field

from app.agent.approvals import decide
from app.agent.core import GeneralAgent
from app.agent.errors import InboxError, ToolError
from app.agent.prompt import SYSTEM_PROMPT
from app.agent.store import AgentStore
from app.agent.tools import all_tools, tools_by_name
from app.agent.tools.base import (
    MAX_RESULT_CHARS,
    AgentResources,
    Tool,
    ToolContext,
    ToolInput,
    always,
    run_tool,
    strict_only,
)
from app.config import Settings


# ----------------------------------------------------------------------
# Fixtures and fakes
# ----------------------------------------------------------------------


def make_settings(tmp_path, **overrides: Any) -> Settings:
    values: Dict[str, Any] = {
        "data_dir": str(tmp_path / "data"),
        "agent_workspace_dir": str(tmp_path / "workspace"),
        "agent_web_tools": False,
    }
    values.update(overrides)
    return Settings(**values)


@pytest.fixture
def settings(tmp_path) -> Settings:
    return make_settings(tmp_path)


@pytest.fixture
def store(settings) -> AgentStore:
    return AgentStore(settings)


def make_ctx(settings: Settings, store: AgentStore, **kwargs: Any) -> ToolContext:
    resources = kwargs.pop("resources", None) or AgentResources(settings)
    return ToolContext(settings=settings, store=store, resources=resources, task_id="task_test", **kwargs)


class EchoInput(ToolInput):
    text: str = Field(min_length=1)


def echo_tool(calls: List[str], gate=None, name: str = "echo") -> Tool:
    def handler(ctx: ToolContext, args: EchoInput) -> Dict[str, Any]:
        calls.append(args.text)
        return {"echo": args.text}

    return Tool(
        name=name,
        description="Echo text back.",
        input_model=EchoInput,
        handler=handler,
        gate=gate,
        describe=lambda args: f"Echo {args.text}",
    )


def text_block(text: str) -> SimpleNamespace:
    return SimpleNamespace(type="text", text=text)


def tool_block(name: str, tool_input: Dict[str, Any], block_id: str = "toolu_1") -> SimpleNamespace:
    return SimpleNamespace(type="tool_use", name=name, input=tool_input, id=block_id)


def response(content: List[Any], stop_reason: str = "end_turn", **extra: Any) -> SimpleNamespace:
    usage = SimpleNamespace(
        input_tokens=100, output_tokens=20, cache_read_input_tokens=50, cache_creation_input_tokens=0
    )
    return SimpleNamespace(content=content, stop_reason=stop_reason, usage=usage, container=None, **extra)


class FakeClient:
    """Stands in for anthropic.Anthropic: replays scripted responses and records each request."""

    def __init__(self, responses: List[Any]) -> None:
        self._responses = list(responses)
        self.requests: List[Dict[str, Any]] = []
        self.beta = SimpleNamespace(messages=SimpleNamespace(stream=self._stream))

    def _stream(self, **params: Any) -> "FakeClient._Stream":
        # Snapshot the messages: the agent appends to the same list afterwards.
        self.requests.append({**params, "messages": list(params["messages"])})
        if not self._responses:
            raise AssertionError("The agent made more requests than the test scripted")
        return self._Stream(self._responses.pop(0))

    class _Stream:
        def __init__(self, item: Any) -> None:
            self._item = item

        def __enter__(self) -> "FakeClient._Stream":
            if isinstance(self._item, Exception):
                raise self._item
            return self

        def __exit__(self, *exc_info: Any) -> bool:
            return False

        def get_final_message(self) -> Any:
            return self._item


def make_agent(settings: Settings, store: AgentStore, responses: List[Any], tools: List[Tool]) -> tuple[GeneralAgent, FakeClient]:
    client = FakeClient(responses)
    return GeneralAgent(settings=settings, store=store, client=client, tools=tools), client


# ----------------------------------------------------------------------
# Store
# ----------------------------------------------------------------------


def test_task_round_trip_and_steps(store):
    task = store.create_task("Find a product idea")
    store.append_task_step(task["id"], {"tool": "echo", "status": "ok"})
    store.update_task(task["id"], status="completed", result="done")

    saved = store.get_task(task["id"])
    assert saved["status"] == "completed"
    assert saved["steps"][0]["tool"] == "echo"
    assert store.list_tasks()[0]["id"] == task["id"]


def test_inbox_transition_only_happens_once(store):
    item = store.add_inbox_item(kind="approval", title="Publish", detail="public", tool="echo", tool_input={"text": "x"})

    first = store.transition_inbox_item(item["id"], expected="pending", status="executing")
    second = store.transition_inbox_item(item["id"], expected="pending", status="executing")

    assert first["status"] == "executing"
    assert second is None


def test_venture_upsert_updates_by_name_and_keeps_unset_fields(store):
    store.upsert_venture("Mug shop", kind="ecommerce", summary="Printed mugs")
    updated = store.upsert_venture("mug shop", status="building", summary=None)

    assert len(store.list_ventures()) == 1
    assert updated["status"] == "building"
    assert updated["summary"] == "Printed mugs"


def test_ledger_summary_never_mixes_currencies(store):
    for entry_type, amount, currency in (("revenue", 100.0, "GBP"), ("expense", 30.0, "GBP"), ("revenue", 50.0, "USD")):
        store.add_ledger_entry(
            venture="Mug shop", entry_type=entry_type, amount=amount, currency=currency, note="n/a", source="test"
        )

    rows = {row["currency"]: row for row in store.ledger_summary()["by_venture"]}
    assert rows["GBP"] == {"venture": "Mug shop", "currency": "GBP", "revenue": 100.0, "expense": 30.0, "net": 70.0}
    assert rows["USD"]["net"] == 50.0


# ----------------------------------------------------------------------
# Tool gating
# ----------------------------------------------------------------------


def test_ungated_tool_runs(settings, store):
    calls: List[str] = []
    outcome = run_tool(echo_tool(calls), make_ctx(settings, store), {"text": "hi"})

    assert outcome.status == "ok"
    assert calls == ["hi"]
    assert store.list_inbox() == []


def test_invalid_input_is_an_error_and_never_reaches_the_handler(settings, store):
    calls: List[str] = []
    outcome = run_tool(echo_tool(calls), make_ctx(settings, store), {"text": "", "extra": 1})

    assert outcome.status == "error"
    assert "Invalid input" in outcome.content
    assert calls == []


def test_gated_tool_is_parked_in_the_inbox_not_run(settings, store):
    calls: List[str] = []
    outcome = run_tool(echo_tool(calls, gate=always("public")), make_ctx(settings, store), {"text": "launch"})

    assert outcome.status == "queued"
    assert "NOT EXECUTED" in outcome.content
    assert calls == []
    item = store.get_inbox_item(outcome.inbox_id)
    assert item["kind"] == "approval"
    assert item["tool_input"] == {"text": "launch"}
    assert item["task_id"] == "task_test"


def test_pre_approved_tool_skips_the_inbox(tmp_path):
    settings = make_settings(tmp_path, agent_auto_approve="echo, other")
    store = AgentStore(settings)
    calls: List[str] = []

    outcome = run_tool(echo_tool(calls, gate=always("public")), make_ctx(settings, store), {"text": "go"})

    assert outcome.status == "ok"
    assert calls == ["go"]


def test_strict_only_gate_follows_the_approval_mode(tmp_path):
    gate = strict_only("strict")
    standard = make_settings(tmp_path)
    strict = make_settings(tmp_path, agent_approval_mode="strict")

    assert gate(make_ctx(standard, AgentStore(standard)), None) is None
    assert gate(make_ctx(strict, AgentStore(strict)), None) == "strict"


def test_gate_that_fails_asks_the_owner_instead_of_running(settings, store):
    calls: List[str] = []

    def broken_gate(ctx: ToolContext, args: Any) -> str | None:
        raise RuntimeError("lookup failed")

    outcome = run_tool(echo_tool(calls, gate=broken_gate), make_ctx(settings, store), {"text": "x"})

    assert outcome.status == "queued"
    assert calls == []


def test_handler_failures_come_back_as_errors(settings, store):
    def boom(ctx: ToolContext, args: EchoInput) -> None:
        raise ToolError("store is closed")

    tool = Tool(name="boom", description="", input_model=EchoInput, handler=boom)
    outcome = run_tool(tool, make_ctx(settings, store), {"text": "x"})

    assert outcome.is_error
    assert outcome.content == "store is closed"


def test_long_results_are_cut_and_say_so(settings, store):
    tool = Tool(name="big", description="", input_model=EchoInput, handler=lambda ctx, args: "x" * (MAX_RESULT_CHARS + 500))
    outcome = run_tool(tool, make_ctx(settings, store), {"text": "x"})

    assert len(outcome.content) < MAX_RESULT_CHARS + 200
    assert "500 more characters not shown" in outcome.content


def test_tool_definitions_are_unique_stable_and_described():
    first = [tool.definition() for tool in all_tools()]
    second = [tool.definition() for tool in all_tools()]

    assert first == second
    names = [definition["name"] for definition in first]
    assert len(names) == len(set(names))
    for definition in first:
        assert len(definition["description"]) > 40
        assert definition["input_schema"]["type"] == "object"
        assert definition["input_schema"]["additionalProperties"] is False


# ----------------------------------------------------------------------
# The model loop
# ----------------------------------------------------------------------


def test_agent_runs_tools_then_reports(settings, store):
    calls: List[str] = []
    agent, client = make_agent(
        settings,
        store,
        [
            response(
                [text_block("Checking."), tool_block("echo", {"text": "a"}, "toolu_a"), tool_block("echo", {"text": "b"}, "toolu_b")],
                stop_reason="tool_use",
            ),
            response([text_block("All done.")]),
        ],
        [echo_tool(calls)],
    )
    events: List[Dict[str, Any]] = []

    task = agent.run("Say a then b", on_event=events.append)

    assert task["status"] == "completed"
    assert task["result"] == "All done."
    assert calls == ["a", "b"]
    assert task["usage"]["input_tokens"] == 200
    assert [step["tool"] for step in store.get_task(task["id"])["steps"]] == ["echo", "echo"]
    assert [event["type"] for event in events] == ["text", "tool", "tool"]

    # Both results go back in a single user message, matched to their calls.
    followup = client.requests[1]["messages"]
    assert [message["role"] for message in followup] == ["user", "assistant", "user"]
    results = followup[2]["content"]
    assert [block["tool_use_id"] for block in results] == ["toolu_a", "toolu_b"]
    assert all("is_error" not in block for block in results)


def test_request_shape_is_cache_friendly(settings, store):
    agent, client = make_agent(settings, store, [response([text_block("ok")])], [echo_tool([])])

    agent.run("Anything")

    request = client.requests[0]
    assert request["model"] == "claude-opus-5-5"
    assert request["system"] == [{"type": "text", "text": SYSTEM_PROMPT, "cache_control": {"type": "ephemeral"}}]
    assert request["cache_control"] == {"type": "ephemeral"}
    assert request["output_config"] == {"effort": "high"}
    assert request["fallbacks"] == "default"
    assert request["betas"] == ["server-side-fallback-2026-07-01"]
    assert "thinking" not in request and "tool_choice" not in request
    # Volatile facts live in the first user message, not in the cached prefix.
    opening = request["messages"][0]["content"]
    assert "Anything" in opening and "Date:" in opening
    assert "Date:" not in SYSTEM_PROMPT


def test_web_tools_are_added_only_when_enabled(tmp_path):
    off = make_settings(tmp_path)
    on = make_settings(tmp_path, agent_web_tools=True)

    names_off = [d["name"] for d in GeneralAgent(settings=off, store=AgentStore(off), client=object(), tools=[])._tool_definitions]
    definitions_on = GeneralAgent(settings=on, store=AgentStore(on), client=object(), tools=[])._tool_definitions

    assert names_off == []
    assert [d["type"] for d in definitions_on] == ["web_search_20260318", "web_fetch_20260318"]


def test_fallback_is_not_sent_for_models_that_do_not_take_it(tmp_path):
    settings = make_settings(tmp_path, agent_model="claude-haiku-5-5")
    store = AgentStore(settings)
    agent, client = make_agent(settings, store, [response([text_block("ok")])], [])

    agent.run("Anything")

    assert "fallbacks" not in client.requests[0]
    assert "betas" not in client.requests[0]


def test_gated_call_is_reported_to_the_model_and_left_for_the_owner(settings, store):
    calls: List[str] = []
    agent, client = make_agent(
        settings,
        store,
        [
            response([tool_block("echo", {"text": "publish"})], stop_reason="tool_use"),
            response([text_block("Waiting on you.")]),
        ],
        [echo_tool(calls, gate=always("public"))],
    )

    task = agent.run("Publish it")

    assert calls == []
    result_block = client.requests[1]["messages"][2]["content"][0]
    assert "NOT EXECUTED" in result_block["content"]
    pending = store.list_inbox(status="pending")
    assert len(pending) == 1 and pending[0]["task_id"] == task["id"]
    assert store.get_task(task["id"])["steps"][0]["inbox_id"] == pending[0]["id"]


def test_unknown_tool_and_tool_errors_are_flagged(settings, store):
    agent, client = make_agent(
        settings,
        store,
        [
            response([tool_block("nope", {}, "toolu_x"), tool_block("echo", {}, "toolu_y")], stop_reason="tool_use"),
            response([text_block("Recovered.")]),
        ],
        [echo_tool([])],
    )

    task = agent.run("Try things")

    results = client.requests[1]["messages"][2]["content"]
    assert task["status"] == "completed"
    assert results[0]["is_error"] is True and "no tool named nope" in results[0]["content"]
    assert results[1]["is_error"] is True and "Invalid input" in results[1]["content"]


def test_refusal_stops_without_running_tools(settings, store):
    calls: List[str] = []
    refusal = response(
        [tool_block("echo", {"text": "x"})],
        stop_reason="refusal",
        stop_details=SimpleNamespace(category=None, explanation="Declined."),
    )
    agent, client = make_agent(settings, store, [refusal], [echo_tool(calls)])

    task = agent.run("Something")

    assert task["status"] == "refused"
    assert task["error"] == "Declined."
    assert calls == []
    assert len(client.requests) == 1


def test_cut_off_reply_is_retried_with_more_room_and_its_tools_never_run(settings, store):
    calls: List[str] = []
    agent, client = make_agent(
        settings,
        store,
        [
            response([tool_block("echo", {"text": "half"})], stop_reason="max_tokens"),
            response([text_block("Finished.")]),
        ],
        [echo_tool(calls)],
    )

    task = agent.run("Write a lot")

    assert task["status"] == "completed"
    assert calls == []
    assert client.requests[0]["max_tokens"] == 32_000
    assert client.requests[1]["max_tokens"] == 64_000
    # The cut-off turn is not kept in the conversation.
    assert len(client.requests[1]["messages"]) == 1


def test_paused_turn_is_sent_back_unchanged(settings, store):
    paused_content = [SimpleNamespace(type="server_tool_use", id="srv_1", name="web_search", input={})]
    agent, client = make_agent(
        settings,
        store,
        [response(paused_content, stop_reason="pause_turn"), response([text_block("Found it.")])],
        [],
    )

    task = agent.run("Research")

    assert task["status"] == "completed"
    resumed = client.requests[1]["messages"]
    assert [message["role"] for message in resumed] == ["user", "assistant"]
    assert resumed[1]["content"] is paused_content


def test_container_id_is_carried_into_later_requests(settings, store):
    first = response([tool_block("echo", {"text": "a"})], stop_reason="tool_use")
    first.container = SimpleNamespace(id="container_1")
    agent, client = make_agent(settings, store, [first, response([text_block("ok")])], [echo_tool([])])

    agent.run("Use the web")

    assert "container" not in client.requests[0]
    assert client.requests[1]["container"] == "container_1"


def test_turn_limit_warns_then_stops(tmp_path):
    settings = make_settings(tmp_path, agent_max_turns=3)
    store = AgentStore(settings)
    looping = [response([text_block(f"step {n}"), tool_block("echo", {"text": "again"}, f"toolu_{n}")], stop_reason="tool_use") for n in range(3)]
    agent, client = make_agent(settings, store, looping, [echo_tool([])])

    task = agent.run("Never finish")

    assert task["status"] == "stopped"
    assert "3-turn limit" in task["error"]
    assert task["result"] == "step 2"
    assert len(client.requests) == 3
    # The request before the last carries the wrap-up note after the tool results.
    last_user_blocks = client.requests[2]["messages"][-1]["content"]
    assert last_user_blocks[0]["type"] == "tool_result"
    assert last_user_blocks[-1]["type"] == "text" and "turn limit" in last_user_blocks[-1]["text"]


def test_api_failure_marks_the_task_failed_instead_of_raising(settings, store):
    agent, _ = make_agent(settings, store, [RuntimeError("network down")], [])

    task = agent.run("Anything")

    assert task["status"] == "failed"
    assert "network down" in task["error"]
    assert task["finished_at"] is not None


def test_missing_credentials_are_explained_in_plain_words(settings, store):
    sdk_error = TypeError('"Could not resolve authentication method. Expected one of api_key, auth_token..."')
    agent, _ = make_agent(settings, store, [sdk_error], [])

    task = agent.run("Anything")

    assert task["status"] == "failed"
    assert "ant auth login" in task["error"] and "ANTHROPIC_API_KEY" in task["error"]


def test_empty_goal_is_rejected(settings, store):
    agent, _ = make_agent(settings, store, [], [])
    with pytest.raises(ValueError):
        agent.run("   ")


# ----------------------------------------------------------------------
# Approvals
# ----------------------------------------------------------------------


@pytest.fixture
def patched_echo(monkeypatch):
    """Make a gated 'echo' tool the one approvals look up by name."""
    calls: List[str] = []
    tool = echo_tool(calls, gate=always("public"))
    monkeypatch.setattr("app.agent.approvals.tools_by_name", lambda: {"echo": tool})
    return calls


def test_approve_runs_the_parked_call_exactly_once(settings, store, patched_echo):
    item = store.add_inbox_item(kind="approval", title="Echo", detail="public", tool="echo", tool_input={"text": "go"})

    decided = decide(item["id"], "approve", "fine", settings=settings, store=store)

    assert decided["status"] == "executed"
    assert decided["note"] == "fine"
    assert '"echo": "go"' in decided["result"]
    assert patched_echo == ["go"]
    with pytest.raises(InboxError, match="already executed"):
        decide(item["id"], "approve", settings=settings, store=store)
    assert patched_echo == ["go"]
    # Approving ran the tool directly: it did not park a second request.
    assert len(store.list_inbox()) == 1


def test_approved_call_that_fails_is_recorded_as_failed(settings, store, patched_echo):
    item = store.add_inbox_item(kind="approval", title="Echo", detail="public", tool="echo", tool_input={"text": ""})

    decided = decide(item["id"], "approve", settings=settings, store=store)

    assert decided["status"] == "failed"
    assert "Invalid input" in decided["result"]


def test_reject_never_runs_the_call(settings, store, patched_echo):
    item = store.add_inbox_item(kind="approval", title="Echo", detail="public", tool="echo", tool_input={"text": "go"})

    decided = decide(item["id"], "reject", "not yet", settings=settings, store=store)

    assert decided["status"] == "rejected"
    assert patched_echo == []


def test_decisions_must_match_the_item_kind(settings, store, patched_echo):
    approval = store.add_inbox_item(kind="approval", title="Echo", detail="x", tool="echo", tool_input={"text": "go"})
    action = store.add_inbox_item(kind="action", title="Open a Shopify account", detail="steps")

    with pytest.raises(InboxError):
        decide(approval["id"], "done", settings=settings, store=store)
    with pytest.raises(InboxError):
        decide(action["id"], "approve", settings=settings, store=store)
    with pytest.raises(InboxError):
        decide("req_missing", "reject", settings=settings, store=store)
    with pytest.raises(InboxError):
        decide(action["id"], "maybe", settings=settings, store=store)

    assert decide(action["id"], "done", "opened", settings=settings, store=store)["status"] == "done"
    assert patched_echo == []


# ----------------------------------------------------------------------
# Owner, venture and workspace tools
# ----------------------------------------------------------------------


def test_request_owner_action_lands_in_the_inbox(settings, store):
    tool = tools_by_name()["request_owner_action"]
    outcome = run_tool(
        tool,
        make_ctx(settings, store),
        {"title": "Create the Shopify store", "details": "Sign up at shopify.com and pick the Basic plan."},
    )

    assert outcome.status == "ok"
    items = store.list_inbox(status="pending")
    assert items[0]["kind"] == "action"
    listed = run_tool(tools_by_name()["inbox_list"], make_ctx(settings, store), {})
    assert "Create the Shopify store" in listed.content


def test_ledger_tool_rejects_non_positive_amounts(settings, store):
    outcome = run_tool(
        tools_by_name()["ledger_record"],
        make_ctx(settings, store),
        {"venture": "Mug shop", "type": "revenue", "amount": 0, "currency": "GBP", "note": "sale", "source": "owner reported"},
    )

    assert outcome.is_error
    assert store.ledger_entries() == []


def test_workspace_write_read_list(settings, store):
    ctx = make_ctx(settings, store)
    tools = tools_by_name()

    written = run_tool(tools["workspace_write"], ctx, {"path": "store/plan.md", "content": "0123456789"})
    read = run_tool(tools["workspace_read"], ctx, {"path": "store/plan.md", "offset": 4, "max_chars": 3})
    listed = run_tool(tools["workspace_list"], ctx, {})

    assert written.status == "ok"
    assert '"content": "456"' in read.content and '"next_offset": 7' in read.content
    assert "store/plan.md" in listed.content


@pytest.mark.parametrize("path", ["../outside.txt", "a/../../b.txt", "store/../../../etc/x.txt"])
def test_workspace_refuses_paths_outside_it(settings, store, tmp_path, path):
    outcome = run_tool(tools_by_name()["workspace_write"], make_ctx(settings, store), {"path": path, "content": "x"})

    assert outcome.is_error
    assert "inside the agent workspace" in outcome.content
    assert list(tmp_path.rglob("*.txt")) == []


def test_workspace_treats_a_leading_slash_as_workspace_relative(settings, store, tmp_path):
    outcome = run_tool(tools_by_name()["workspace_write"], make_ctx(settings, store), {"path": "/notes.txt", "content": "x"})

    assert outcome.status == "ok"
    assert (tmp_path / "workspace" / "notes.txt").read_text() == "x"
