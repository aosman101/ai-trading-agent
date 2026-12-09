"""Work that was cut off by a restart or crash is found and reported, not left "running" forever."""
from __future__ import annotations

import threading
import time
from datetime import datetime, timedelta
from typing import Any, Dict, List

import pytest

from app.agent.approvals import decide
from app.agent.store import EXECUTING, FAILED, PENDING, AgentStore
from app.agent.tools.base import Tool, ToolContext, always
from app.config import Settings
from tests.test_agent import EchoInput, make_agent, make_settings, response, text_block, tool_block


@pytest.fixture
def settings(tmp_path) -> Settings:
    return make_settings(tmp_path)


@pytest.fixture
def store(settings) -> AgentStore:
    return AgentStore(settings)


def minutes_after(timestamp: str, minutes: float) -> datetime:
    return datetime.fromisoformat(timestamp) + timedelta(minutes=minutes)


def slow_tool(store: AgentStore, seen: List[Dict[str, Any]], read, gate=None) -> Tool:
    """A tool that takes long enough for several heartbeats, then records what the store shows."""

    def handler(ctx: ToolContext, args: EchoInput) -> Dict[str, Any]:
        time.sleep(0.15)
        seen.append(read())
        return {"echo": args.text}

    return Tool(name="echo", description="Echo text back.", input_model=EchoInput, handler=handler, gate=gate)


# ----------------------------------------------------------------------
# Finding interrupted work
# ----------------------------------------------------------------------


def test_running_task_with_no_recent_heartbeat_is_marked_interrupted(store):
    task = store.create_task("Long job")

    recovered = store.recover_interrupted(now=minutes_after(task["created_at"], 10))

    assert recovered == {"tasks": 1, "inbox": 0}
    saved = store.get_task(task["id"])
    assert saved["status"] == "interrupted"
    assert saved["finished_at"] is not None
    assert "stopped before it finished" in saved["error"]


def test_task_with_a_recent_heartbeat_is_left_running(store):
    task = store.create_task("Long job")
    store.touch_task(task["id"], now=minutes_after(task["created_at"], 9.5))

    recovered = store.recover_interrupted(now=minutes_after(task["created_at"], 10))

    assert recovered == {"tasks": 0, "inbox": 0}
    assert store.get_task(task["id"])["status"] == "running"


def test_finished_tasks_are_never_reclassified(store):
    task = store.create_task("Short job")
    store.update_task(task["id"], status="completed", result="done")

    store.recover_interrupted(now=minutes_after(task["created_at"], 600))

    saved = store.get_task(task["id"])
    assert saved["status"] == "completed" and saved["result"] == "done"


def test_task_saved_before_heartbeats_existed_falls_back_to_its_start_time(store):
    task = store.create_task("Old job")
    store.update_task(task["id"], heartbeat_at=None)

    store.recover_interrupted(now=minutes_after(task["created_at"], 10))

    assert store.get_task(task["id"])["status"] == "interrupted"


def test_a_task_that_turns_out_to_be_alive_goes_back_to_running(store):
    """A laptop that slept mid-task wakes up and carries on: its next heartbeat corrects the record."""
    task = store.create_task("Long job")
    store.recover_interrupted(now=minutes_after(task["created_at"], 10))

    store.touch_task(task["id"])

    saved = store.get_task(task["id"])
    assert saved["status"] == "running"
    assert saved["error"] is None and saved["finished_at"] is None


def test_a_heartbeat_never_reopens_a_finished_task(store):
    task = store.create_task("Short job")
    store.update_task(task["id"], status="failed", error="boom", finished_at="2026-12-08T00:00:00+00:00")

    store.touch_task(task["id"])

    saved = store.get_task(task["id"])
    assert saved["status"] == "failed" and saved["error"] == "boom"


def test_approved_action_cut_off_mid_run_is_failed_with_an_unknown_outcome(store):
    item = store.add_inbox_item(kind="approval", title="Publish", detail="public", tool="echo", tool_input={"text": "x"})
    claimed = store.transition_inbox_item(item["id"], expected=PENDING, status=EXECUTING, decided_at=item["created_at"])

    recovered = store.recover_interrupted(now=minutes_after(claimed["decided_at"], 10))

    assert recovered == {"tasks": 0, "inbox": 1}
    saved = store.get_inbox_item(item["id"])
    assert saved["status"] == FAILED
    assert "outcome is unknown" in saved["result"]


def test_an_approved_action_that_turns_out_to_be_alive_goes_back_to_executing(store):
    item = store.add_inbox_item(kind="approval", title="Publish", detail="public", tool="echo", tool_input={"text": "x"})
    claimed = store.transition_inbox_item(item["id"], expected=PENDING, status=EXECUTING, decided_at=item["created_at"])
    store.recover_interrupted(now=minutes_after(claimed["decided_at"], 10))

    store.touch_inbox_item(item["id"])

    saved = store.get_inbox_item(item["id"])
    assert saved["status"] == EXECUTING and saved["result"] is None


def test_a_heartbeat_never_reopens_an_action_that_failed_by_itself(store):
    item = store.add_inbox_item(kind="approval", title="Publish", detail="public", tool="echo", tool_input={"text": "x"})
    store.transition_inbox_item(item["id"], expected=PENDING, status=FAILED, result="Shopify said no")

    store.touch_inbox_item(item["id"])

    saved = store.get_inbox_item(item["id"])
    assert saved["status"] == FAILED and saved["result"] == "Shopify said no"


def test_pending_inbox_items_wait_for_the_owner_however_long_it_takes(store):
    item = store.add_inbox_item(kind="action", title="Open the store", detail="steps")

    store.recover_interrupted(now=minutes_after(item["created_at"], 60 * 24 * 30))

    assert store.get_inbox_item(item["id"])["status"] == PENDING


# ----------------------------------------------------------------------
# Heartbeats while work is under way
# ----------------------------------------------------------------------


def test_a_task_keeps_its_heartbeat_fresh_for_as_long_as_it_runs(settings, store):
    store.heartbeat_seconds = 0.02
    seen: List[Dict[str, Any]] = []
    agent, _ = make_agent(
        settings,
        store,
        [response([tool_block("echo", {"text": "a"})], stop_reason="tool_use"), response([text_block("Done.")])],
        [slow_tool(store, seen, read=lambda: store.list_tasks()[0])],
    )

    task = agent.run("Slow job")

    assert task["status"] == "completed"
    during = seen[0]
    assert datetime.fromisoformat(during["heartbeat_at"]) > datetime.fromisoformat(during["created_at"])


def test_an_approved_action_keeps_its_heartbeat_fresh_while_it_runs(settings, store, monkeypatch):
    store.heartbeat_seconds = 0.02
    seen: List[Dict[str, Any]] = []
    item = store.add_inbox_item(kind="approval", title="Echo", detail="public", tool="echo", tool_input={"text": "go"})
    tool = slow_tool(store, seen, read=lambda: store.get_inbox_item(item["id"]), gate=always("public"))
    monkeypatch.setattr("app.agent.approvals.tools_by_name", lambda: {"echo": tool})

    decided = decide(item["id"], "approve", settings=settings, store=store)

    assert decided["status"] == "executed"
    during = seen[0]
    assert during["status"] == EXECUTING
    assert datetime.fromisoformat(during["heartbeat_at"]) > datetime.fromisoformat(during["decided_at"])


def test_starting_a_task_first_clears_up_work_an_earlier_process_left_behind(settings, store):
    orphan = store.create_task("Cut off earlier")
    store.update_task(orphan["id"], heartbeat_at="2026-01-01T00:00:00+00:00")
    agent, _ = make_agent(settings, store, [response([text_block("Done.")])], [])

    agent.run("New job")

    assert store.get_task(orphan["id"])["status"] == "interrupted"


def test_keep_alive_stops_beating_when_the_work_ends(store):
    store.heartbeat_seconds = 0.02
    task = store.create_task("Short job")
    with store.task_keep_alive(task["id"]):
        time.sleep(0.08)
    store.update_task(task["id"], status="completed")
    after = store.get_task(task["id"])["heartbeat_at"]

    time.sleep(0.08)

    assert store.get_task(task["id"])["heartbeat_at"] == after
    assert not [thread for thread in threading.enumerate() if thread.name.startswith("agent-heartbeat")]


# ----------------------------------------------------------------------
# Windows: the same cross-process lock, through msvcrt
# ----------------------------------------------------------------------


class _FakeMsvcrt:
    LK_LOCK = 1
    LK_UNLCK = 0

    def __init__(self, busy_attempts: int = 0) -> None:
        self.calls: list[tuple[int, int]] = []
        self.busy_attempts = busy_attempts

    def locking(self, fileno: int, mode: int, nbytes: int) -> None:
        self.calls.append((mode, nbytes))
        if mode == self.LK_LOCK and self.busy_attempts:
            self.busy_attempts -= 1
            # What Windows raises after ten seconds of trying a held lock.
            raise OSError(36, "Resource deadlock avoided")


def test_on_windows_every_change_is_made_under_an_msvcrt_lock(tmp_path, monkeypatch):
    import app.agent.store as store_module

    fake = _FakeMsvcrt()
    monkeypatch.setattr(store_module, "fcntl", None)
    monkeypatch.setattr(store_module, "msvcrt", fake)
    store = AgentStore(Settings(data_dir=str(tmp_path)))

    task = store.create_task("Runs on Windows")

    assert store.get_task(task["id"])["goal"] == "Runs on Windows"
    assert fake.calls == [(fake.LK_LOCK, 1), (fake.LK_UNLCK, 1)]


def test_on_windows_a_held_lock_is_waited_for_not_skipped(tmp_path, monkeypatch):
    import app.agent.store as store_module

    fake = _FakeMsvcrt(busy_attempts=2)
    monkeypatch.setattr(store_module, "fcntl", None)
    monkeypatch.setattr(store_module, "msvcrt", fake)
    store = AgentStore(Settings(data_dir=str(tmp_path)))

    store.create_task("Waits its turn")

    assert [mode for mode, _ in fake.calls] == [fake.LK_LOCK, fake.LK_LOCK, fake.LK_LOCK, fake.LK_UNLCK]


def test_a_momentary_sharing_clash_on_replace_is_retried(tmp_path, monkeypatch):
    import app.agent.store as store_module

    real_replace = store_module.os.replace
    clashes = {"left": 2}

    def flaky_replace(source, target):
        if clashes["left"]:
            clashes["left"] -= 1
            raise PermissionError(13, "The process cannot access the file")
        real_replace(source, target)

    monkeypatch.setattr(store_module.os, "replace", flaky_replace)
    monkeypatch.setattr(store_module, "_SHARING_RETRY_SECONDS", 0)
    store = AgentStore(Settings(data_dir=str(tmp_path)))

    task = store.create_task("Saved despite a clash")

    assert clashes["left"] == 0
    assert store.get_task(task["id"])["goal"] == "Saved despite a clash"
