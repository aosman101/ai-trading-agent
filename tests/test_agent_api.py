"""The general agent's HTTP endpoints. The model is never called: task execution is stubbed."""
from __future__ import annotations

import pytest

fastapi = pytest.importorskip("fastapi")

from fastapi.testclient import TestClient  # noqa: E402

import app.api.server as server  # noqa: E402
from app.agent.store import AgentStore  # noqa: E402
from app.config import Settings  # noqa: E402

client = TestClient(server.app)
AUTH = {"Authorization": "Bearer secret-token"}


@pytest.fixture(autouse=True)
def isolated_agent(monkeypatch, tmp_path):
    store = AgentStore(Settings(data_dir=str(tmp_path)))
    started: list[str] = []
    monkeypatch.setattr(server, "agent_store", store)
    monkeypatch.setattr(server, "_run_agent_task", started.append)
    monkeypatch.setattr(server.settings, "api_bearer_token", "secret-token")
    return store, started


def test_task_is_created_and_handed_to_the_background_runner(isolated_agent):
    store, started = isolated_agent

    response = client.post("/api/agent/tasks", json={"goal": "Research three product ideas"}, headers=AUTH)

    assert response.status_code == 202
    task = response.json()
    assert task["status"] == "running" and task["source"] == "api"
    assert store.get_task(task["id"])["goal"] == "Research three product ideas"
    assert client.get(f"/api/agent/tasks/{task['id']}", headers=AUTH).json()["id"] == task["id"]
    assert client.get("/api/agent/tasks", headers=AUTH).json()[0]["id"] == task["id"]
    # The stubbed runner is started on a thread; give it a moment.
    for _ in range(50):
        if started:
            break
        import time

        time.sleep(0.01)
    assert started == [task["id"]]


def test_agent_endpoints_require_the_bearer_token(isolated_agent):
    assert client.post("/api/agent/tasks", json={"goal": "Do something"}).status_code == 401
    assert client.get("/api/agent/inbox").status_code == 401
    assert client.get("/api/agent/ventures").status_code == 401


def test_without_a_configured_token_the_agent_is_read_only(isolated_agent, monkeypatch):
    store, started = isolated_agent
    item = store.add_inbox_item(kind="action", title="Open the store", detail="steps")
    monkeypatch.setattr(server.settings, "api_bearer_token", "")

    assert client.get("/api/agent/inbox").status_code == 200
    assert client.post("/api/agent/tasks", json={"goal": "Do something"}).status_code == 403
    assert client.post(f"/api/agent/inbox/{item['id']}", json={"decision": "done"}).status_code == 403
    assert started == []
    assert store.get_inbox_item(item["id"])["status"] == "pending"


def test_inbox_lists_pending_by_default_and_decisions_apply(isolated_agent):
    store, _ = isolated_agent
    action = store.add_inbox_item(kind="action", title="Open the store", detail="steps")
    other = store.add_inbox_item(kind="action", title="Buy the domain", detail="steps")

    assert {item["id"] for item in client.get("/api/agent/inbox", headers=AUTH).json()} == {action["id"], other["id"]}

    done = client.post(f"/api/agent/inbox/{action['id']}", json={"decision": "done", "note": "Opened"}, headers=AUTH)
    assert done.status_code == 200 and done.json()["status"] == "done"
    assert [item["id"] for item in client.get("/api/agent/inbox", headers=AUTH).json()] == [other["id"]]
    assert len(client.get("/api/agent/inbox?status=all", headers=AUTH).json()) == 2

    again = client.post(f"/api/agent/inbox/{action['id']}", json={"decision": "reject"}, headers=AUTH)
    assert again.status_code == 409
    wrong_kind = client.post(f"/api/agent/inbox/{other['id']}", json={"decision": "approve"}, headers=AUTH)
    assert wrong_kind.status_code == 409
    assert client.post(f"/api/agent/inbox/{other['id']}", json={"decision": "maybe"}, headers=AUTH).status_code == 422


def test_unknown_task_is_a_404(isolated_agent):
    assert client.get("/api/agent/tasks/task_missing", headers=AUTH).status_code == 404


def test_ventures_endpoint_returns_ventures_and_ledger(isolated_agent):
    store, _ = isolated_agent
    store.upsert_venture("Mug shop", kind="ecommerce")
    store.add_ledger_entry(venture="Mug shop", entry_type="revenue", amount=24.0, currency="GBP", note="sale", source="test")

    payload = client.get("/api/agent/ventures", headers=AUTH).json()

    assert payload["ventures"][0]["name"] == "Mug shop"
    assert payload["ledger"][0]["net"] == 24.0


# ----------------------------------------------------------------------
# Interrupted work
# ----------------------------------------------------------------------

LONG_AGO = "2026-01-01T00:00:00+00:00"


def test_task_list_reports_a_task_whose_process_died_as_interrupted(isolated_agent):
    store, _ = isolated_agent
    task = store.create_task("Cut off by a restart")
    store.update_task(task["id"], heartbeat_at=LONG_AGO)

    listed = client.get("/api/agent/tasks", headers=AUTH).json()

    assert listed[0]["status"] == "interrupted"
    assert client.get(f"/api/agent/tasks/{task['id']}", headers=AUTH).json()["status"] == "interrupted"


def test_inbox_reports_an_approved_action_cut_off_mid_run_as_failed(isolated_agent):
    store, _ = isolated_agent
    item = store.add_inbox_item(kind="approval", title="Publish", detail="public", tool="echo", tool_input={"text": "x"})
    store.transition_inbox_item(item["id"], expected="pending", status="executing", decided_at=LONG_AGO)

    listed = client.get("/api/agent/inbox?status=all", headers=AUTH).json()

    assert listed[0]["status"] == "failed"
    assert "outcome is unknown" in listed[0]["result"]


def test_a_task_waiting_its_turn_stays_alive_until_it_runs(isolated_agent, monkeypatch):
    """Tasks run one at a time; one queued behind a long task must not be written off as dead."""
    import threading
    import time
    from datetime import datetime

    store, _ = isolated_agent
    store.heartbeat_seconds = 0.02
    ran: list[str] = []

    class FakeAgent:
        def __init__(self, **kwargs):
            pass

        def run_task(self, task_id):
            ran.append(task_id)

    monkeypatch.undo()  # put the real _run_agent_task back, then re-apply what it needs
    monkeypatch.setattr(server, "agent_store", store)
    monkeypatch.setattr(server, "GeneralAgent", FakeAgent)
    task = store.create_task("Queued behind another task")

    server._agent_task_lock.acquire()
    try:
        runner = threading.Thread(target=server._run_agent_task, args=(task["id"],))
        runner.start()
        time.sleep(0.15)
        waiting = store.get_task(task["id"])
        assert ran == []
        assert datetime.fromisoformat(waiting["heartbeat_at"]) > datetime.fromisoformat(waiting["created_at"])
    finally:
        server._agent_task_lock.release()
    runner.join(timeout=5)

    assert ran == [task["id"]]
