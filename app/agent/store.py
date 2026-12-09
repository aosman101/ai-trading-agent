from __future__ import annotations

import json
import os
import secrets
import threading
import time
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, ContextManager, Dict, Iterator, List, TypeVar

# The API, the worker and the command line are separate processes sharing
# these files, so changes are serialised with an OS file lock: flock on Linux
# and macOS, msvcrt on Windows.
try:
    import fcntl
except ImportError:  # pragma: no cover - Windows
    fcntl = None  # type: ignore[assignment]
try:
    import msvcrt
except ImportError:  # pragma: no cover - Linux and macOS
    msvcrt = None  # type: ignore[assignment]

from app.config import Settings, get_settings
from app.utils.logging import get_logger
from app.utils.time import utc_now, utc_now_iso

logger = get_logger(__name__)

T = TypeVar("T")

# Inbox item lifecycle. "approval" items hold a tool call waiting for a yes or
# no; "action" items are things only the owner can do.
PENDING = "pending"
EXECUTING = "executing"
EXECUTED = "executed"
FAILED = "failed"
REJECTED = "rejected"
DONE = "done"

# Task statuses. "interrupted" is set here, not by the agent: it means the
# process running the task went away (a restart, a crash) before it finished.
RUNNING = "running"
INTERRUPTED = "interrupted"

_MAX_TASKS_KEPT = 200

# Windows will not replace or open a file another process is replacing or
# reading at that instant; such clashes last milliseconds, so wait them out.
_SHARING_RETRIES = 20
_SHARING_RETRY_SECONDS = 0.05

# Work in progress refreshes a heartbeat. With no heartbeat for this long the
# process doing the work is taken to be gone: six beats missed in a row.
STALE_AFTER_SECONDS = 180.0
_TASK_INTERRUPTED = (
    "The process running this task stopped before it finished (a restart or a crash). The steps "
    "above are what it had done by then. Start the task again to carry on."
)
_ACTION_INTERRUPTED = (
    "The process stopped while this approved action was running, so its outcome is unknown. "
    "Check whether it took effect before asking for it again."
)


def _parse_timestamp(value: Any) -> datetime | None:
    try:
        parsed = datetime.fromisoformat(str(value))
    except (TypeError, ValueError):
        return None
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc)


def _new_id(prefix: str) -> str:
    return f"{prefix}_{secrets.token_hex(4)}"


def _lock(handle: Any) -> None:
    if fcntl is not None:
        fcntl.flock(handle, fcntl.LOCK_EX)
    elif msvcrt is not None:
        handle.seek(0)
        while True:
            try:
                # Locks the first byte; LK_LOCK itself retries for about ten
                # seconds before giving up, so keep waiting as flock would.
                msvcrt.locking(handle.fileno(), msvcrt.LK_LOCK, 1)
                return
            except OSError:
                logger.info("Waiting for another process to finish with %s", handle.name)


def _unlock(handle: Any) -> None:
    if fcntl is not None:
        fcntl.flock(handle, fcntl.LOCK_UN)
    elif msvcrt is not None:
        handle.seek(0)
        msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)


def _patiently(action: Callable[[], T]) -> T:
    """Run a file operation, retrying briefly on Windows sharing clashes."""
    for attempt in range(_SHARING_RETRIES):
        try:
            return action()
        except PermissionError:
            if attempt == _SHARING_RETRIES - 1:
                raise
            time.sleep(_SHARING_RETRY_SECONDS)
    raise AssertionError("unreachable")  # pragma: no cover


class AgentStore:
    """Tasks, the owner inbox, ventures and the income ledger, kept as local JSON.

    The API, the worker and the command line all read and write these files,
    so every change happens under a file lock and is written atomically.
    """

    # Seconds between heartbeats while a task or an approved action runs.
    heartbeat_seconds: float = 30.0

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self.base_path = Path(self.settings.data_dir) / "agent"
        self.base_path.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # File plumbing
    # ------------------------------------------------------------------

    @contextmanager
    def _locked(self, name: str) -> Iterator[None]:
        lock_path = self.base_path / f".{name}.lock"
        with lock_path.open("a", encoding="utf-8") as handle:
            _lock(handle)
            try:
                yield
            finally:
                _unlock(handle)

    def _read(self, name: str) -> List[Dict[str, Any]]:
        path = self.base_path / f"{name}.json"
        if not path.exists():
            return []

        def load() -> List[Dict[str, Any]]:
            with path.open("r", encoding="utf-8") as handle:
                return json.load(handle)

        return _patiently(load)

    def _write(self, name: str, rows: List[Dict[str, Any]]) -> None:
        path = self.base_path / f"{name}.json"
        temporary = path.with_name(path.name + ".tmp")
        temporary.write_text(json.dumps(rows, default=str, indent=1), encoding="utf-8")
        _patiently(lambda: os.replace(temporary, path))

    def _mutate(self, name: str, change: Callable[[List[Dict[str, Any]]], T]) -> T:
        with self._locked(name):
            rows = self._read(name)
            result = change(rows)
            self._write(name, rows)
            return result

    # ------------------------------------------------------------------
    # Tasks
    # ------------------------------------------------------------------

    def create_task(self, goal: str, source: str = "cli") -> Dict[str, Any]:
        created_at = utc_now_iso()
        task = {
            "id": _new_id("task"),
            "goal": goal,
            "source": source,
            "status": RUNNING,
            "created_at": created_at,
            "heartbeat_at": created_at,
            "finished_at": None,
            "result": None,
            "error": None,
            "steps": [],
            "usage": {},
        }

        def change(rows: List[Dict[str, Any]]) -> None:
            rows.append(task)
            del rows[:-_MAX_TASKS_KEPT]

        self._mutate("tasks", change)
        return dict(task)

    def update_task(self, task_id: str, **fields: Any) -> Dict[str, Any] | None:
        def change(rows: List[Dict[str, Any]]) -> Dict[str, Any] | None:
            for row in rows:
                if row.get("id") == task_id:
                    row.update(fields)
                    return dict(row)
            return None

        return self._mutate("tasks", change)

    def append_task_step(self, task_id: str, step: Dict[str, Any]) -> None:
        def change(rows: List[Dict[str, Any]]) -> None:
            for row in rows:
                if row.get("id") == task_id:
                    row.setdefault("steps", []).append({"at": utc_now_iso(), **step})
                    return

        self._mutate("tasks", change)

    def get_task(self, task_id: str) -> Dict[str, Any] | None:
        return next((row for row in self._read("tasks") if row.get("id") == task_id), None)

    def list_tasks(self, limit: int = 20) -> List[Dict[str, Any]]:
        return list(reversed(self._read("tasks")[-limit:]))

    # ------------------------------------------------------------------
    # Owner inbox
    # ------------------------------------------------------------------

    def add_inbox_item(
        self,
        *,
        kind: str,
        title: str,
        detail: str,
        task_id: str | None = None,
        tool: str | None = None,
        tool_input: Dict[str, Any] | None = None,
    ) -> Dict[str, Any]:
        item = {
            "id": _new_id("req"),
            "kind": kind,
            "status": PENDING,
            "title": title,
            "detail": detail,
            "task_id": task_id,
            "tool": tool,
            "tool_input": tool_input,
            "created_at": utc_now_iso(),
            "decided_at": None,
            "note": None,
            "result": None,
        }
        self._mutate("inbox", lambda rows: rows.append(item))
        return dict(item)

    def get_inbox_item(self, item_id: str) -> Dict[str, Any] | None:
        return next((row for row in self._read("inbox") if row.get("id") == item_id), None)

    def list_inbox(self, status: str | None = None, limit: int = 100) -> List[Dict[str, Any]]:
        rows = self._read("inbox")
        if status:
            rows = [row for row in rows if row.get("status") == status]
        return list(reversed(rows[-limit:]))

    def transition_inbox_item(
        self,
        item_id: str,
        *,
        expected: str,
        status: str,
        **fields: Any,
    ) -> Dict[str, Any] | None:
        """Move an item to ``status`` only if it is still in ``expected``.

        Returns the updated item, or None when the item is missing or has
        already moved on. This is what stops one approval running twice.
        """

        def change(rows: List[Dict[str, Any]]) -> Dict[str, Any] | None:
            for row in rows:
                if row.get("id") == item_id:
                    if row.get("status") != expected:
                        return None
                    row.update({"status": status, **fields})
                    return dict(row)
            return None

        return self._mutate("inbox", change)

    # ------------------------------------------------------------------
    # Heartbeats and interrupted work
    # ------------------------------------------------------------------

    def touch_task(self, task_id: str, now: datetime | None = None) -> None:
        """Record that a running task is still alive."""
        stamp = (now or utc_now()).isoformat()

        def change(rows: List[Dict[str, Any]]) -> None:
            for row in rows:
                if row.get("id") == task_id:
                    if row.get("status") == INTERRUPTED:
                        # It was written off while its process was only asleep
                        # (a laptop lid closed mid-task). It is plainly back.
                        row.update({"status": RUNNING, "error": None, "finished_at": None})
                    if row.get("status") == RUNNING:
                        row["heartbeat_at"] = stamp
                    return

        self._mutate("tasks", change)

    def touch_inbox_item(self, item_id: str, now: datetime | None = None) -> None:
        """Record that an approved action is still running."""
        stamp = (now or utc_now()).isoformat()

        def change(rows: List[Dict[str, Any]]) -> None:
            for row in rows:
                if row.get("id") == item_id:
                    if row.get("status") == FAILED and row.get("result") == _ACTION_INTERRUPTED:
                        row.update({"status": EXECUTING, "result": None})
                    if row.get("status") == EXECUTING:
                        row["heartbeat_at"] = stamp
                    return

        self._mutate("inbox", change)

    @contextmanager
    def _keep_alive(self, touch: Callable[[], None], label: str) -> Iterator[None]:
        stop = threading.Event()

        def beat() -> None:
            while not stop.wait(self.heartbeat_seconds):
                try:
                    touch()
                except Exception as exc:  # a missed beat must never break the work itself
                    logger.warning("Heartbeat for %s failed: %s", label, exc)

        thread = threading.Thread(target=beat, name=f"agent-heartbeat-{label}", daemon=True)
        thread.start()
        try:
            yield
        finally:
            stop.set()
            thread.join(timeout=5.0)

    def task_keep_alive(self, task_id: str) -> ContextManager[None]:
        """Context manager: refresh the task's heartbeat until the block ends."""
        return self._keep_alive(lambda: self.touch_task(task_id), task_id)

    def inbox_keep_alive(self, item_id: str) -> ContextManager[None]:
        """Context manager: refresh an executing inbox item's heartbeat until the block ends."""
        return self._keep_alive(lambda: self.touch_inbox_item(item_id), item_id)

    def recover_interrupted(
        self,
        now: datetime | None = None,
        stale_after_seconds: float = STALE_AFTER_SECONDS,
    ) -> Dict[str, int]:
        """Close work whose process has gone away, and return how many of each were closed.

        A running task becomes "interrupted". An approved action that was mid-run
        becomes "failed" with a note that its outcome is unknown, so nobody
        assumes it happened or approves it twice blind.
        """
        moment = now or utc_now()
        cutoff = moment - timedelta(seconds=stale_after_seconds)

        def stale(row: Dict[str, Any], *fields: str) -> bool:
            last_seen = next((_parse_timestamp(row.get(field)) for field in fields if row.get(field)), None)
            return last_seen is None or last_seen < cutoff

        def stale_task(row: Dict[str, Any]) -> bool:
            return row.get("status") == RUNNING and stale(row, "heartbeat_at", "created_at")

        def stale_action(row: Dict[str, Any]) -> bool:
            return row.get("status") == EXECUTING and stale(row, "heartbeat_at", "decided_at", "created_at")

        def close_tasks(rows: List[Dict[str, Any]]) -> int:
            found = [row for row in rows if stale_task(row)]
            for row in found:
                row.update({"status": INTERRUPTED, "error": _TASK_INTERRUPTED, "finished_at": moment.isoformat()})
            return len(found)

        def close_actions(rows: List[Dict[str, Any]]) -> int:
            found = [row for row in rows if stale_action(row)]
            for row in found:
                row.update({"status": FAILED, "result": _ACTION_INTERRUPTED})
            return len(found)

        # This runs on every dashboard refresh, so look before taking a lock
        # and rewriting a file: almost always there is nothing to do.
        closed = {"tasks": 0, "inbox": 0}
        if any(stale_task(row) for row in self._read("tasks")):
            closed["tasks"] = self._mutate("tasks", close_tasks)
        if any(stale_action(row) for row in self._read("inbox")):
            closed["inbox"] = self._mutate("inbox", close_actions)
        if closed["tasks"] or closed["inbox"]:
            logger.warning(
                "Closed interrupted agent work: %d task(s), %d approved action(s)", closed["tasks"], closed["inbox"]
            )
        return closed

    # ------------------------------------------------------------------
    # Ventures
    # ------------------------------------------------------------------

    def upsert_venture(self, name: str, **fields: Any) -> Dict[str, Any]:
        key = name.strip().lower()
        updates = {field: value for field, value in fields.items() if value is not None}

        def change(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
            for row in rows:
                if str(row.get("name", "")).strip().lower() == key:
                    row.update(updates)
                    row["updated_at"] = utc_now_iso()
                    return dict(row)
            venture = {
                "id": _new_id("ven"),
                "name": name.strip(),
                "kind": "other",
                "status": "idea",
                "summary": "",
                "next_steps": [],
                "created_at": utc_now_iso(),
                "updated_at": utc_now_iso(),
            }
            venture.update(updates)
            rows.append(venture)
            return dict(venture)

        return self._mutate("ventures", change)

    def list_ventures(self) -> List[Dict[str, Any]]:
        return self._read("ventures")

    # ------------------------------------------------------------------
    # Ledger
    # ------------------------------------------------------------------

    def add_ledger_entry(
        self,
        *,
        venture: str,
        entry_type: str,
        amount: float,
        currency: str,
        note: str,
        source: str,
    ) -> Dict[str, Any]:
        entry = {
            "id": _new_id("led"),
            "created_at": utc_now_iso(),
            "venture": venture.strip(),
            "type": entry_type,
            "amount": round(float(amount), 2),
            "currency": currency.upper(),
            "note": note,
            "source": source,
        }
        self._mutate("ledger", lambda rows: rows.append(entry))
        return dict(entry)

    def ledger_entries(self, venture: str | None = None) -> List[Dict[str, Any]]:
        rows = self._read("ledger")
        if venture:
            key = venture.strip().lower()
            rows = [row for row in rows if str(row.get("venture", "")).strip().lower() == key]
        return rows

    def ledger_summary(self) -> Dict[str, Any]:
        """Revenue, expenses and net per venture and currency. Currencies are never mixed."""
        totals: Dict[tuple[str, str], Dict[str, float]] = {}
        for row in self._read("ledger"):
            key = (str(row.get("venture", "")), str(row.get("currency", "")))
            bucket = totals.setdefault(key, {"revenue": 0.0, "expense": 0.0})
            if row.get("type") in bucket:
                bucket[row["type"]] += float(row.get("amount", 0.0) or 0.0)
        return {
            "by_venture": [
                {
                    "venture": venture,
                    "currency": currency,
                    "revenue": round(bucket["revenue"], 2),
                    "expense": round(bucket["expense"], 2),
                    "net": round(bucket["revenue"] - bucket["expense"], 2),
                }
                for (venture, currency), bucket in sorted(totals.items())
            ]
        }
