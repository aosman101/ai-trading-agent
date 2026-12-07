from __future__ import annotations

import json
import os
import secrets
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, TypeVar

try:  # POSIX only; on Windows the store runs without cross-process locks.
    import fcntl
except ImportError:  # pragma: no cover
    fcntl = None  # type: ignore[assignment]

from app.config import Settings, get_settings
from app.utils.time import utc_now_iso

T = TypeVar("T")

# Inbox item lifecycle. "approval" items hold a tool call waiting for a yes or
# no; "action" items are things only the owner can do.
PENDING = "pending"
EXECUTING = "executing"
EXECUTED = "executed"
FAILED = "failed"
REJECTED = "rejected"
DONE = "done"

_MAX_TASKS_KEPT = 200


def _new_id(prefix: str) -> str:
    return f"{prefix}_{secrets.token_hex(4)}"


class AgentStore:
    """Tasks, the owner inbox, ventures and the income ledger, kept as local JSON.

    The API, the worker and the command line all read and write these files,
    so every change happens under a file lock and is written atomically.
    """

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
            if fcntl is not None:
                fcntl.flock(handle, fcntl.LOCK_EX)
            try:
                yield
            finally:
                if fcntl is not None:
                    fcntl.flock(handle, fcntl.LOCK_UN)

    def _read(self, name: str) -> List[Dict[str, Any]]:
        path = self.base_path / f"{name}.json"
        if not path.exists():
            return []
        with path.open("r", encoding="utf-8") as handle:
            return json.load(handle)

    def _write(self, name: str, rows: List[Dict[str, Any]]) -> None:
        path = self.base_path / f"{name}.json"
        temporary = path.with_name(path.name + ".tmp")
        temporary.write_text(json.dumps(rows, default=str, indent=1), encoding="utf-8")
        os.replace(temporary, path)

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
        task = {
            "id": _new_id("task"),
            "goal": goal,
            "source": source,
            "status": "running",
            "created_at": utc_now_iso(),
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
