from __future__ import annotations

import secrets
import threading
from pathlib import Path
from datetime import datetime, timezone
from typing import Optional

from fastapi import Depends, FastAPI, Header, HTTPException, Query, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from app.agent.approvals import decide as decide_inbox_item
from app.agent.core import GeneralAgent
from app.agent.errors import InboxError, ToolError
from app.agent.setup_check import check_setup
from app.agent.store import AgentStore
from app.agent.tools.base import AgentResources
from app.agent.tools.workspace import list_workspace, resolve_in_workspace
from app.config import get_settings
from app.db.supabase_client import TradeRepository
from app.execution.alpaca_broker import AlpacaBroker
from app.utils.logging import configure_logging
from app.utils.time import utc_now_iso

settings = get_settings()
settings.validate_runtime_configuration(component="api")
configure_logging(settings.log_level)

app = FastAPI(title="AI Agent Dashboard", version="0.2.0")
_cors_origins = settings.configured_cors_origins or [f"http://localhost:{settings.app_port}"]
_cors_wildcard = "*" in _cors_origins
app.add_middleware(
    CORSMiddleware,
    allow_origins=_cors_origins,
    allow_credentials=not _cors_wildcard,
    allow_methods=["*"],
    allow_headers=["*"],
)

repository = TradeRepository()
broker = AlpacaBroker()
agent_store = AgentStore(settings)
agent_resources = AgentResources(settings, repository=repository, broker=broker)
# One agent task at a time in this process: tasks queue rather than overlap.
_agent_task_lock = threading.Lock()
# The dashboard's file viewer: how many files it lists, and the largest it opens.
_MAX_FILES_LISTED = 500
_MAX_FILE_VIEW_BYTES = 2_000_000

dashboard_dir = Path(__file__).resolve().parent.parent / "dashboard"
app.mount("/static", StaticFiles(directory=str(dashboard_dir)), name="static")


def _worker_health(worker_status: dict) -> tuple[bool, Optional[str]]:
    last_cycle_at = worker_status.get("last_cycle_at")
    if not last_cycle_at:
        return False, "worker has not completed a cycle yet"
    try:
        parsed = datetime.fromisoformat(str(last_cycle_at).replace("Z", "+00:00"))
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=timezone.utc)
    except ValueError:
        return False, "worker last_cycle_at is not a valid timestamp"

    age_seconds = (datetime.now(timezone.utc) - parsed).total_seconds()
    if age_seconds > settings.worker_heartbeat_tolerance_minutes * 60:
        return False, "worker heartbeat is stale"
    return True, None


def _broker_health() -> dict[str, object]:
    if not broker.is_enabled:
        return {"enabled": False, "healthy": True, "mode": "simulated", "error": None}
    try:
        equity = broker.account_equity()
        positions = broker.list_open_positions()
        return {
            "enabled": True,
            "healthy": True,
            "mode": "paper" if settings.alpaca_paper else "live",
            "equity": equity,
            "open_positions": positions,
            "error": None,
        }
    except Exception as exc:
        return {
            "enabled": True,
            "healthy": False,
            "mode": "paper" if settings.alpaca_paper else "live",
            "error": str(exc),
        }


def _repository_health() -> dict[str, object]:
    backend = "supabase" if repository.client is not None else "local"
    if repository.client is None:
        return {"backend": backend, "healthy": True, "error": None}
    try:
        repository.client.table("runtime_state").select("state_key").limit(1).execute()
        return {"backend": backend, "healthy": True, "error": None}
    except Exception as exc:
        return {"backend": backend, "healthy": False, "error": str(exc)}


def _normalise_dsi_status(worker_status: dict) -> dict[str, object]:
    dsi_status = worker_status.get("dsi_status") or {}
    if not isinstance(dsi_status, dict):
        dsi_status = {}
    return {
        "configured": bool(dsi_status.get("configured", False)),
        "available": bool(dsi_status.get("available", False)),
        "received_models": list(dsi_status.get("received_models") or []),
        "missing_models": list(dsi_status.get("missing_models") or []),
        "errors": dict(dsi_status.get("errors") or {}),
    }


def _kill_switch_state() -> dict[str, object]:
    """Combine the KILL_SWITCH env setting with the runtime control the worker reads each cycle."""
    controls = repository.read_runtime_state("controls") or {}
    runtime_enabled = bool(controls.get("kill_switch"))
    return {
        "active": bool(settings.kill_switch or runtime_enabled),
        "env": bool(settings.kill_switch),
        "runtime": runtime_enabled,
        "reason": controls.get("kill_switch_reason"),
        "updated_at": controls.get("kill_switch_updated_at"),
    }


def _build_status_payload() -> dict[str, object]:
    snapshot = repository.dashboard_snapshot()
    worker_status = snapshot.get("worker_status") or {}
    worker_healthy, worker_error = _worker_health(worker_status)
    dsi_status = _normalise_dsi_status(worker_status)
    broker_status = _broker_health()
    account_equity = worker_status.get("account_equity", broker_status.get("equity", settings.paper_equity_fallback))
    open_positions = worker_status.get("open_positions", broker_status.get("open_positions", {}))
    day_pnl = worker_status.get("day_pnl", 0.0)
    kill_switch = _kill_switch_state()
    payload = {
        "trading_mode": settings.trading_mode,
        "live_enabled": settings.enable_live_trading,
        "kill_switch": kill_switch["active"],
        "kill_switch_detail": kill_switch,
        "market_open": worker_status.get("market_open"),
        "current_strategy": snapshot.get("current_strategy"),
        "most_influential_model": snapshot.get("most_influential_model"),
        "market_regime": worker_status.get("market_regime"),
        "weight_scope": worker_status.get("weight_scope"),
        "account_equity": account_equity,
        "day_pnl": day_pnl,
        "open_positions": open_positions,
        "current_portfolio_heat": worker_status.get("current_portfolio_heat"),
        "worker_healthy": worker_healthy,
        "worker_error": worker_error,
        "last_cycle_at": worker_status.get("last_cycle_at"),
        "last_cycle_symbols": worker_status.get("last_cycle_symbols", []),
        "last_error": worker_status.get("last_error"),
        "dsi_status": dsi_status,
        "broker_status": broker_status,
        "repository_status": _repository_health(),
    }
    return payload


def _require_api_auth(authorization: str | None = Header(default=None)) -> None:
    token = settings.api_bearer_token.strip()
    if not token:
        return
    expected = f"Bearer {token}"
    if not authorization or not secrets.compare_digest(authorization.strip(), expected):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing or invalid bearer token",
            headers={"WWW-Authenticate": "Bearer"},
        )


@app.get("/")
def index() -> FileResponse:
    return FileResponse(dashboard_dir / "index.html")


@app.get("/health")
def health() -> JSONResponse:
    payload = _build_status_payload()
    worker_ok = bool(payload.get("worker_healthy"))
    repository_ok = bool((payload.get("repository_status") or {}).get("healthy", False))
    broker_ok = bool((payload.get("broker_status") or {}).get("healthy", False))
    dsi_status = payload.get("dsi_status") or {}
    dsi_required = bool(dsi_status.get("configured"))
    dsi_ok = (not dsi_required) or (
        bool(dsi_status.get("available"))
        and not dsi_status.get("missing_models")
        and not dsi_status.get("errors")
    )
    overall_ok = worker_ok and repository_ok and broker_ok and dsi_ok
    health_payload = {
        "status": "ok" if overall_ok else "degraded",
        "worker_healthy": worker_ok,
        "repository_healthy": repository_ok,
        "broker_healthy": broker_ok,
        "dsi_healthy": dsi_ok,
    }
    return JSONResponse(
        health_payload,
        status_code=status.HTTP_200_OK if overall_ok else status.HTTP_503_SERVICE_UNAVAILABLE,
    )


@app.get("/api/status")
def api_status(_: None = Depends(_require_api_auth)) -> JSONResponse:
    # Not named `status`: that would shadow the fastapi.status module used by
    # every handler in this file for its HTTP status codes.
    return JSONResponse(_build_status_payload())


# ---------------------------------------------------------------------------
# Kill switch — takes effect on the worker's next cycle, no restart needed
# ---------------------------------------------------------------------------


class KillSwitchRequest(BaseModel):
    enabled: bool
    reason: Optional[str] = Field(default=None, max_length=500)


@app.get("/api/kill-switch")
def get_kill_switch(_: None = Depends(_require_api_auth)) -> JSONResponse:
    return JSONResponse(_kill_switch_state())


@app.post("/api/kill-switch")
def set_kill_switch(body: KillSwitchRequest, _: None = Depends(_require_api_auth)) -> JSONResponse:
    """Stop (or resume) new orders. Open positions keep their stop and target orders.

    Engaging is always allowed. Releasing needs API_BEARER_TOKEN to be set, so an
    unauthenticated dev server cannot be used to switch trading back on.
    """
    if not body.enabled and not settings.api_bearer_token.strip():
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Set API_BEARER_TOKEN to release the kill switch through the API.",
        )
    controls = dict(repository.read_runtime_state("controls") or {})
    controls.update(
        {
            "kill_switch": body.enabled,
            "kill_switch_reason": body.reason,
            "kill_switch_updated_at": utc_now_iso(),
        }
    )
    repository.write_runtime_state("controls", controls)
    repository.log_learning_event(
        {
            "created_at": utc_now_iso(),
            "event_type": "kill_switch_engaged" if body.enabled else "kill_switch_released",
            "message": body.reason or ("Kill switch engaged" if body.enabled else "Kill switch released"),
            "payload": {"enabled": body.enabled},
        }
    )
    return JSONResponse(_kill_switch_state())


@app.get("/api/dashboard")
def dashboard(_: None = Depends(_require_api_auth)) -> JSONResponse:
    return JSONResponse(repository.dashboard_snapshot())


@app.get("/api/trades")
def trades(limit: int = Query(default=50, ge=1, le=500), _: None = Depends(_require_api_auth)) -> JSONResponse:
    return JSONResponse(repository.recent_trades(limit=limit))


@app.get("/api/predictions")
def predictions(limit: int = Query(default=50, ge=1, le=500), _: None = Depends(_require_api_auth)) -> JSONResponse:
    return JSONResponse(repository.recent_predictions(limit=limit))


@app.get("/api/equity")
def equity(limit: int = Query(default=200, ge=1, le=1000), _: None = Depends(_require_api_auth)) -> JSONResponse:
    return JSONResponse(repository.equity_curve(limit=limit))


@app.get("/api/model-weights")
def model_weights(_: None = Depends(_require_api_auth)) -> JSONResponse:
    return JSONResponse(repository.latest_model_weights())


@app.get("/api/learning")
def learning(limit: int = Query(default=100, ge=1, le=500), _: None = Depends(_require_api_auth)) -> JSONResponse:
    return JSONResponse(repository.learning_progress(limit=limit))


# ---------------------------------------------------------------------------
# External signals — website sends predictions to the agent
# ---------------------------------------------------------------------------


class ExternalSignalRequest(BaseModel):
    symbol: str
    direction: str = Field(pattern="^(long|short|flat)$")
    score: float = Field(default=0.0, ge=-1.0, le=1.0)
    confidence: float = Field(default=0.5, ge=0.0, le=1.0)
    source: str = "website"
    reasoning: Optional[str] = None
    idempotency_key: Optional[str] = Field(default=None, max_length=128)


_SIGNAL_RATE_LIMIT_PER_MIN = 30
_SIGNAL_IDEMPOTENCY_TTL_SEC = 3600


def _request_caller_id(request: Request) -> str:
    forwarded = request.headers.get("x-forwarded-for", "").split(",")[0].strip()
    if forwarded:
        return forwarded
    return (request.client.host if request.client else "anonymous") or "anonymous"


def _enforce_signal_rate_limit(request: Request, source: str) -> str:
    caller_id = _request_caller_id(request)
    submissions = repository.count_recent_external_signals(
        source=source,
        caller_id=caller_id,
        window_seconds=60,
    )
    if submissions >= _SIGNAL_RATE_LIMIT_PER_MIN:
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail="Too many signal submissions. Try again in a minute.",
        )
    return caller_id


@app.post("/api/signals")
def submit_signal(
    signal: ExternalSignalRequest,
    request: Request,
    _: None = Depends(_require_api_auth),
) -> JSONResponse:
    """Accept an external prediction from the website.

    The agent will consume it on the next cycle for this symbol and blend it
    into the ensemble alongside its own models.
    """
    caller_id = _enforce_signal_rate_limit(request, signal.source)
    if signal.idempotency_key and repository.has_recent_external_signal_idempotency(
        source=signal.source,
        key=signal.idempotency_key,
        ttl_seconds=_SIGNAL_IDEMPOTENCY_TTL_SEC,
    ):
        return JSONResponse(
            {"status": "duplicate", "symbol": signal.symbol.upper(), "direction": signal.direction},
            status_code=200,
        )
    record = {
        "created_at": utc_now_iso(),
        "symbol": signal.symbol.upper(),
        "direction": signal.direction,
        "score": signal.score,
        "confidence": signal.confidence,
        "source": signal.source,
        "reasoning": signal.reasoning,
        "consumed_at": None,
        "payload": {
            "caller_id": caller_id,
            **({"idempotency_key": signal.idempotency_key} if signal.idempotency_key else {}),
        },
    }
    repository.submit_external_signal(record)
    return JSONResponse(
        {"status": "accepted", "symbol": record["symbol"], "direction": signal.direction},
        status_code=201,
    )


@app.get("/api/signals")
def list_signals(
    limit: int = Query(default=50, ge=1, le=500),
    symbol: Optional[str] = Query(default=None),
    _: None = Depends(_require_api_auth),
) -> JSONResponse:
    """List recent external signals (both pending and consumed)."""
    rows = repository.list_external_signals(limit=limit)
    if symbol:
        rows = [r for r in rows if r.get("symbol", "").upper() == symbol.upper()]
    return JSONResponse(rows)


# ---------------------------------------------------------------------------
# Journal — the agent's trading diary, readable by the website
# ---------------------------------------------------------------------------


@app.get("/api/journal")
def journal(
    limit: int = Query(default=50, ge=1, le=200),
    symbol: Optional[str] = Query(default=None),
    _: None = Depends(_require_api_auth),
) -> JSONResponse:
    """Return the agent's trading journal — detailed human-readable entries.

    Each entry explains what the agent saw, what it decided, and why.  The
    website can render these directly.
    """
    entries = repository.recent_journal(limit=limit, symbol=symbol.upper() if symbol else None)
    return JSONResponse(entries)


# ---------------------------------------------------------------------------
# General agent — tasks, the owner inbox and ventures
# ---------------------------------------------------------------------------


class AgentTaskRequest(BaseModel):
    goal: str = Field(min_length=3, max_length=4000)


class InboxDecisionRequest(BaseModel):
    decision: str = Field(pattern="^(approve|reject|done)$")
    note: Optional[str] = Field(default=None, max_length=1000)


def _require_agent_write_access() -> None:
    """Starting tasks and deciding inbox items need API_BEARER_TOKEN to be set.

    Both spend money or act on the owner's accounts. Without a token the API
    accepts requests from any page open in the owner's browser, so an
    unauthenticated dev server only exposes the agent read-only. The command
    line (python -m app.agent) works without a token.
    """
    if not settings.api_bearer_token.strip():
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Set API_BEARER_TOKEN to control the agent through the API, or use python -m app.agent.",
        )


def _run_agent_task(task_id: str) -> None:
    # A task queued behind another one is alive, just waiting: keep its
    # heartbeat going so it is not mistaken for one whose process died.
    with agent_store.task_keep_alive(task_id):
        _agent_task_lock.acquire()
    try:
        GeneralAgent(settings=settings, store=agent_store, resources=agent_resources).run_task(task_id)
    except Exception as exc:  # run_task records model and tool failures itself
        agent_store.update_task(task_id, status="failed", error=str(exc), finished_at=utc_now_iso())
    finally:
        _agent_task_lock.release()


@app.post("/api/agent/tasks")
def create_agent_task(body: AgentTaskRequest, _: None = Depends(_require_api_auth)) -> JSONResponse:
    """Give the agent a task. It runs in the background; poll the task for its report."""
    _require_agent_write_access()
    task = agent_store.create_task(body.goal.strip(), source="api")
    threading.Thread(target=_run_agent_task, args=(task["id"],), daemon=True).start()
    return JSONResponse(task, status_code=202)


@app.get("/api/agent/tasks")
def list_agent_tasks(
    limit: int = Query(default=20, ge=1, le=200),
    _: None = Depends(_require_api_auth),
) -> JSONResponse:
    agent_store.recover_interrupted()
    return JSONResponse(agent_store.list_tasks(limit=limit))


@app.get("/api/agent/tasks/{task_id}")
def get_agent_task(task_id: str, _: None = Depends(_require_api_auth)) -> JSONResponse:
    agent_store.recover_interrupted()
    task = agent_store.get_task(task_id)
    if task is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="No such task")
    return JSONResponse(task)


@app.get("/api/agent/inbox")
def agent_inbox(
    status_filter: Optional[str] = Query(default="pending", alias="status"),
    _: None = Depends(_require_api_auth),
) -> JSONResponse:
    """What is waiting for the owner. Pass status=all for decided items too."""
    wanted = None if status_filter in (None, "", "all") else status_filter
    agent_store.recover_interrupted()
    return JSONResponse(agent_store.list_inbox(status=wanted))


@app.post("/api/agent/inbox/{item_id}")
def decide_agent_inbox_item(
    item_id: str,
    body: InboxDecisionRequest,
    _: None = Depends(_require_api_auth),
) -> JSONResponse:
    """Approve (runs the parked action now), reject, or mark an owner action done."""
    _require_agent_write_access()
    try:
        item = decide_inbox_item(
            item_id,
            body.decision,
            body.note,
            settings=settings,
            store=agent_store,
            resources=agent_resources,
        )
    except InboxError as exc:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc
    return JSONResponse(item)


@app.get("/api/agent/ventures")
def agent_ventures(_: None = Depends(_require_api_auth)) -> JSONResponse:
    return JSONResponse(
        {"ventures": agent_store.list_ventures(), "ledger": agent_store.ledger_summary()["by_venture"]}
    )


@app.get("/api/agent/setup")
def agent_setup(
    online: bool = Query(default=False, description="Also test the Anthropic credentials (a free call)"),
    _: None = Depends(_require_api_auth),
) -> JSONResponse:
    """What is connected and what is missing. Reports whether each secret is set, never its value."""
    return JSONResponse(check_setup(settings, online=online))


@app.get("/api/agent/files")
def agent_files(_: None = Depends(_require_api_auth)) -> JSONResponse:
    """The files the agent has written: plans, research, copy, listings."""
    files = list_workspace(settings.agent_workspace_path)
    return JSONResponse(
        {"files": files[:_MAX_FILES_LISTED], "not_shown": max(0, len(files) - _MAX_FILES_LISTED)}
    )


@app.get("/api/agent/files/content")
def agent_file_content(
    path: str = Query(min_length=1, max_length=1000),
    _: None = Depends(_require_api_auth),
) -> JSONResponse:
    """One text file from the agent workspace. Paths outside the workspace are refused."""
    root = settings.agent_workspace_path.resolve()
    try:
        target = resolve_in_workspace(root, path)
    except ToolError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    if not target.is_file():
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="No such file in the workspace")
    if target.stat().st_size > _MAX_FILE_VIEW_BYTES:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail="This file is too large to show here; open it on the server.",
        )
    try:
        text = target.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        text = None
    if text is None or "\x00" in text:
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail="Only text files can be shown here.",
        )
    return JSONResponse({"path": target.relative_to(root).as_posix(), "content": text, "characters": len(text)})
