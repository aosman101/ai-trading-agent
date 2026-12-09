"""What is connected, what is missing, and what to do about it.

Used by ``python -m app.agent check`` and ``GET /api/agent/setup``, so a cloud
deployment can be checked from the dashboard without a terminal. Reports only
whether each secret is present, never its value.
"""
from __future__ import annotations

import importlib.util
import os
import secrets
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from app.config import Settings
from app.utils.time import utc_now_iso

OK = "ok"
WARN = "warn"  # works, but with a limit the owner should know about
MISSING = "missing"  # the agent cannot work (or the API cannot start) until this is fixed
OFF = "off"  # optional and not set up

KEYS_URL = "https://platform.claude.com/settings/keys"

_CLAUDE_FIX = (
    f"On a server: create an API key at {KEYS_URL}, put it in .env as ANTHROPIC_API_KEY (or in the "
    "host's secret settings) and restart. On your own computer you can run `ant auth login` instead, "
    "then run this check online to confirm it. See docs/credentials.md."
)


def _installed(module: str) -> bool:
    """True when a package can be imported, without importing it (the Anthropic SDK is slow to load)."""
    try:
        return importlib.util.find_spec(module) is not None
    except (ImportError, ValueError):
        return False


def _check(key: str, label: str, status: str, detail: str, fix: str = "") -> Dict[str, str]:
    return {"key": key, "label": label, "status": status, "detail": detail, "fix": fix}


def _set(value: Optional[str]) -> bool:
    return bool((value or "").strip())


# ---------------------------------------------------------------------------
# Claude
# ---------------------------------------------------------------------------


def _claude_check(
    settings: Settings,
    online: bool,
    client: Any,
    client_factory: Optional[Callable[[Settings], Any]],
) -> Dict[str, str]:
    label = "Claude (Anthropic API)"
    model = settings.agent_model
    if client is None and client_factory is None and not _installed("anthropic"):
        return _check(
            "anthropic",
            label,
            MISSING,
            "The Anthropic SDK is not installed.",
            "pip install -r requirements.txt",
        )

    if online:
        from app.agent.core import _describe_api_error, build_client
        from app.agent.errors import AgentConfigError

        try:
            api = client if client is not None else (client_factory or build_client)(settings)
            api.models.retrieve(model)
        except AgentConfigError as exc:
            return _check("anthropic", label, MISSING, str(exc), _CLAUDE_FIX)
        except Exception as exc:  # every SDK failure is reported, never raised
            return _check("anthropic", label, MISSING, _describe_api_error(exc), _CLAUDE_FIX)
        return _check(
            "anthropic",
            label,
            OK,
            f"Anthropic accepted the credentials and {model} is available (effort: {settings.agent_effort}). "
            "This check is free, so it cannot show whether the account has credit: the first task will.",
        )

    if _set(settings.anthropic_api_key):
        source = "ANTHROPIC_API_KEY"
    elif _set(os.environ.get("ANTHROPIC_AUTH_TOKEN")):
        source = "ANTHROPIC_AUTH_TOKEN"
    else:
        return _check(
            "anthropic",
            label,
            MISSING,
            "No ANTHROPIC_API_KEY is set, so tasks cannot run (unless this machine is signed in with `ant auth login`).",
            _CLAUDE_FIX,
        )
    return _check(
        "anthropic",
        label,
        OK,
        f"{source} is set (not tested: run the check online to test it). Model {model}, effort {settings.agent_effort}.",
    )


# ---------------------------------------------------------------------------
# This machine
# ---------------------------------------------------------------------------


def _writable(folder: Path) -> Optional[str]:
    """None when files can be written in ``folder``, otherwise the reason they cannot."""
    try:
        folder.mkdir(parents=True, exist_ok=True)
        probe = folder / f".write-test-{secrets.token_hex(4)}"
        probe.write_text("ok", encoding="utf-8")
        probe.unlink()
    except OSError as exc:
        return f"{folder}: {exc.strerror or exc}"
    return None


def _storage_check(settings: Settings) -> Dict[str, str]:
    folders = [Path(settings.data_dir) / "agent", Path(settings.agent_workspace_dir)]
    problems = [problem for problem in (_writable(folder) for folder in folders) if problem]
    if problems:
        return _check(
            "storage",
            "Storage",
            MISSING,
            "Cannot write here: " + "; ".join(problems),
            "Point DATA_DIR and AGENT_WORKSPACE_DIR at folders this process can write. On a server, "
            "use a persistent disk: tasks, the inbox, ventures and files live there.",
        )
    return _check(
        "storage",
        "Storage",
        OK,
        f"Tasks, inbox and ventures in {folders[0]}; the agent's files in {folders[1]}.",
    )


def _api_token_check(settings: Settings) -> Dict[str, str]:
    label = "Dashboard access (API_BEARER_TOKEN)"
    if _set(settings.api_bearer_token):
        return _check("api_token", label, OK, "Set: the dashboard can start tasks and decide the inbox.")
    fix = (
        "Set API_BEARER_TOKEN in .env to a long random value, for example the output of "
        "`python -c \"import secrets; print(secrets.token_urlsafe(32))\"`, restart, and open the "
        "dashboard once with ?token=YOUR_TOKEN."
    )
    if settings.environment != "dev":
        return _check("api_token", label, MISSING, f"Not set, and the API refuses to start when ENVIRONMENT={settings.environment}.", fix)
    return _check(
        "api_token",
        label,
        WARN,
        "Not set: the dashboard can show the agent's work but cannot start tasks or approve anything.",
        fix,
    )


# ---------------------------------------------------------------------------
# Optional connections
# ---------------------------------------------------------------------------


def _shopify_check(settings: Settings) -> Dict[str, str]:
    label = "Shopify store"
    fix = (
        "Set SHOPIFY_STORE_DOMAIN plus either SHOPIFY_ADMIN_TOKEN, or SHOPIFY_CLIENT_ID and "
        "SHOPIFY_CLIENT_SECRET. See docs/agent.md, Connecting Shopify."
    )
    if settings.shopify_configured:
        method = "an Admin API token" if _set(settings.shopify_admin_token) else "a Dev Dashboard app"
        return _check("shopify", label, OK, f"Connected to {settings.shopify_store_domain.strip()} with {method}.")
    if _set(settings.shopify_store_domain):
        return _check("shopify", label, WARN, "SHOPIFY_STORE_DOMAIN is set but there are no credentials for it.", fix)
    return _check("shopify", label, OFF, "Not connected: the agent can research and write store copy, but not create drafts.", fix)


def _broker_check(settings: Settings) -> Dict[str, str]:
    label = "Broker (Alpaca)"
    fix = "Set ALPACA_API_KEY and ALPACA_SECRET_KEY. A free paper-trading account at alpaca.markets is enough."
    has_key, has_secret = _set(settings.alpaca_api_key), _set(settings.alpaca_secret_key)
    if has_key and has_secret:
        account = "paper" if settings.alpaca_paper else "live"
        return _check(
            "broker",
            label,
            OK,
            f"Connected to a {account} account; TRADING_MODE={settings.trading_mode}, live trading "
            f"{'enabled' if settings.enable_live_trading else 'disabled'}.",
        )
    if has_key or has_secret:
        return _check("broker", label, WARN, "Only one of ALPACA_API_KEY and ALPACA_SECRET_KEY is set.", fix)
    return _check("broker", label, OFF, "Not connected: trading cycles run with simulated orders.", fix)


def _database_check(settings: Settings) -> Dict[str, str]:
    label = "Trade database (Supabase)"
    has_url, has_key = _set(settings.supabase_url), _set(settings.supabase_key)
    if has_url and has_key:
        if not _installed("supabase"):
            return _check(
                "database",
                label,
                MISSING,
                "Supabase is configured but its package is not installed, so the API and worker cannot start.",
                "pip install -r requirements.txt (or clear SUPABASE_URL and SUPABASE_KEY to use local files).",
            )
        return _check("database", label, OK, "Trades, predictions and runtime state are kept in Supabase.")
    fix = "Set SUPABASE_URL and SUPABASE_KEY to keep trading history in a hosted database."
    if has_url or has_key:
        return _check("database", label, WARN, "Only one of SUPABASE_URL and SUPABASE_KEY is set; using local files.", fix)
    return _check("database", label, OFF, f"Trading history is kept in local files under {settings.data_dir}.", fix)


def _dsi_check(settings: Settings) -> Dict[str, str]:
    label = "Forecasts (DSI)"
    fix = "Set DSI_BASE_URL (https), DSI_EMAIL and DSI_PASSWORD for NHITS / TFT / LightGBM forecasts."
    values = [settings.dsi_base_url, settings.dsi_email, settings.dsi_password]
    if settings.dsi_configured:
        return _check("dsi", label, OK, "Configured: remote NHITS, TFT and LightGBM forecasts are used.")
    if any(_set(value) for value in values):
        return _check("dsi", label, WARN, "Partly configured: DSI needs all three settings.", fix)
    return _check("dsi", label, OFF, "Not configured: the ensemble runs on the local models.", fix)


def _web_check(settings: Settings) -> Dict[str, str]:
    if settings.agent_web_tools:
        return _check("web", "Web research", OK, "On: the agent can search the web and read pages.")
    return _check("web", "Web research", OFF, "Off: the agent works without the web.", "Set AGENT_WEB_TOOLS=true.")


def _daily_goal_check(settings: Settings) -> Dict[str, str]:
    label = "Daily task"
    if _set(settings.agent_daily_goal):
        return _check(
            "daily_goal",
            label,
            OK,
            f"Runs every day at {settings.agent_daily_goal_hour:02d}:00 {settings.timezone} while the worker is running.",
        )
    return _check(
        "daily_goal",
        label,
        OFF,
        "No standing task: the agent only works when you give it something.",
        "Set AGENT_DAILY_GOAL (and AGENT_DAILY_GOAL_HOUR) and keep `python -m app.worker` running.",
    )


def _approvals_check(settings: Settings) -> Dict[str, str]:
    if settings.agent_approval_mode == "strict":
        detail = "strict: every change outside this machine waits in your inbox."
    else:
        detail = "standard: drafts and paper trading run unasked; public, live or hard-to-undo actions wait in your inbox."
    pre_approved = sorted(settings.agent_auto_approved_tools)
    if pre_approved:
        detail += f" Pre-approved tools: {', '.join(pre_approved)}."
    return _check("approvals", "Approvals", OK, detail)


# ---------------------------------------------------------------------------


def check_setup(
    settings: Settings,
    *,
    online: bool = False,
    client: Any = None,
    client_factory: Optional[Callable[[Settings], Any]] = None,
) -> Dict[str, Any]:
    """Check every connection the agent uses.

    Offline (the default) only looks at settings and the disk. ``online=True``
    also asks Anthropic to look up the configured model, which costs nothing
    and proves the credentials are accepted.
    """
    checks: List[Dict[str, str]] = [
        _claude_check(settings, online, client, client_factory),
        _storage_check(settings),
        _api_token_check(settings),
        _approvals_check(settings),
        _web_check(settings),
        _shopify_check(settings),
        _broker_check(settings),
        _database_check(settings),
        _dsi_check(settings),
        _daily_goal_check(settings),
    ]
    return {
        "ready": not any(check["status"] == MISSING for check in checks),
        "online": online,
        "checked_at": utc_now_iso(),
        "checks": checks,
    }
