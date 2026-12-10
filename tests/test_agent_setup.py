"""The setup check: what is connected, what is missing, and what to do about it.

No test here talks to Anthropic. The online check is given a stand-in client.
"""
from __future__ import annotations

import pytest

from app.agent.setup_check import check_setup
from app.config import Settings

SECRET_KEY = "sk-ant-api03-this-must-never-be-printed"


@pytest.fixture(autouse=True)
def no_ambient_credentials(monkeypatch):
    for name in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN"):
        monkeypatch.delenv(name, raising=False)


@pytest.fixture(autouse=True)
def packages_installed(monkeypatch):
    """Act as if every optional package is installed, whatever this machine has.

    Tests about a missing package override this themselves.
    """
    from app.agent import setup_check

    monkeypatch.setattr(setup_check, "_installed", lambda name: True)


def _settings(tmp_path, **overrides) -> Settings:
    values = {
        "data_dir": str(tmp_path / "data"),
        "agent_workspace_dir": str(tmp_path / "workspace"),
        "anthropic_api_key": "",
        "api_bearer_token": "",
        "alpaca_api_key": "",
        "alpaca_secret_key": "",
        "supabase_url": "",
        "supabase_key": "",
        "shopify_store_domain": "",
        "dsi_base_url": "",
        "dsi_email": "",
        "dsi_password": "",
        "agent_daily_goal": "",
    }
    values.update(overrides)
    return Settings(**values)


def _by_key(report):
    return {check["key"]: check for check in report["checks"]}


class _Models:
    def __init__(self, error: Exception | None = None) -> None:
        self.error = error
        self.retrieved: list[str] = []

    def retrieve(self, model_id: str):
        self.retrieved.append(model_id)
        if self.error is not None:
            raise self.error
        return type("Model", (), {"id": model_id, "display_name": "Claude"})()


class _Client:
    def __init__(self, error: Exception | None = None) -> None:
        self.models = _Models(error)


def test_without_credentials_the_agent_is_not_ready_and_says_how_to_fix_it(tmp_path):
    report = check_setup(_settings(tmp_path))

    claude = _by_key(report)["anthropic"]
    assert report["ready"] is False
    assert claude["status"] == "missing"
    assert "ANTHROPIC_API_KEY" in claude["fix"]
    assert "ant auth login" in claude["fix"]


def test_a_configured_key_is_ready_offline_but_marked_untested(tmp_path):
    report = check_setup(_settings(tmp_path, anthropic_api_key=SECRET_KEY))

    claude = _by_key(report)["anthropic"]
    assert report["ready"] is True
    assert claude["status"] == "ok"
    assert "not tested" in claude["detail"]


def test_an_auth_token_in_the_environment_counts_as_credentials(tmp_path, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_AUTH_TOKEN", "token-value")

    assert _by_key(check_setup(_settings(tmp_path)))["anthropic"]["status"] == "ok"


def test_no_secret_value_ever_appears_in_the_report(tmp_path):
    settings = _settings(
        tmp_path,
        anthropic_api_key=SECRET_KEY,
        api_bearer_token="bearer-secret-value",
        alpaca_api_key="alpaca-key-value",
        alpaca_secret_key="alpaca-secret-value",
        shopify_store_domain="demo.myshopify.com",
        shopify_admin_token="shpat_secret_value",
    )

    text = repr(check_setup(settings, online=True, client=_Client()))

    for secret in (SECRET_KEY, "bearer-secret-value", "alpaca-key-value", "alpaca-secret-value", "shpat_secret_value"):
        assert secret not in text


def test_online_check_confirms_the_credentials_and_the_model(tmp_path):
    client = _Client()
    settings = _settings(tmp_path, anthropic_api_key=SECRET_KEY, agent_model="claude-opus-5-5")

    report = check_setup(settings, online=True, client=client)

    claude = _by_key(report)["anthropic"]
    assert client.models.retrieved == ["claude-opus-5-5"]
    assert claude["status"] == "ok"
    assert "accepted" in claude["detail"] and "claude-opus-5-5" in claude["detail"]
    # Listing a model is free; it cannot show whether the account has credit.
    assert "credit" in claude["detail"]


def test_online_check_succeeds_without_a_key_when_the_sdk_finds_a_sign_in(tmp_path):
    report = check_setup(_settings(tmp_path), online=True, client=_Client())

    assert _by_key(report)["anthropic"]["status"] == "ok"
    assert report["ready"] is True


def test_online_check_reports_a_rejected_key_in_plain_words(tmp_path):
    anthropic = pytest.importorskip("anthropic")
    import httpx

    request = httpx.Request("GET", "https://api.anthropic.com/v1/models/claude-opus-5-5")
    response = httpx.Response(401, request=request)
    error = anthropic.AuthenticationError("invalid x-api-key", response=response, body=None)

    report = check_setup(_settings(tmp_path, anthropic_api_key=SECRET_KEY), online=True, client=_Client(error))

    claude = _by_key(report)["anthropic"]
    assert report["ready"] is False
    assert claude["status"] == "missing"
    assert "rejected the credentials" in claude["detail"]


def test_online_check_reports_missing_credentials_from_the_sdk(tmp_path):
    error = TypeError("Could not resolve authentication method. Expected one of api_key, auth_token")

    report = check_setup(_settings(tmp_path), online=True, client=_Client(error))

    claude = _by_key(report)["anthropic"]
    assert claude["status"] == "missing"
    assert "No Anthropic credentials" in claude["detail"]


def test_online_check_reports_an_unreachable_client_factory(tmp_path):
    def broken_factory(settings):
        raise RuntimeError("SDK exploded")

    report = check_setup(_settings(tmp_path, anthropic_api_key=SECRET_KEY), online=True, client_factory=broken_factory)

    assert _by_key(report)["anthropic"]["status"] == "missing"
    assert "SDK exploded" in _by_key(report)["anthropic"]["detail"]


def test_optional_connections_are_off_not_missing(tmp_path):
    checks = _by_key(check_setup(_settings(tmp_path, anthropic_api_key=SECRET_KEY)))

    for key in ("shopify", "broker", "database", "dsi", "daily_goal"):
        assert checks[key]["status"] == "off", key
        assert checks[key]["fix"], key


def test_connected_services_are_reported_ok(tmp_path):
    settings = _settings(
        tmp_path,
        anthropic_api_key=SECRET_KEY,
        api_bearer_token="token",
        alpaca_api_key="key",
        alpaca_secret_key="secret",
        shopify_store_domain="demo.myshopify.com",
        shopify_admin_token="shpat",
        dsi_base_url="https://dsi.example.com",
        dsi_email="me@example.com",
        dsi_password="pw",
        agent_daily_goal="Review every venture",
        agent_daily_goal_hour=9,
    )

    checks = _by_key(check_setup(settings))

    for key in ("anthropic", "api_token", "storage", "shopify", "broker", "dsi", "daily_goal"):
        assert checks[key]["status"] == "ok", (key, checks[key])
    assert "paper" in checks["broker"]["detail"]
    assert "09:00" in checks["daily_goal"]["detail"]


def test_missing_api_token_is_a_warning_because_the_dashboard_is_then_read_only(tmp_path):
    checks = _by_key(check_setup(_settings(tmp_path, anthropic_api_key=SECRET_KEY)))

    assert checks["api_token"]["status"] == "warn"
    assert "API_BEARER_TOKEN" in checks["api_token"]["fix"]


def test_supabase_configured_without_its_package_blocks_startup(tmp_path, monkeypatch):
    import app.agent.setup_check as setup_check

    monkeypatch.setattr(setup_check, "_installed", lambda name: name != "supabase")
    settings = _settings(tmp_path, anthropic_api_key=SECRET_KEY, supabase_url="https://x.supabase.co", supabase_key="k")

    report = check_setup(settings)

    assert _by_key(report)["database"]["status"] == "missing"
    assert report["ready"] is False


def test_missing_sdk_blocks_the_agent_with_the_install_command(tmp_path, monkeypatch):
    import app.agent.setup_check as setup_check

    monkeypatch.setattr(setup_check, "_installed", lambda name: name != "anthropic")

    claude = _by_key(check_setup(_settings(tmp_path, anthropic_api_key=SECRET_KEY)))["anthropic"]

    assert claude["status"] == "missing"
    assert "requirements.txt" in claude["fix"]


def test_outside_dev_a_missing_api_token_stops_the_api_from_starting(tmp_path):
    checks = _by_key(check_setup(_settings(tmp_path, anthropic_api_key=SECRET_KEY, environment="production")))

    assert checks["api_token"]["status"] == "missing"


def test_storage_that_cannot_be_written_blocks_the_agent(tmp_path):
    blocker = tmp_path / "not-a-folder"
    blocker.write_text("a file where the data folder should be", encoding="utf-8")

    report = check_setup(_settings(tmp_path, anthropic_api_key=SECRET_KEY, data_dir=str(blocker)))

    assert _by_key(report)["storage"]["status"] == "missing"
    assert report["ready"] is False


def test_every_check_has_the_fields_the_dashboard_renders(tmp_path):
    report = check_setup(_settings(tmp_path))

    assert set(report) >= {"ready", "online", "checks"}
    for check in report["checks"]:
        assert set(check) == {"key", "label", "status", "detail", "fix"}
        assert check["status"] in {"ok", "warn", "missing", "off"}
