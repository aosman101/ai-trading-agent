"""The command line: the setup check and its exit code."""
from __future__ import annotations

import pytest

import app.agent.cli as cli


def _report(ready: bool, online: bool = False):
    return {
        "ready": ready,
        "online": online,
        "checked_at": "2026-12-09T12:00:00+00:00",
        "checks": [
            {"key": "anthropic", "label": "Claude (Anthropic API)", "status": "ok" if ready else "missing",
             "detail": "ANTHROPIC_API_KEY is set.", "fix": "" if ready else "Create a key."},
            {"key": "shopify", "label": "Shopify store", "status": "off", "detail": "Not connected.",
             "fix": "Set SHOPIFY_STORE_DOMAIN."},
        ],
    }


@pytest.fixture
def recorded(monkeypatch):
    calls: list[bool] = []

    def fake(ready):
        def check(settings, *, online=False, **_):
            calls.append(online)
            return _report(ready, online)

        monkeypatch.setattr(cli, "check_setup", check)

    return calls, fake


def test_check_prints_each_item_and_succeeds_when_ready(recorded, capsys):
    calls, fake = recorded
    fake(True)

    assert cli.main(["check"]) == 0

    out = capsys.readouterr().out
    assert calls == [False]
    assert "Claude (Anthropic API)" in out and "Shopify store" in out
    assert "Set SHOPIFY_STORE_DOMAIN." in out
    assert "Ready" in out


def test_check_fails_with_the_fix_when_something_is_missing(recorded, capsys):
    _, fake = recorded
    fake(False)

    assert cli.main(["check"]) == 1

    out = capsys.readouterr().out
    assert "Create a key." in out
    assert "Not ready" in out


def test_check_online_flag_is_passed_through(recorded):
    calls, fake = recorded
    fake(True)

    cli.main(["check", "--online"])

    assert calls == [True]
