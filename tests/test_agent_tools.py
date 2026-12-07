"""The general agent's trading and Shopify tools, against fakes (no broker, no network)."""
from __future__ import annotations

import json
from types import SimpleNamespace
from typing import Any, Dict, List
from unittest.mock import MagicMock

import numpy as np
import pandas as pd
import pytest

from app.agent.shopify_client import ShopifyClient, normalise_store_domain
from app.agent.store import AgentStore
from app.agent.tools import tools_by_name
from app.agent.tools.base import AgentResources, ToolContext, run_tool
from app.config import Settings
from app.data.market_data import add_technical_indicators

TOOLS = tools_by_name()


def make_settings(tmp_path, **overrides: Any) -> Settings:
    values: Dict[str, Any] = {
        "data_dir": str(tmp_path / "data"),
        "agent_workspace_dir": str(tmp_path / "workspace"),
        "universe": "AAPL,MSFT",
    }
    values.update(overrides)
    return Settings(**values)


# ----------------------------------------------------------------------
# Trading
# ----------------------------------------------------------------------


class FakeRepository:
    def __init__(self) -> None:
        self.runtime_state: Dict[str, Dict[str, Any]] = {}
        self.signals: List[Dict[str, Any]] = []
        self.events: List[Dict[str, Any]] = []

    def read_runtime_state(self, key: str) -> Dict[str, Any]:
        return self.runtime_state.get(key, {})

    def write_runtime_state(self, key: str, payload: Dict[str, Any]) -> None:
        self.runtime_state[key] = payload

    def log_learning_event(self, record: Dict[str, Any]) -> None:
        self.events.append(record)

    def submit_external_signal(self, record: Dict[str, Any]) -> None:
        self.signals.append(record)

    def recent_trades(self, limit: int = 50) -> List[Dict[str, Any]]:
        return [
            {"symbol": "AAPL", "status": "filled", "entry_price": 101.23456, "model_weights": {"rl": 0.5}},
            {"symbol": "MSFT", "status": "filled", "entry_price": 300.0},
        ][-limit:]

    def recent_journal(self, limit: int = 50, symbol: str | None = None) -> List[Dict[str, Any]]:
        return [{"symbol": "AAPL", "headline": "Bought 3 AAPL", "body": "why", "payload": {"big": "x" * 100}}]


class FakeOrchestrator:
    def __init__(self, repository: FakeRepository) -> None:
        self.repository = repository
        self.broker = SimpleNamespace(is_enabled=False)
        self.market_data = None
        self.cycles: List[List[str]] = []

    def run_cycle(self, symbols: List[str]) -> List[Dict[str, Any]]:
        self.cycles.append(list(symbols))
        return [
            {
                "symbol": symbol,
                "decision": {"direction": "long", "rating": "buy", "confidence": 0.71234567, "risk_flags": []},
                "risk_plan": {"approved": True, "quantity": 3, "entry_price": 101.239, "reasons": []},
                "order_response": {"status": "accepted"},
                "exit_response": None,
            }
            for symbol in symbols
        ]


def trading_ctx(tmp_path, **settings_overrides: Any) -> tuple[ToolContext, FakeRepository, FakeOrchestrator]:
    settings = make_settings(tmp_path, **settings_overrides)
    repository = FakeRepository()
    orchestrator = FakeOrchestrator(repository)
    resources = AgentResources(settings, orchestrator=orchestrator)
    ctx = ToolContext(settings=settings, store=AgentStore(settings), resources=resources, task_id="task_t")
    return ctx, repository, orchestrator


def test_status_reports_mode_kill_switch_and_missing_broker(tmp_path):
    ctx, repository, _ = trading_ctx(tmp_path)
    repository.runtime_state["controls"] = {"kill_switch": True, "kill_switch_reason": "testing"}
    repository.runtime_state["worker_status"] = {"account_equity": 100000.0, "open_positions": {"AAPL": 3.0}}

    status = json.loads(run_tool(TOOLS["trading_status"], ctx, {}).content)

    assert status["trading_mode"] == "paper"
    assert status["kill_switch"] is True
    assert status["kill_switch_reason"] == "testing"
    assert status["universe"] == ["AAPL", "MSFT"]
    assert "not connected" in status["broker"]
    assert status["open_positions"] == {"AAPL": 3.0}


def test_recent_activity_filters_by_symbol_and_drops_bulky_fields(tmp_path):
    ctx, _, _ = trading_ctx(tmp_path)

    activity = json.loads(run_tool(TOOLS["trading_recent_activity"], ctx, {"symbol": "aapl"}).content)

    assert [trade["symbol"] for trade in activity["trades"]] == ["AAPL"]
    assert "model_weights" not in activity["trades"][0]
    assert activity["trades"][0]["entry_price"] == 101.2346
    assert activity["journal"] == [{"symbol": "AAPL", "headline": "Bought 3 AAPL", "body": "why"}]


def test_engaging_the_kill_switch_runs_at_once(tmp_path):
    ctx, repository, _ = trading_ctx(tmp_path)

    outcome = run_tool(TOOLS["trading_set_kill_switch"], ctx, {"enabled": True, "reason": "Unexplained losses"})

    assert outcome.status == "ok"
    assert repository.runtime_state["controls"]["kill_switch"] is True
    assert repository.events[0]["event_type"] == "kill_switch_engaged"


def test_releasing_the_kill_switch_waits_for_the_owner(tmp_path):
    ctx, repository, _ = trading_ctx(tmp_path)
    repository.runtime_state["controls"] = {"kill_switch": True}

    outcome = run_tool(TOOLS["trading_set_kill_switch"], ctx, {"enabled": False, "reason": "Looks fine now"})

    assert outcome.status == "queued"
    assert repository.runtime_state["controls"]["kill_switch"] is True
    assert ctx.store.list_inbox(status="pending")[0]["tool"] == "trading_set_kill_switch"


def test_paper_cycle_runs_and_is_summarised(tmp_path):
    ctx, _, orchestrator = trading_ctx(tmp_path)

    outcome = run_tool(TOOLS["trading_run_cycle"], ctx, {"symbols": ["aapl"]})

    assert outcome.status == "ok"
    assert orchestrator.cycles == [["AAPL"]]
    result = json.loads(outcome.content)
    assert result["results"][0]["confidence"] == 0.7123
    assert result["results"][0]["order"] == {"status": "accepted"}
    assert result["symbols_without_result"] == []


def test_cycle_defaults_to_the_whole_universe(tmp_path):
    ctx, _, orchestrator = trading_ctx(tmp_path)

    run_tool(TOOLS["trading_run_cycle"], ctx, {})

    assert orchestrator.cycles == [["AAPL", "MSFT"]]


def test_cycle_refuses_symbols_outside_the_universe(tmp_path):
    ctx, _, orchestrator = trading_ctx(tmp_path)

    outcome = run_tool(TOOLS["trading_run_cycle"], ctx, {"symbols": ["GME"]})

    assert outcome.is_error
    assert "not in the configured universe" in outcome.content
    assert orchestrator.cycles == []


@pytest.mark.parametrize(
    "overrides",
    [
        {"trading_mode": "live", "alpaca_paper": False, "enable_live_trading": True},
        {"agent_approval_mode": "strict"},
    ],
)
def test_live_or_strict_cycle_waits_for_the_owner(tmp_path, overrides):
    ctx, _, orchestrator = trading_ctx(tmp_path, **overrides)

    outcome = run_tool(TOOLS["trading_run_cycle"], ctx, {"symbols": ["AAPL"]})

    assert outcome.status == "queued"
    assert orchestrator.cycles == []


def test_view_becomes_an_external_signal_for_the_ensemble(tmp_path):
    ctx, repository, _ = trading_ctx(tmp_path)

    outcome = run_tool(
        TOOLS["trading_submit_view"],
        ctx,
        {"symbol": "msft", "direction": "short", "confidence": 0.6, "reasoning": "Guidance cut and weak breadth."},
    )

    assert outcome.status == "ok"
    signal = repository.signals[0]
    assert signal["symbol"] == "MSFT"
    assert signal["source"] == "general_agent"
    assert signal["score"] == pytest.approx(-0.6)
    assert signal["consumed_at"] is None


def test_view_in_live_mode_waits_for_the_owner(tmp_path):
    ctx, repository, _ = trading_ctx(tmp_path, trading_mode="live", alpaca_paper=False, enable_live_trading=True)

    outcome = run_tool(
        TOOLS["trading_submit_view"],
        ctx,
        {"symbol": "MSFT", "direction": "long", "confidence": 0.9, "reasoning": "Strong earnings beat."},
    )

    assert outcome.status == "queued"
    assert repository.signals == []


def test_there_is_no_tool_that_places_an_order_directly():
    names = set(TOOLS)
    assert not {name for name in names if "order" in name or "buy" in name or "sell" in name}
    assert {name for name in names if name.startswith("trading_")} == {
        "trading_status",
        "trading_recent_activity",
        "trading_analyze_symbol",
        "trading_submit_view",
        "trading_run_cycle",
        "trading_set_kill_switch",
    }


def test_analyze_symbol_returns_indicators_signals_and_backtests(tmp_path):
    ctx, _, orchestrator = trading_ctx(tmp_path)
    index = pd.bdate_range("2024-01-01", periods=420)
    rng = np.random.default_rng(7)
    close = 100.0 * np.exp(np.cumsum(rng.normal(0.0005, 0.01, len(index))))
    raw = pd.DataFrame(
        {
            "open": close * 0.999,
            "high": close * 1.01,
            "low": close * 0.99,
            "close": close,
            "volume": rng.integers(1_000_000, 2_000_000, len(index)).astype(float),
            "symbol": "AAPL",
        },
        index=index,
    )
    history = add_technical_indicators(raw).dropna()
    orchestrator.market_data = SimpleNamespace(fetch_symbol_history=lambda symbol: history.copy())

    outcome = run_tool(TOOLS["trading_analyze_symbol"], ctx, {"symbol": "aapl"})

    assert outcome.status == "ok", outcome.content
    analysis = json.loads(outcome.content)
    assert analysis["symbol"] == "AAPL"
    assert analysis["bars"] == len(history)
    assert analysis["latest"]["close"] == round(float(history["close"].iloc[-1]), 4)
    assert set(analysis["rule_strategy_signals"]) == set(analysis["walk_forward_backtests"])
    assert "sharpe" in analysis["walk_forward_backtests"]["momentum"]
    assert "_" in analysis["market_regime"]


def test_analyze_symbol_reports_missing_data(tmp_path):
    ctx, _, orchestrator = trading_ctx(tmp_path)

    def no_data(symbol: str) -> pd.DataFrame:
        raise ValueError("No data returned for ZZZZ")

    orchestrator.market_data = SimpleNamespace(fetch_symbol_history=no_data)

    outcome = run_tool(TOOLS["trading_analyze_symbol"], ctx, {"symbol": "ZZZZ"})

    assert outcome.is_error
    assert "No market data for ZZZZ" in outcome.content


# ----------------------------------------------------------------------
# Shopify
# ----------------------------------------------------------------------

httpx = pytest.importorskip("httpx")
pytestmark_shopify = pytest.mark.skipif(
    isinstance(httpx, MagicMock), reason="httpx is not installed (stubbed by conftest)"
)

PRODUCT = {
    "id": "gid://shopify/Product/1",
    "title": "Stoneware mug",
    "status": "DRAFT",
    "onlineStoreUrl": None,
    "variants": {"nodes": [{"id": "gid://shopify/ProductVariant/11", "price": "0.00"}]},
}


class FakeShopify:
    """A scripted Admin API: records every GraphQL call and answers by operation name."""

    def __init__(self, product_status: str = "DRAFT") -> None:
        self.product = {**PRODUCT, "status": product_status}
        self.calls: List[Dict[str, Any]] = []
        self.token_requests = 0
        self.headers: List[str | None] = []

    def handler(self, request: "httpx.Request") -> "httpx.Response":
        if request.url.path == "/admin/oauth/access_token":
            self.token_requests += 1
            return httpx.Response(200, json={"access_token": "exchanged-token", "expires_in": 86399})
        self.headers.append(request.headers.get("X-Shopify-Access-Token"))
        body = json.loads(request.content)
        self.calls.append(body)
        query = body["query"]
        if "productCreate" in query:
            return httpx.Response(200, json={"data": {"productCreate": {"product": self.product, "userErrors": []}}})
        if "productVariantsBulkUpdate" in query:
            return httpx.Response(200, json={"data": {"productVariantsBulkUpdate": {"productVariants": [], "userErrors": []}}})
        if "productUpdate" in query:
            status = body["variables"]["product"].get("status")
            if status:
                self.product["status"] = status
            return httpx.Response(200, json={"data": {"productUpdate": {"product": {"id": self.product["id"]}, "userErrors": []}}})
        if "pageCreate" in query:
            return httpx.Response(
                200,
                json={"data": {"pageCreate": {"page": {"id": "gid://shopify/Page/5", "isPublished": False}, "userErrors": []}}},
            )
        if "product(id:" in query:
            return httpx.Response(200, json={"data": {"product": self.product}})
        return httpx.Response(200, json={"data": {"shop": {"name": "Test Shop", "currencyCode": "GBP"}}})


def shopify_ctx(tmp_path, fake: FakeShopify, **overrides: Any) -> ToolContext:
    values = {"shopify_store_domain": "test-shop.myshopify.com", "shopify_admin_token": "static-token"}
    values.update(overrides)
    settings = make_settings(tmp_path, **values)
    resources = AgentResources(settings)
    resources._shopify = ShopifyClient(settings, http=httpx.Client(transport=httpx.MockTransport(fake.handler)))
    return ToolContext(settings=settings, store=AgentStore(settings), resources=resources, task_id="task_s")


def operations(fake: FakeShopify) -> List[str]:
    names = ("productCreate", "productVariantsBulkUpdate", "productUpdate", "pageCreate", "product(id:")
    return [next((name for name in names if name in call["query"]), "other") for call in fake.calls]


@pytest.mark.parametrize(
    "raw, expected",
    [
        ("https://My-Shop.myshopify.com/admin", "my-shop.myshopify.com"),
        ("my-shop", "my-shop.myshopify.com"),
        ("  my-shop.myshopify.com/ ", "my-shop.myshopify.com"),
        ("", ""),
    ],
)
def test_store_domain_is_normalised(raw, expected):
    assert normalise_store_domain(raw) == expected


@pytestmark_shopify
def test_unconnected_store_tells_the_agent_to_ask_the_owner(tmp_path):
    ctx = shopify_ctx(tmp_path, FakeShopify(), shopify_store_domain="", shopify_admin_token="")

    outcome = run_tool(TOOLS["shopify_shop_info"], ctx, {})

    assert outcome.is_error
    assert "request_owner_action" in outcome.content


@pytestmark_shopify
def test_custom_domain_is_rejected_before_any_request(tmp_path):
    fake = FakeShopify()
    ctx = shopify_ctx(tmp_path, fake, shopify_store_domain="www.myshop.com")

    outcome = run_tool(TOOLS["shopify_shop_info"], ctx, {})

    assert outcome.is_error and "myshopify.com" in outcome.content
    assert fake.calls == []


@pytestmark_shopify
def test_product_is_created_as_a_draft_and_priced(tmp_path):
    fake = FakeShopify()
    ctx = shopify_ctx(tmp_path, fake)

    outcome = run_tool(
        TOOLS["shopify_create_product"],
        ctx,
        {"title": "Stoneware mug", "description_html": "<p>Hand glazed.</p>", "price": "24.00", "tags": ["mugs"]},
    )

    assert outcome.status == "ok", outcome.content
    assert operations(fake) == ["productCreate", "productVariantsBulkUpdate", "product(id:"]
    created = fake.calls[0]["variables"]["product"]
    assert created["status"] == "DRAFT"
    assert created["tags"] == ["mugs"]
    priced = fake.calls[1]["variables"]
    assert priced == {
        "productId": "gid://shopify/Product/1",
        "variants": [{"id": "gid://shopify/ProductVariant/11", "price": "24.00"}],
    }
    assert fake.headers == ["static-token"] * 3


@pytestmark_shopify
def test_bad_price_is_rejected_before_any_request(tmp_path):
    fake = FakeShopify()
    ctx = shopify_ctx(tmp_path, fake)

    outcome = run_tool(
        TOOLS["shopify_create_product"], ctx, {"title": "Mug", "description_html": "<p>x</p>", "price": "£24"}
    )

    assert outcome.is_error
    assert fake.calls == []


@pytestmark_shopify
def test_strict_mode_parks_even_draft_creation(tmp_path):
    fake = FakeShopify()
    ctx = shopify_ctx(tmp_path, fake, agent_approval_mode="strict")

    outcome = run_tool(TOOLS["shopify_create_product"], ctx, {"title": "Mug", "description_html": "<p>x</p>"})

    assert outcome.status == "queued"
    assert fake.calls == []


@pytestmark_shopify
def test_draft_product_can_be_edited_unasked(tmp_path):
    fake = FakeShopify(product_status="DRAFT")
    ctx = shopify_ctx(tmp_path, fake)

    outcome = run_tool(TOOLS["shopify_update_product"], ctx, {"product_id": "1", "title": "Better mug"})

    assert outcome.status == "ok", outcome.content
    assert "productUpdate" in operations(fake)
    update = next(call for call in fake.calls if "productUpdate" in call["query"])
    assert update["variables"]["product"] == {"id": "gid://shopify/Product/1", "title": "Better mug"}


@pytestmark_shopify
def test_live_product_edit_waits_for_the_owner(tmp_path):
    fake = FakeShopify(product_status="ACTIVE")
    ctx = shopify_ctx(tmp_path, fake)

    outcome = run_tool(TOOLS["shopify_update_product"], ctx, {"product_id": "1", "price": "19.00"})

    assert outcome.status == "queued"
    assert operations(fake) == ["product(id:"]  # only the status lookup
    assert "ACTIVE" in ctx.store.list_inbox(status="pending")[0]["detail"]


@pytestmark_shopify
def test_publishing_always_waits_for_the_owner(tmp_path):
    fake = FakeShopify()
    ctx = shopify_ctx(tmp_path, fake)

    outcome = run_tool(TOOLS["shopify_set_product_status"], ctx, {"product_id": "1", "status": "ACTIVE"})

    assert outcome.status == "queued"
    assert fake.calls == []
    assert fake.product["status"] == "DRAFT"


@pytestmark_shopify
def test_approved_publish_runs_and_flags_a_missing_storefront_url(tmp_path):
    from app.agent.approvals import decide

    fake = FakeShopify()
    ctx = shopify_ctx(tmp_path, fake)
    parked = run_tool(TOOLS["shopify_set_product_status"], ctx, {"product_id": "1", "status": "ACTIVE"})

    decided = decide(parked.inbox_id, "approve", settings=ctx.settings, store=ctx.store, resources=ctx.resources)

    assert decided["status"] == "executed"
    assert fake.product["status"] == "ACTIVE"
    assert "no Online Store URL" in decided["result"]


@pytestmark_shopify
def test_pages_are_created_unpublished(tmp_path):
    fake = FakeShopify()
    ctx = shopify_ctx(tmp_path, fake)

    outcome = run_tool(TOOLS["shopify_create_page"], ctx, {"title": "Shipping", "body_html": "<p>2 days</p>"})

    assert outcome.status == "ok"
    assert fake.calls[0]["variables"]["page"] == {"title": "Shipping", "body": "<p>2 days</p>", "isPublished": False}


@pytestmark_shopify
def test_app_credentials_are_exchanged_once_and_reused(tmp_path):
    fake = FakeShopify()
    ctx = shopify_ctx(tmp_path, fake, shopify_admin_token="", shopify_client_id="id", shopify_client_secret="secret")

    run_tool(TOOLS["shopify_shop_info"], ctx, {})
    run_tool(TOOLS["shopify_shop_info"], ctx, {})

    assert fake.token_requests == 1
    assert fake.headers == ["exchanged-token", "exchanged-token"]


@pytestmark_shopify
def test_shopify_errors_reach_the_agent_as_readable_messages(tmp_path):
    def handler(request: "httpx.Request") -> "httpx.Response":
        body = json.loads(request.content)
        if "productCreate" in body["query"]:
            return httpx.Response(
                200,
                json={"data": {"productCreate": {"product": None, "userErrors": [{"field": ["title"], "message": "is too long"}]}}},
            )
        return httpx.Response(200, json={"errors": [{"message": "Access denied for shop field"}]})

    settings = make_settings(tmp_path, shopify_store_domain="t.myshopify.com", shopify_admin_token="tok")
    resources = AgentResources(settings)
    resources._shopify = ShopifyClient(settings, http=httpx.Client(transport=httpx.MockTransport(handler)))
    ctx = ToolContext(settings=settings, store=AgentStore(settings), resources=resources)

    user_error = run_tool(TOOLS["shopify_create_product"], ctx, {"title": "Mug", "description_html": "<p>x</p>"})
    graphql_error = run_tool(TOOLS["shopify_shop_info"], ctx, {})

    assert user_error.is_error and "title: is too long" in user_error.content
    assert graphql_error.is_error and "Access denied" in graphql_error.content
