from __future__ import annotations

import threading
import time
from typing import Any, Dict

import httpx

from app.agent.errors import ToolError
from app.config import Settings

_TOKEN_REFRESH_MARGIN_SECONDS = 300.0
_TIMEOUT_SECONDS = 30.0

_NOT_CONNECTED = (
    "Shopify is not connected. The owner has to create the store and an app with Admin API "
    "access, then set SHOPIFY_STORE_DOMAIN and either SHOPIFY_ADMIN_TOKEN or "
    "SHOPIFY_CLIENT_ID + SHOPIFY_CLIENT_SECRET in .env. Use request_owner_action to ask for "
    "this; do not try to work around it."
)


def normalise_store_domain(value: str) -> str:
    domain = value.strip().lower()
    for prefix in ("https://", "http://"):
        if domain.startswith(prefix):
            domain = domain[len(prefix):]
    domain = domain.split("/", 1)[0]
    if domain and "." not in domain:
        domain = f"{domain}.myshopify.com"
    return domain


class ShopifyClient:
    """Minimal GraphQL Admin API client for the owner's own store."""

    def __init__(self, settings: Settings, http: httpx.Client | None = None) -> None:
        self.settings = settings
        self.domain = normalise_store_domain(settings.shopify_store_domain)
        self._http = http or httpx.Client(timeout=_TIMEOUT_SECONDS)
        self._lock = threading.Lock()
        self._token: str | None = None
        self._token_expires_at = 0.0

    @property
    def configured(self) -> bool:
        return self.settings.shopify_configured

    def _require_connection(self) -> None:
        if not self.configured:
            raise ToolError(_NOT_CONNECTED)
        if not self.domain.endswith(".myshopify.com"):
            raise ToolError(
                "SHOPIFY_STORE_DOMAIN must be the store's myshopify.com address "
                f"(for example my-store.myshopify.com), not {self.domain!r}."
            )

    def _access_token(self) -> str:
        static_token = self.settings.shopify_admin_token.strip()
        if static_token:
            return static_token
        with self._lock:
            if self._token and time.monotonic() < self._token_expires_at:
                return self._token
            try:
                response = self._http.post(
                    f"https://{self.domain}/admin/oauth/access_token",
                    data={
                        "grant_type": "client_credentials",
                        "client_id": self.settings.shopify_client_id.strip(),
                        "client_secret": self.settings.shopify_client_secret.strip(),
                    },
                )
            except httpx.HTTPError as exc:
                raise ToolError(f"Could not reach Shopify to sign in: {exc}") from exc
            if response.status_code >= 400:
                raise ToolError(
                    f"Shopify refused the app credentials (HTTP {response.status_code}): "
                    f"{response.text[:300]}"
                )
            payload = response.json()
            token = str(payload.get("access_token") or "")
            if not token:
                raise ToolError("Shopify returned no access token for the app credentials.")
            lifetime = float(payload.get("expires_in") or 3600.0)
            self._token = token
            self._token_expires_at = time.monotonic() + max(60.0, lifetime - _TOKEN_REFRESH_MARGIN_SECONDS)
            return token

    def graphql(self, query: str, variables: Dict[str, Any] | None = None) -> Dict[str, Any]:
        """Run one Admin API operation and return its ``data``. Raises ToolError on any failure."""
        self._require_connection()
        url = f"https://{self.domain}/admin/api/{self.settings.shopify_api_version}/graphql.json"
        try:
            response = self._http.post(
                url,
                json={"query": query, "variables": variables or {}},
                headers={"X-Shopify-Access-Token": self._access_token()},
            )
        except httpx.HTTPError as exc:
            raise ToolError(f"Could not reach Shopify: {exc}") from exc
        if response.status_code == 401 and not self.settings.shopify_admin_token.strip():
            # An exchanged token can be revoked early; drop it so the next call signs in again.
            with self._lock:
                self._token = None
        if response.status_code >= 400:
            raise ToolError(f"Shopify returned HTTP {response.status_code}: {response.text[:300]}")
        payload = response.json()
        errors = payload.get("errors")
        if errors:
            messages = "; ".join(str(error.get("message", error)) for error in errors) if isinstance(errors, list) else str(errors)
            raise ToolError(f"Shopify rejected the request: {messages}")
        return payload.get("data") or {}


def raise_user_errors(result: Dict[str, Any] | None, action: str) -> None:
    """Turn a mutation's ``userErrors`` into a ToolError the model can act on."""
    errors = (result or {}).get("userErrors") or []
    if errors:
        details = "; ".join(
            f"{'.'.join(str(part) for part in (error.get('field') or [])) or 'input'}: {error.get('message')}"
            for error in errors
        )
        raise ToolError(f"Shopify could not {action}: {details}")
