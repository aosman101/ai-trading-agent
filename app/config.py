from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import List

from pydantic import AliasChoices, Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    environment: str = "dev"
    log_level: str = "INFO"
    timezone: str = "UTC"

    app_host: str = "0.0.0.0"
    app_port: int = 8000
    api_bearer_token: str = ""
    cors_allowed_origins: str = ""

    trading_mode: str = "paper"
    enable_live_trading: bool = False
    allow_model_autopromotion: bool = False
    allow_shorting: bool = False
    kill_switch: bool = False
    # Entries and exits are only sent while the exchange is open. Orders sent
    # while it is closed queue up unseen and all fill together at the next open.
    trade_only_when_market_open: bool = True
    # Close an open position when the ensemble confidently flips against it.
    exit_on_opposing_signal: bool = True

    universe: str = "AAPL,MSFT,NVDA,SPY,QQQ"
    benchmark_symbol: str = "SPY"
    lookback_years: int = 5
    bar_interval: str = "1d"
    worker_poll_minutes: int = 60
    market_data_cache_seconds: int = 600
    paper_equity_fallback: float = 100_000.0

    # Local iTransformer forecaster. The old N_HITS_* env names still work.
    forecast_horizon: int = 12
    forecast_input_size: int = Field(
        default=120, validation_alias=AliasChoices("forecast_input_size", "n_hits_input_size")
    )
    forecast_max_steps: int = Field(
        default=400, validation_alias=AliasChoices("forecast_max_steps", "n_hits_max_steps")
    )

    min_confidence_to_trade: float = 0.55
    min_active_model_signals: int = 2
    min_directional_agreement: float = 0.60
    decision_memory_enabled: bool = True
    decision_memory_holding_bars: int = 5
    decision_memory_min_samples: int = 3
    decision_memory_alpha_threshold: float = 0.005
    decision_memory_context_limit: int = 8
    max_risk_per_trade: float = 0.01
    max_daily_loss_pct: float = 0.03
    # Total loss if every open stop is hit, as a share of equity (risk, not value).
    max_portfolio_heat: float = 0.10
    # Value limits: one position, and all positions together, as a share of equity.
    max_position_pct: float = 0.20
    max_gross_exposure: float = 1.0
    max_open_positions: int = 6
    default_stop_atr_multiplier: float = 1.5
    default_rr_multiplier: float = 2.0

    min_sharpe_to_deploy: float = 1.0
    max_drawdown_to_deploy: float = 0.15
    min_win_rate_to_deploy: float = 0.52
    min_total_return_to_deploy: float = 0.05

    fee_bps: float = 5.0
    slippage_bps: float = 2.0

    artifacts_dir: str = "artifacts"
    model_dir: str = "artifacts/models"
    data_dir: str = "artifacts/data"

    alpaca_api_key: str = ""
    alpaca_secret_key: str = ""
    alpaca_paper: bool = True

    supabase_url: str = ""
    supabase_key: str = ""

    alpha_vantage_api_key: str = ""
    reddit_client_id: str = ""
    reddit_client_secret: str = ""
    reddit_user_agent: str = "trade-agent"
    news_rss_urls: str = (
        "https://feeds.finance.yahoo.com/rss/2.0/headline?s={symbol}&region=US&lang=en-US"
    )

    dsi_base_url: str = ""
    dsi_email: str = ""
    dsi_password: str = ""

    finbert_model_name: str = "ProsusAI/finbert"
    hf_device: str = "cpu"
    model_hmac_secret: str = ""

    # --- General agent (app/agent) ---
    # Leave ANTHROPIC_API_KEY blank to use the SDK's own credential lookup
    # (environment variables or an `ant auth login` profile).
    anthropic_api_key: str = ""
    agent_model: str = "claude-opus-5-5"
    agent_effort: str = "high"
    # Runaway guards, not targets: one task ends after this many model turns.
    agent_max_turns: int = 60
    agent_max_tokens: int = 32_000
    agent_web_tools: bool = True
    # Retry a request the model's safety classifiers declined on Anthropic's
    # recommended fallback model.
    agent_refusal_fallback: bool = True
    # standard: drafts and paper trading run unasked; anything public, live or
    #           hard to undo waits in the owner inbox.
    # strict:   every change outside this machine waits in the owner inbox.
    agent_approval_mode: str = "standard"
    # Tool names the owner has pre-approved, comma separated.
    agent_auto_approve: str = ""
    agent_workspace_dir: str = "artifacts/agent_workspace"
    # A standing goal the worker runs once a day. Blank switches it off.
    agent_daily_goal: str = ""
    agent_daily_goal_hour: int = 7

    shopify_store_domain: str = ""
    # Either a long-lived Admin API token, or a Dev Dashboard app's client id
    # and secret (exchanged for 24-hour tokens automatically).
    shopify_admin_token: str = ""
    shopify_client_id: str = ""
    shopify_client_secret: str = ""
    shopify_api_version: str = "2026-10"

    model_performance_window: int = 100
    strategy_performance_window: int = 60
    paper_days_required: int = 30
    model_performance_lookback: int = 120
    worker_heartbeat_tolerance_minutes: int = 90
    backtest_min_history_bars: int = 252
    backtest_test_window_bars: int = 63

    @field_validator("trading_mode")
    @classmethod
    def validate_trading_mode(cls, value: str) -> str:
        allowed = {"paper", "live"}
        value = value.lower().strip()
        if value not in allowed:
            raise ValueError(f"trading_mode must be one of {sorted(allowed)}")
        return value

    @field_validator("bar_interval")
    @classmethod
    def validate_bar_interval(cls, value: str) -> str:
        allowed = {"1m", "2m", "5m", "15m", "30m", "60m", "90m", "1h", "1d", "5d", "1wk", "1mo", "3mo"}
        value = value.strip().lower()
        if value not in allowed:
            raise ValueError(f"bar_interval must be one of {sorted(allowed)}")
        return value

    @field_validator("agent_approval_mode")
    @classmethod
    def validate_agent_approval_mode(cls, value: str) -> str:
        allowed = {"standard", "strict"}
        value = value.lower().strip()
        if value not in allowed:
            raise ValueError(f"agent_approval_mode must be one of {sorted(allowed)}")
        return value

    @field_validator("agent_effort")
    @classmethod
    def validate_agent_effort(cls, value: str) -> str:
        allowed = {"low", "medium", "high", "xhigh", "max"}
        value = value.lower().strip()
        if value not in allowed:
            raise ValueError(f"agent_effort must be one of {sorted(allowed)}")
        return value

    @property
    def agent_auto_approved_tools(self) -> frozenset[str]:
        return frozenset(token.strip() for token in self.agent_auto_approve.split(",") if token.strip())

    @property
    def agent_workspace_path(self) -> Path:
        path = Path(self.agent_workspace_dir)
        path.mkdir(parents=True, exist_ok=True)
        return path

    @property
    def shopify_configured(self) -> bool:
        if not self.shopify_store_domain.strip():
            return False
        return bool(
            self.shopify_admin_token.strip()
            or (self.shopify_client_id.strip() and self.shopify_client_secret.strip())
        )

    @property
    def symbols(self) -> List[str]:
        return [token.strip().upper() for token in self.universe.split(",") if token.strip()]

    @property
    def dsi_configured(self) -> bool:
        return all(value.strip() for value in (self.dsi_base_url, self.dsi_email, self.dsi_password))

    @property
    def configured_cors_origins(self) -> List[str]:
        configured = [token.strip() for token in self.cors_allowed_origins.split(",") if token.strip()]
        if configured:
            return configured
        if self.environment == "dev":
            return ["*"]
        return []

    @property
    def model_path(self) -> Path:
        path = Path(self.model_dir)
        path.mkdir(parents=True, exist_ok=True)
        return path

    @property
    def data_path(self) -> Path:
        path = Path(self.data_dir)
        path.mkdir(parents=True, exist_ok=True)
        return path

    def validate_runtime_configuration(self, *, component: str | None = None) -> None:
        dsi_values = [self.dsi_base_url, self.dsi_email, self.dsi_password]
        configured_dsi_values = [bool(value.strip()) for value in dsi_values]
        if any(configured_dsi_values) and not all(configured_dsi_values) and self.environment != "dev":
            raise ValueError("DSI configuration must include DSI_BASE_URL, DSI_EMAIL, and DSI_PASSWORD together")
        if (
            self.environment != "dev"
            and self.dsi_base_url.strip()
            and not self.dsi_base_url.strip().lower().startswith("https://")
        ):
            raise ValueError("DSI_BASE_URL must use https outside dev")

        if self.trading_mode == "paper" and not self.alpaca_paper:
            raise ValueError("TRADING_MODE=paper requires ALPACA_PAPER=true")

        if self.trading_mode == "live":
            if self.alpaca_paper:
                raise ValueError("TRADING_MODE=live requires ALPACA_PAPER=false")
            if not self.enable_live_trading:
                raise ValueError("TRADING_MODE=live requires ENABLE_LIVE_TRADING=true")

        if component == "api" and self.environment != "dev" and not self.api_bearer_token.strip():
            raise ValueError("API_BEARER_TOKEN must be set when ENVIRONMENT is not dev")


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
