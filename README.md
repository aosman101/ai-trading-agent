# AI Trading Agent

[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue?logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.111-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.3-ee4c2c?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Alpaca](https://img.shields.io/badge/Broker-Alpaca-ffd700?logo=alpaca&logoColor=black)](https://alpaca.markets/)
[![Supabase](https://img.shields.io/badge/Database-Supabase-3ecf8e?logo=supabase&logoColor=white)](https://supabase.com/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

> Autonomous swing trading agent that blends remote DSI forecasts, local sentiment/RL models, rule-based strategies, and external signals into a risk-managed ensemble. Paper-first.

## Architecture

```
Market + News ─▶ Features ─▶ ┌ DSI (NHITS/TFT/LightGBM) ┐
                             ├ FinBERT sentiment        ├─▶ Ensemble ─▶ Adversarial Review
                             ├ PPO / DQN (RL)           │
                             └ External signals         ┘
                                                   └─▶ Risk ─▶ Alpaca ─▶ Supabase/JSONL
                                                        ▲
                                                        └─ Decision Memory
```

## Models

NHITS, TFT, and LightGBM are served remotely by the Deep Stock Insights (DSI) platform — not trained locally.

| Model | Source | Role |
|-------|--------|------|
| NHITS / TFT / LightGBM | DSI | Forecasts, interval hints, directional score |
| FinBERT | Local | News/Reddit sentiment |
| iTransformer | Local (optional) | Secondary forecaster |
| PPO / DQN | Local | RL meta-controllers, dynamically weighted |
| External signals | `/api/signals` | Rate-limited, idempotent user submissions |

## Strategies

Five rule-based strategies compete via live backtest performance: **Momentum**, **Mean Reversion**, **Trend Following**, **Breakout**, **Sentiment**.

## Risk Management

- Deterministic bull/bear/risk review inspired by multi-agent trading desks:
  trades need enough active model agreement before sizing.
- Five-tier portfolio ratings: buy, overweight, hold, underweight, sell.
- Decision memory resolves prior calls against later benchmark-relative returns
  and reflects lessons back into future confidence/risk review.
- ATR-based stops combined with DSI TFT interval width (or stop/target fallback).
- Defaults: 1% risk/trade, 3% daily loss limit, 10% portfolio heat, capped open positions.
- Drawdown- and regime-based weight scaling.
- Bracket orders (stop + target) on every entry, good-till-cancelled so the stop survives overnight.
- One position per symbol: no new entry while a position or working order exists, and at most one entry per symbol per bar.
- Orders are only sent while the exchange is open (`TRADE_ONLY_WHEN_MARKET_OPEN`).
- A held position is closed when the ensemble confidently flips against it (`EXIT_ON_OPPOSING_SIGNAL`).
- Kill switch: `POST /api/kill-switch` (or the dashboard button) stops new orders from the next cycle with no restart. `KILL_SWITCH=true` in `.env` does the same but needs a restart.

## Quick Start

```bash
git clone https://github.com/aosman101/ai-trading-agent.git
cd ai-trading-agent
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
cp .env.example .env   # add Alpaca, Supabase, DSI creds, API_BEARER_TOKEN, MODEL_HMAC_SECRET
```

Run:

```bash
python -m scripts.bootstrap_models                       # FinBERT / PPO / DQN / iTransformer
python -m app.worker                                     # trading loop
uvicorn app.api.server:app --host 0.0.0.0 --port 8000    # API + dashboard
```

Docker: `docker-compose up --build`.

Tests (no GPU or model downloads needed):

```bash
pip install -r requirements-dev.txt
python -m pytest
```

## Configuration

Key `.env` settings (see [`.env.example`](.env.example) for all):

```env
TRADING_MODE=paper            # paper or live
ENABLE_LIVE_TRADING=false     # extra safety gate
ALPACA_PAPER=true
KILL_SWITCH=false
API_BEARER_TOKEN=...          # required outside dev
MODEL_HMAC_SECRET=...         # required outside dev
CORS_ALLOWED_ORIGINS=...
TRADE_ONLY_WHEN_MARKET_OPEN=true
EXIT_ON_OPPOSING_SIGNAL=true
MAX_RISK_PER_TRADE=0.01
MAX_DAILY_LOSS_PCT=0.03
MAX_PORTFOLIO_HEAT=0.10       # cap on total open notional as a fraction of equity
WORKER_POLL_MINUTES=60
UNIVERSE=AAPL,MSFT,NVDA,SPY,QQQ
DECISION_MEMORY_ENABLED=true
DECISION_MEMORY_HOLDING_BARS=5
DSI_BASE_URL=https://...      # HTTPS required outside dev
DSI_EMAIL=...
DSI_PASSWORD=...
```

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET` | `/health`, `/api/status`, `/api/dashboard` | Health + snapshots |
| `GET` | `/api/trades`, `/api/predictions`, `/api/equity` | Activity logs |
| `GET` | `/api/model-weights`, `/api/learning` | Ensemble weights + learning events |
| `GET` | `/api/signals`, `/api/journal` | External signals + trading journal |
| `POST` | `/api/signals` | Submit an external signal |
| `GET` / `POST` | `/api/kill-switch` | Read or set the runtime kill switch (`{"enabled": true, "reason": "..."}`) |

## Project Structure

```
app/
├── api/          # FastAPI server + dashboard
├── backtesting/  # Walk-forward backtester
├── data/         # Market, news, macro, DSI client
├── db/           # Supabase + JSONL fallback
├── ensemble/     # Weighted decision engine
├── execution/    # Alpaca broker
├── models/       # Local model classes
├── risk/         # Sizing + limits
├── rl/           # PPO, DQN, trading env
├── strategies/   # Rule-based strategies
├── training/     # Bootstrap + nightly retrain
└── utils/
tests/  scripts/  docs/  Dockerfile  docker-compose.yml
```

## Decision Flow

1. Fetch OHLCV, compute 30+ indicators, score news/Reddit with FinBERT.
2. Pull DSI forecasts (with fallback observability) and local iTransformer if enabled.
3. Get PPO/DQN actions with dynamic weights; pull recent external signals and market regime.
4. Pick best rule-based strategy via live backtest.
5. Combine via weighted-agreement scoring, then run adversarial review for agreement, strategy, and regime conflicts.
6. Resolve prior decision-memory entries once enough future bars exist, then assess whether similar setups helped or hurt alpha.
7. Convert the result into a five-tier rating and risk flags before sizing.
8. Size with ATR + TFT interval (or DSI stop/target fallback).
9. Gate the order: market open, no existing position or working order in the symbol, no earlier entry on this bar, kill switch off. Close the position instead if the ensemble has flipped against it.
10. Submit an Alpaca GTC bracket order with an idempotent client order id.
11. Log to Supabase (JSONL fallback); retrain local models nightly, scoring candidates on a held-out window of recent bars.

## Safety

- **Paper-first**: live requires `TRADING_MODE=live`, `ENABLE_LIVE_TRADING=true`, `ALPACA_PAPER=false`, and 30 days of paper history.
- **API protection**: set `API_BEARER_TOKEN` and `CORS_ALLOWED_ORIGINS` outside local dev.
- **DSI transport**: HTTPS required outside dev; `dsi_configured` surfaced on health/status.
- **Signal hygiene**: `/api/signals` is rate-limited and idempotent.
- **Model integrity**: HMAC-SHA256 verification on local artifacts (`MODEL_HMAC_SECRET`).
- **Resilience**: SIGTERM/SIGINT graceful shutdown; JSONL fallback when Supabase is down.

## Docs

- [`docs/setup.md`](docs/setup.md) · [`docs/self_learning.md`](docs/self_learning.md) · [`docs/live_transition.md`](docs/live_transition.md) · [`docs/deployment.md`](docs/deployment.md)
