# AI Agent

[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue?logo=python&logoColor=white)](https://www.python.org/)
[![Claude](https://img.shields.io/badge/Agent-Claude-d97757?logo=anthropic&logoColor=white)](https://www.anthropic.com/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.111-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![Shopify](https://img.shields.io/badge/Store-Shopify-7ab55c?logo=shopify&logoColor=white)](https://shopify.dev/)
[![Alpaca](https://img.shields.io/badge/Broker-Alpaca-ffd700?logo=alpaca&logoColor=black)](https://alpaca.markets/)
[![Supabase](https://img.shields.io/badge/Database-Supabase-3ecf8e?logo=supabase&logoColor=white)](https://supabase.com/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

> **A general-purpose income agent.** Give it a goal in plain words. One Claude-driven agent researches the opportunity, builds and runs a Shopify store, writes the plans and copy, keeps a ledger of what each venture earns and costs, and operates a risk-managed swing trading engine. Anything public or involving real money waits for your approval. Paper-first.

**[What it does](#what-it-does)** · **[Try it in 2 minutes](#try-it-in-2-minutes)** · **[How a task runs](#how-a-task-runs)** · **[Run it on a server](#run-it-on-a-server)** · **[Trading engine](#the-trading-engine)** · **[API](#api)** · **[Safety](#safety)**

---

## What it does

Pick a goal. These all work as written:

| You want to… | Tell it |
|---|---|
| 🛍️ Start selling something | `python -m app.agent run "Research three product ideas for my Shopify store and draft the best one"` |
| 🔎 Check a market before you commit | `python -m app.agent run "Is there demand for eco-friendly dog toys in the UK? Who sells them and at what price?"` |
| ✍️ Get the words written | `python -m app.agent run "Write product copy and an About page for my candle store"` |
| 📈 Have a view on a stock | `python -m app.agent run "Analyse NVDA and tell me what the ensemble thinks"` |
| 💷 See where the money is | `python -m app.agent ventures` |

| It can | How |
|--------|-----|
| Research markets, products and prices | Web search and page fetch |
| Build a Shopify store | Draft products, unpublished pages, pricing; reads orders |
| Trade | Analyses tickers, submits its view to the ensemble, runs cycles, engages the kill switch |
| Produce assets | Plans, copy, listings and scripts saved to `artifacts/agent_workspace/`, readable from the dashboard |
| Track results | Ventures with status and next steps; a ledger of real revenue and expenses |
| Ask you | An inbox for approvals and for things only you can do (accounts, payments, credentials) |

**Runs without asking:** reading, research, writing files, store drafts, paper trading.
**Waits in your inbox:** publishing or editing anything shoppers can see, any live-trading action, releasing the kill switch. `AGENT_APPROVAL_MODE=strict` makes every outside change wait.

The agent cannot spend money, open accounts or place an order directly: orders only come from the trading engine's own cycle, with every risk limit applied. It cannot promise income, and it is told to say so. More in [`docs/agent.md`](docs/agent.md).

## Try it in 2 minutes

```bash
git clone https://github.com/aosman101/ai-trading-agent.git && cd ai-trading-agent
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
ant auth login                 # sign in to Anthropic (or put ANTHROPIC_API_KEY in .env)
python -m app.agent check --online
```

`check` tells you what is connected, what is missing and the exact fix for each. Nothing else is required to start: Shopify, Alpaca, Supabase and DSI each switch on when you add their keys.

<details>
<summary><b>What <code>check</code> prints</b></summary>

```
Setup check, including a free test call to Anthropic...

  [ ok ] Claude (Anthropic API)
         Anthropic accepted the credentials and the model is available ...
  [warn] Dashboard access (API_BEARER_TOKEN)
         Not set: the dashboard can show the agent's work but cannot start tasks or approve anything.
         Fix: Set API_BEARER_TOKEN in .env to a long random value ...
  [ -- ] Shopify store
         Not connected: the agent can research and write store copy, but not create drafts.
         To set up: Set SHOPIFY_STORE_DOMAIN plus either SHOPIFY_ADMIN_TOKEN, or ...
  [ -- ] Broker (Alpaca)
         Not connected: trading cycles run with simulated orders.
  ...

Ready: the agent can run tasks. Items marked -- are optional.
```

It reports whether each secret is set, never its value. It exits non-zero until the agent can run, so scripts can use it. Without `--online` it only reads settings and disk; `--online` makes one free call to confirm the Anthropic credentials. The dashboard shows the same list in its **Setup** panel.
</details>

<details>
<summary><b>Every command</b></summary>

```bash
python -m app.agent run "..."          # give it a task
python -m app.agent tasks [-v]         # recent tasks; -v shows each step and the final report
python -m app.agent inbox [--all]      # what is waiting for you
python -m app.agent approve req_...    # run a parked action   (--note "..." for the agent)
python -m app.agent reject  req_...    # turn it down
python -m app.agent done    req_...    # you did the thing it asked you to do
python -m app.agent ventures           # ventures and money in/out
python -m app.agent check [--online]   # what is connected and what is missing

python -m app.worker                   # trading loop (+ AGENT_DAILY_GOAL if set)
uvicorn app.api.server:app --port 8000 # API + dashboard at http://localhost:8000
```
</details>

## How a task runs

```mermaid
flowchart LR
    You(["You: a goal"]) --> Agent["Claude agent loop"]
    Agent -->|research, write, draft| Tools["Tools: web, files, Shopify drafts, ensemble, ledger"]
    Tools --> Agent
    Agent -->|public or real money| Inbox[["Your inbox"]]
    Inbox -->|approve| Run["Action runs"]
    Inbox -->|reject or done| Agent
    Agent --> Report(["Final report + files + ventures"])
```

- **Stops are safe.** Running tasks and approved actions send a heartbeat. If the server or worker dies mid-task, the next start marks the task `interrupted`. An action that was mid-run is marked `failed` with a note that its outcome is unknown, so it is never assumed to have happened or approved twice blind.
- **One cycle at a time.** A cross-process lock keeps the API, worker and CLI from running the same trading cycle together.
- **Notes carry over.** A note on an inbox decision is shown to the agent next time it checks its inbox, which is how a later task picks up where an earlier one stopped.

## Run it on a server

The agent is meant to run all day on a small cloud server (Ubuntu or Debian). One script installs Docker, asks for your Anthropic key (input hidden), writes `.env` with paper trading on and generated `API_BEARER_TOKEN` / `MODEL_HMAC_SECRET`, builds, starts and runs `check`:

```bash
git clone https://github.com/aosman101/ai-trading-agent.git && cd ai-trading-agent
bash deploy/install.sh                            # dashboard on the server's localhost only
DOMAIN=agent.example.com bash deploy/install.sh   # also serve it over HTTPS with Caddy
```

It is safe to run again: it updates the code, keeps an existing `.env` and restarts. At the end it prints the dashboard link.

<details>
<summary><b>Opening the dashboard</b></summary>

- **With `DOMAIN`:** point the domain's DNS A record at the server and open ports 80 and 443. Caddy ([`deploy/Caddyfile`](deploy/Caddyfile)) gets and renews the certificate. Browse to `https://DOMAIN/?token=YOUR_TOKEN`.
- **Without `DOMAIN`:** tunnel from your own computer: `ssh -L 8000:localhost:8000 you@SERVER_IP`, then browse to `http://localhost:8000/?token=YOUR_TOKEN`.

The token is saved in your browser after the first visit. Keep the link private: the token controls the agent.
</details>

<details>
<summary><b>Docker by hand</b></summary>

```bash
docker compose up -d --build                      # api + worker
docker compose --profile https up -d --build      # + Caddy for HTTPS (needs DOMAIN in .env)
docker compose exec api python -m app.agent check --online
```

Server sizing and hardening: [`docs/deployment.md`](docs/deployment.md). Getting each key: [`docs/credentials.md`](docs/credentials.md).
</details>

### The dashboard

`uvicorn app.api.server:app` serves it at `/`. Panels: give a task, task steps and reports, the inbox with approve/reject buttons, ventures and the ledger, **Agent files** (read anything the agent wrote), **Setup** (the `check` list), plus the trading equity curve, trades, model weights and kill switch.

## The trading engine

One of the agent's capabilities, and it also runs on its own through `python -m app.worker`.

```mermaid
flowchart LR
    Data["Market + news"] --> F["Features"]
    F --> DSI["DSI: NHITS / TFT / LightGBM"]
    F --> FB["FinBERT sentiment"]
    F --> RL["PPO / DQN"]
    Ext["External signals"] --> E
    DSI --> E["Ensemble"]
    FB --> E
    RL --> E
    E --> Rev["Adversarial review"] --> Risk["Risk sizing"] --> Alp["Alpaca"] --> Log["Supabase / JSONL"]
    Log --> Mem["Decision memory"] --> Rev
```

<details>
<summary><b>Models and strategies</b></summary>

NHITS, TFT and LightGBM are served remotely by the Deep Stock Insights (DSI) platform, not trained locally.

| Model | Source | Role |
|-------|--------|------|
| NHITS / TFT / LightGBM | DSI | Forecasts, interval hints, directional score |
| FinBERT | Local | News/Reddit sentiment |
| iTransformer | Local (optional) | Secondary forecaster |
| PPO / DQN | Local | RL meta-controllers, dynamically weighted |
| External signals | `/api/signals` | Rate-limited, idempotent user submissions |

Five rule-based strategies compete via live backtest performance: **Momentum**, **Mean Reversion**, **Trend Following**, **Breakout**, **Sentiment**.
</details>

<details>
<summary><b>Risk management</b></summary>

- Deterministic bull/bear/risk review: trades need enough active model agreement before sizing.
- Five-tier portfolio ratings: buy, overweight, hold, underweight, sell.
- Decision memory resolves prior calls against later benchmark-relative returns and feeds lessons back into confidence and risk review.
- ATR-based stops combined with DSI TFT interval width (or stop/target fallback).
- Defaults: 1% risk/trade, 3% daily loss limit, 10% portfolio heat, capped open positions.
- Drawdown- and regime-based weight scaling.
- Bracket orders (stop + target) on every entry, good-till-cancelled so the stop survives overnight.
- One position per symbol: no new entry while a position or working order exists, and at most one entry per symbol per bar.
- Orders are only sent while the exchange is open (`TRADE_ONLY_WHEN_MARKET_OPEN`).
- A held position is closed when the ensemble confidently flips against it (`EXIT_ON_OPPOSING_SIGNAL`).
- Kill switch: `POST /api/kill-switch` (or the dashboard button) stops new orders from the next cycle with no restart. `KILL_SWITCH=true` in `.env` does the same but needs a restart.
</details>

<details>
<summary><b>Decision flow, step by step</b></summary>

1. Fetch OHLCV, compute 30+ indicators, score news/Reddit with FinBERT.
2. Pull DSI forecasts (with fallback observability) and local iTransformer if enabled.
3. Get PPO/DQN actions with dynamic weights; pull recent external signals and market regime.
4. Pick the best rule-based strategy via live backtest.
5. Combine via weighted-agreement scoring, then run adversarial review for agreement, strategy and regime conflicts.
6. Resolve prior decision-memory entries once enough future bars exist, then assess whether similar setups helped or hurt alpha.
7. Convert the result into a five-tier rating and risk flags before sizing.
8. Size with ATR + TFT interval (or DSI stop/target fallback).
9. Gate the order: market open, no existing position or working order in the symbol, no earlier entry on this bar, kill switch off. Close the position instead if the ensemble has flipped against it.
10. Submit an Alpaca GTC bracket order with an idempotent client order id.
11. Log to Supabase (JSONL fallback); retrain local models nightly, scoring candidates on a held-out window of recent bars.

Trading models: `python -m scripts.bootstrap_models` (FinBERT / PPO / DQN / iTransformer).
</details>

## Configuration

Everything is in `.env` (see [`.env.example`](.env.example) for all of it). `python -m app.agent check` tells you which of these matter for what you want to do.

<details>
<summary><b>Key settings</b></summary>

```env
# Agent
ANTHROPIC_API_KEY=...         # or `ant auth login` on your own computer
AGENT_APPROVAL_MODE=standard  # strict = every outside change waits for you
AGENT_DAILY_GOAL=...          # optional: the worker gives the agent this goal once a day
SHOPIFY_STORE_DOMAIN=...      # plus Shopify credentials, to let it build the store

# API and dashboard
API_BEARER_TOKEN=...          # required outside dev, and for the agent's POST endpoints
CORS_ALLOWED_ORIGINS=...

# Trading
TRADING_MODE=paper            # paper or live
ENABLE_LIVE_TRADING=false     # extra safety gate
ALPACA_PAPER=true
KILL_SWITCH=false
MODEL_HMAC_SECRET=...         # required outside dev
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
</details>

## API

<details>
<summary><b>Agent endpoints</b></summary>

| Method | Endpoint | Description |
|--------|----------|-------------|
| `POST` | `/api/agent/tasks` | Give the agent a task (`{"goal": "..."}`); runs in the background |
| `GET` | `/api/agent/tasks`, `/api/agent/tasks/{id}` | Task status, steps and final report |
| `GET` | `/api/agent/inbox`, `/api/agent/ventures` | What is waiting for you; ventures and ledger |
| `POST` | `/api/agent/inbox/{id}` | Decide an inbox item (`{"decision": "approve" \| "reject" \| "done"}`) |
| `GET` | `/api/agent/setup?online=true` | The `check` list as JSON; never returns secret values |
| `GET` | `/api/agent/files` | Files the agent has written |
| `GET` | `/api/agent/files/content?path=...` | One file's text; paths outside the workspace are refused |

The agent's endpoints need `API_BEARER_TOKEN` to be set, even in dev.

```bash
curl -X POST localhost:8000/api/agent/tasks \
  -H "Authorization: Bearer $API_BEARER_TOKEN" -H "Content-Type: application/json" \
  -d '{"goal": "Find three print-on-demand niches with low competition"}'
```
</details>

<details>
<summary><b>Trading endpoints</b></summary>

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET` | `/health`, `/api/status`, `/api/dashboard` | Health + snapshots |
| `GET` | `/api/trades`, `/api/predictions`, `/api/equity` | Activity logs |
| `GET` | `/api/model-weights`, `/api/learning` | Ensemble weights + learning events |
| `GET` | `/api/signals`, `/api/journal` | External signals + trading journal |
| `POST` | `/api/signals` | Submit an external signal |
| `GET` / `POST` | `/api/kill-switch` | Read or set the runtime kill switch (`{"enabled": true, "reason": "..."}`) |
</details>

## Safety

- **Approval before anything public or real-money**: see [What it does](#what-it-does).
- **Paper-first**: live trading needs `TRADING_MODE=live`, `ENABLE_LIVE_TRADING=true`, `ALPACA_PAPER=false`, and 30 days of paper history.
- **API protection**: set `API_BEARER_TOKEN` and `CORS_ALLOWED_ORIGINS` outside local dev.
- **Secrets stay secret**: `check`, the setup endpoint and the install script report whether a key is set, never its value.
- **Workspace sandbox**: the agent and the files API only read and write inside `artifacts/agent_workspace/`.
- **DSI transport**: HTTPS required outside dev; `dsi_configured` surfaced on health/status.
- **Signal hygiene**: `/api/signals` is rate-limited and idempotent.
- **Model integrity**: HMAC-SHA256 verification on local artifacts (`MODEL_HMAC_SECRET`).
- **Resilience**: graceful SIGTERM/SIGINT shutdown, crash recovery for tasks and actions, JSONL fallback when Supabase is down.

## Development

```bash
pip install -r requirements-dev.txt
python -m pytest            # no GPU, model downloads or API keys needed
```

<details>
<summary><b>Project structure</b></summary>

```
app/
├── agent/        # General agent: Claude loop, tools, inbox, ventures, setup check, CLI
├── api/          # FastAPI server
├── dashboard/    # The web dashboard
├── backtesting/  # Walk-forward backtester
├── data/         # Market, news, DSI client
├── db/           # Supabase + JSONL fallback
├── ensemble/     # Weighted decision engine
├── execution/    # Alpaca broker
├── models/       # Local model classes
├── risk/         # Sizing + limits
├── rl/           # PPO, DQN, trading env
├── strategies/   # Rule-based strategies
├── training/     # Bootstrap + nightly retrain
└── utils/
deploy/           # install.sh + Caddyfile for a cloud server
tests/  scripts/  docs/  Dockerfile  docker-compose.yml
```
</details>

## Docs

[`docs/agent.md`](docs/agent.md) · [`docs/credentials.md`](docs/credentials.md) · [`docs/setup.md`](docs/setup.md) · [`docs/deployment.md`](docs/deployment.md) · [`docs/self_learning.md`](docs/self_learning.md) · [`docs/live_transition.md`](docs/live_transition.md)
