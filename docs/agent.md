# The general agent

The agent is a Claude tool loop (`app/agent/core.py`) that works towards a goal you give it in
plain words. It decides what to do; the tools in `app/agent/tools/` do it; you approve anything
that matters.

## Setup

1. `pip install -r requirements.txt` (adds the `anthropic` SDK).
2. Sign in to Anthropic: `ant auth login`, or put `ANTHROPIC_API_KEY` in `.env`.
   Every task costs API usage. The command line prints the tokens each task used.
3. Optional: connect a Shopify store (below).

## Giving it work

```bash
python -m app.agent run "Review how trading went this week and tell me what you would change"
python -m app.agent run "Find five low-cost digital products I could sell, with evidence"
python -m app.agent tasks -v     # past tasks, their steps and reports
```

Or use the dashboard (`uvicorn app.api.server:app`): type a task, read the report, decide the
inbox. Starting tasks and deciding inbox items over HTTP needs `API_BEARER_TOKEN` to be set,
because without one any web page open in your browser could reach the local API.

To have it work unattended, set `AGENT_DAILY_GOAL` (for example "Review every venture and the
trading engine, advance the next steps, and report") and run `python -m app.worker`. It runs
once a day at `AGENT_DAILY_GOAL_HOUR` (in `TIMEZONE`).

## What it can and cannot do

| Area | Runs unasked | Waits for you |
|------|--------------|---------------|
| Research | Web search, page fetch, ticker analysis | |
| Files | Write and read in `artifacts/agent_workspace/` | |
| Ventures | Create and update ventures, record real revenue and expenses | |
| Trading (paper) | Submit a view to the ensemble, run a cycle, engage the kill switch | Release the kill switch |
| Trading (live) | Read status, engage the kill switch | Submit a view, run a cycle, release the kill switch |
| Shopify | Read store, products, orders; create draft products and unpublished pages; edit drafts | Publish, unpublish or archive a product; edit a live product |

`AGENT_APPROVAL_MODE=strict` moves every Shopify write and every trading action into the
"waits for you" column. `AGENT_AUTO_APPROVE` lists tool names you pre-approve.

There is deliberately no tool that places an order, spends money, opens an account or enters
credentials. Orders only come from the trading engine's cycle, after its sizing, stop,
exposure and kill-switch checks. When a step needs you (create the store, pay for a plan, add
a payment provider), the agent files it in your inbox with the steps.

## The inbox

```bash
python -m app.agent inbox                    # pending items
python -m app.agent approve req_1a2b3c4d     # runs the parked call now, once
python -m app.agent reject req_1a2b3c4d --note "Price is too low"
python -m app.agent done req_5e6f7a8b --note "Store created"
```

An approved call runs exactly as it was requested. The agent sees your notes and the results
the next time it checks its inbox, which is how a later task picks up where this one stopped.

## Memory between tasks

Each task starts fresh. What carries over is what was written down: ventures and their next
steps, the workspace files, and the inbox. All of it lives in `artifacts/data/agent/` and
`artifacts/agent_workspace/` on this machine (not in Supabase).

## Connecting Shopify

You create and pay for the store; the agent cannot. Then give it Admin API access:

- **Dev Dashboard app (current Shopify method):** create an app in the Shopify Dev Dashboard
  in the same organisation as the store, install it on the store, and set
  `SHOPIFY_CLIENT_ID` and `SHOPIFY_CLIENT_SECRET`. Tokens are exchanged and refreshed
  automatically.
- **Existing custom app:** set `SHOPIFY_ADMIN_TOKEN` to its Admin API access token.

Set `SHOPIFY_STORE_DOMAIN` to the store's `myshopify.com` address. Scopes the tools use:
`read_products`, `write_products`, `read_orders`, `write_content`. Order reads return totals
and line items only, never customer details.

## Cost and limits

- `AGENT_MODEL` (default `claude-opus-5-5`) and `AGENT_EFFORT` (default `high`) set quality
  against cost. `medium` is cheaper and usually fine for routine reviews.
- The system prompt and tool list are cached between requests, so repeated turns in a task
  pay a fraction of the price for them.
- `AGENT_MAX_TURNS` stops a runaway task. `AGENT_WEB_TOOLS=false` switches web research off.
- If Anthropic's safety classifiers decline a request, it is retried on Anthropic's
  recommended fallback model (`AGENT_REFUSAL_FALLBACK=false` turns that off).

## What to expect

The agent is told to be honest about money: no guaranteed or typical profits, estimates with
their assumptions, losses reported as plainly as wins. Most income ideas earn little, and
trading can lose money. Paper-trading results are not evidence that live trading will profit.
It will not write fake reviews, make false product claims, spam, infringe trademarks or
copyright, manipulate markets, or work around a risk limit.
