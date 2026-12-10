# Credentials: what each key is for and where to get it

Only the Anthropic credentials are needed to start. Everything else switches on when you add
it. After any change, run:

```bash
python -m app.agent check --online
```

It shows what is connected, what is missing and the fix for each item, without ever printing
a secret. The dashboard's **Setup** panel shows the same list.

All settings go in `.env` (copy `.env.example`). On a hosted platform you can put them in the
host's secret settings instead. Restart the API and worker after changing them.

## Claude (required)

The agent's thinking runs on the Anthropic API. Every task uses paid API usage.

- **On a server:** create an API key at <https://platform.claude.com/settings/keys> and set
  `ANTHROPIC_API_KEY`.
- **On your own computer:** you can run `ant auth login` instead of storing a key.

`check --online` makes one free call to confirm the credentials and the model
(`AGENT_MODEL`). It cannot show whether the account has credit: the first task will.

## Dashboard token (required on a server)

`API_BEARER_TOKEN` protects the API and dashboard. Without it the dashboard is read-only, and
outside `ENVIRONMENT=dev` the API refuses to start. Make one with:

```bash
python -c "import secrets; print(secrets.token_urlsafe(32))"
```

Open the dashboard once with `?token=YOUR_TOKEN`; the browser remembers it. `deploy/install.sh`
generates one for you. Anyone with the token can direct the agent, so keep it private.

## Shopify (optional)

Lets the agent create draft products and unpublished pages, set prices and read orders.
Set `SHOPIFY_STORE_DOMAIN` (the `myshopify.com` address) plus either `SHOPIFY_CLIENT_ID` and
`SHOPIFY_CLIENT_SECRET` (a Dev Dashboard app) or `SHOPIFY_ADMIN_TOKEN` (an existing custom app).
Step by step: [Connecting Shopify](agent.md#connecting-shopify).

## Alpaca (optional)

Set `ALPACA_API_KEY` and `ALPACA_SECRET_KEY`. A free paper-trading account at
<https://alpaca.markets> is enough; keep `ALPACA_PAPER=true`. Without it, trading cycles run
with simulated orders. Going live: [`live_transition.md`](live_transition.md).

## Supabase (optional)

Set `SUPABASE_URL` and `SUPABASE_KEY` to keep trades, predictions and runtime state in a hosted
database. Needed if the API and worker run on different machines; otherwise local files under
`data/` are used.

## DSI forecasts (optional)

Set all three of `DSI_BASE_URL` (https), `DSI_EMAIL` and `DSI_PASSWORD` to add remote NHITS,
TFT and LightGBM forecasts. Without them the ensemble runs on the local models.

## Model integrity (required on a server)

Set `MODEL_HMAC_SECRET` to a long random value so local model files are verified with a secret
of your own rather than the development default. `deploy/install.sh` generates one for you.
