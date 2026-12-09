#!/usr/bin/env bash
# Install the agent on a fresh Ubuntu or Debian server with Docker.
#
#   bash deploy/install.sh                          # from a clone of the repository
#   DOMAIN=agent.example.com bash deploy/install.sh # also serve the dashboard over HTTPS
#
# Safe to run again: it updates the code, keeps an existing .env and restarts.
# It never prints your keys. Without DOMAIN the dashboard listens on the
# server's localhost only; open it through an SSH tunnel (see the last lines).
set -euo pipefail

REPO_URL="${REPO_URL:-https://github.com/aosman101/ai-trading-agent.git}"
DOMAIN="${DOMAIN:-}"

say() { printf '\n==> %s\n' "$*"; }
fail() { printf '\nError: %s\n' "$*" >&2; exit 1; }

# Prompts read from the terminal even when this script arrives through a pipe.
ask_secret() {
  local prompt="$1" answer=""
  if [ -r /dev/tty ]; then
    printf '%s' "$prompt" > /dev/tty
    IFS= read -rs answer < /dev/tty || true
    printf '\n' > /dev/tty
  fi
  printf '%s' "$answer"
}

random_token() { od -An -N32 -tx1 /dev/urandom | tr -d ' \n'; }

# Set KEY=VALUE in .env, replacing an existing line or adding one. The value
# is passed through the environment, so no characters in it need escaping.
set_env() {
  local key="$1" value="$2" file=".env" tmp
  tmp="$(mktemp)"
  KEY="$key" VALUE="$value" awk '
    BEGIN { key = ENVIRON["KEY"]; value = ENVIRON["VALUE"]; done = 0 }
    index($0, key "=") == 1 { if (!done) { print key "=" value; done = 1 }; next }
    { print }
    END { if (!done) print key "=" value }
  ' "$file" > "$tmp"
  cat "$tmp" > "$file"
  rm -f "$tmp"
}

env_value() { grep -E "^$1=" .env | tail -n 1 | cut -d= -f2- || true; }

[ "$(uname -s)" = "Linux" ] || fail "run this on the Linux server, not on your own computer."
command -v sudo > /dev/null || fail "sudo is needed."

# --- Docker ---------------------------------------------------------------
if ! command -v docker > /dev/null; then
  say "Installing Docker (official convenience script from get.docker.com)"
  curl -fsSL https://get.docker.com | sudo sh
fi
sudo docker compose version > /dev/null 2>&1 || fail "Docker Compose v2 is missing; install the docker-compose-plugin package."
command -v git > /dev/null || { say "Installing git"; sudo apt-get update -y && sudo apt-get install -y git; }

# --- Code -----------------------------------------------------------------
if [ -f docker-compose.yml ] && [ -f app/agent/cli.py ]; then
  APP_DIR="$(pwd)"
elif [ -f ../docker-compose.yml ] && [ -f ../app/agent/cli.py ]; then
  APP_DIR="$(cd .. && pwd)"
else
  APP_DIR="${APP_DIR:-$HOME/ai-trading-agent}"
  if [ ! -d "$APP_DIR/.git" ]; then
    say "Downloading the code to $APP_DIR"
    git clone "$REPO_URL" "$APP_DIR"
  fi
fi
cd "$APP_DIR"
if [ -d .git ]; then
  say "Updating the code"
  git pull --ff-only || echo "Could not fast-forward; keeping the current code."
fi

# --- Settings -------------------------------------------------------------
if [ ! -f .env ]; then
  say "Creating .env (paper trading, approvals on)"
  cp .env.example .env
  chmod 600 .env
  set_env ENVIRONMENT production
  set_env TRADING_MODE paper
  set_env ENABLE_LIVE_TRADING false
  set_env ALPACA_PAPER true
fi
[ -n "$(env_value API_BEARER_TOKEN)" ] || set_env API_BEARER_TOKEN "$(random_token)"
[ -n "$(env_value MODEL_HMAC_SECRET)" ] || set_env MODEL_HMAC_SECRET "$(random_token)"

if [ -z "$(env_value ANTHROPIC_API_KEY)" ]; then
  echo
  echo "The agent needs an Anthropic API key: https://platform.claude.com/settings/keys"
  key="$(ask_secret 'Paste it here (input is hidden; press Enter to add it later): ')"
  [ -n "$key" ] && set_env ANTHROPIC_API_KEY "$key"
  unset key
fi

if [ -n "$DOMAIN" ]; then
  set_env DOMAIN "$DOMAIN"
  set_env API_BIND 127.0.0.1
  PROFILE=(--profile https)
else
  PROFILE=()
fi
mkdir -p artifacts

# --- Start ----------------------------------------------------------------
say "Building and starting (the first build downloads the model stack and takes a while)"
sudo docker compose ${PROFILE[@]+"${PROFILE[@]}"} up -d --build

say "Checking the setup"
for _ in $(seq 1 30); do
  sudo docker compose exec -T api python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/', timeout=3)" > /dev/null 2>&1 && break
  sleep 2
done
sudo docker compose exec -T api python -m app.agent check --online || true

TOKEN="$(env_value API_BEARER_TOKEN)"
echo
echo "Done. The agent's settings are in $APP_DIR/.env (edit with: nano $APP_DIR/.env,"
echo "then restart with: cd $APP_DIR && sudo docker compose ${PROFILE[*]+${PROFILE[*]}} up -d)."
echo
if [ -n "$DOMAIN" ]; then
  echo "Open the dashboard: https://$DOMAIN/?token=$TOKEN"
else
  echo "Open the dashboard from your own computer through an SSH tunnel:"
  echo "  ssh -L 8000:localhost:8000 $(whoami)@YOUR_SERVER_IP"
  echo "  then browse to http://localhost:8000/?token=$TOKEN"
fi
echo "Keep that link private: the token controls the agent."
