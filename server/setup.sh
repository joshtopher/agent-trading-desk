#!/usr/bin/env bash
# Set up the options desk's trading program on a fresh Ubuntu server. Run it as root:
#
#   curl -fsSL https://raw.githubusercontent.com/joshtopher/agent-trading-desk/main/server/setup.sh -o setup.sh
#   bash setup.sh
#
# It asks for three keys, then starts the program every weekday at 9:15 AM New York time.
# Running it again updates the keys. The program sends paper orders only while the repo
# variable OPTIONS_ORDERS is "on"; until then it practices.
set -euo pipefail

REPO=https://github.com/joshtopher/agent-trading-desk
HOME_DIR=/opt/trader

read -rp "Alpaca options paper key: " KEY
read -rsp "Alpaca options paper secret (hidden): " SECRET; echo
read -rsp "GitHub token for the repo (hidden): " TOKEN; echo

apt-get update -q && apt-get install -yq git curl
id trader >/dev/null 2>&1 || useradd --create-home --home-dir "$HOME_DIR" --shell /usr/sbin/nologin trader

as_trader() { runuser -u trader -- env HOME="$HOME_DIR" PATH="$HOME_DIR/.local/bin:/usr/bin:/bin" "$@"; }

[ -x "$HOME_DIR/.local/bin/uv" ] || as_trader sh -c "curl -LsSf https://astral.sh/uv/install.sh | sh"
[ -d "$HOME_DIR/app" ] || as_trader git clone --quiet "$REPO" "$HOME_DIR/app"

# Only root can read the keys; systemd hands them to the program.
install -m 600 /dev/null /etc/trader.env
printf 'ALPACA_OPTIONS_API_KEY=%s\nALPACA_OPTIONS_SECRET_KEY=%s\nTRADER_GITHUB_TOKEN=%s\n' \
  "$KEY" "$SECRET" "$TOKEN" > /etc/trader.env

cat > /etc/systemd/system/trader.service <<UNIT
[Unit]
Description=Options desk trading program (paper money)
After=network-online.target
Wants=network-online.target

[Service]
User=trader
WorkingDirectory=$HOME_DIR/app
EnvironmentFile=/etc/trader.env
Environment=PATH=$HOME_DIR/.local/bin:/usr/bin:/bin PYTHONUNBUFFERED=1
ExecStartPre=/usr/bin/git pull --quiet --ff-only
ExecStartPre=$HOME_DIR/.local/bin/uv sync --quiet --no-dev --python 3.12
ExecStart=$HOME_DIR/.local/bin/uv run --no-dev python -m trading.options.live.fast_loop --send
Restart=on-failure
RestartSec=30
UNIT

cat > /etc/systemd/system/trader.timer <<UNIT
[Unit]
Description=Start the options desk before the market opens

[Timer]
OnCalendar=Mon..Fri 09:15 America/New_York
Persistent=true

[Install]
WantedBy=timers.target
UNIT

systemctl daemon-reload
systemctl enable --now trader.timer
systemctl start --no-block trader.service
echo "Done. See what it's doing with: journalctl -u trader -f"
