#!/usr/bin/env bash
# Installs (or updates) the autobot on an Ubuntu/Debian server, x86-64 or ARM.
# Normally run for you by deploy/push_to_server.ps1:
#     sudo bash setup_server.sh --code /tmp/autobot_code.tgz [--state /tmp/autobot_state.tgz]
#                                [--env /tmp/autobot.env] [--tailscale]
# Safe to re-run: code and Python packages are refreshed, existing state is kept unless a
# new --state archive is given.
set -euo pipefail

CODE="" STATE_TGZ="" ENV_FILE="" TAILSCALE=0
while [[ $# -gt 0 ]]; do
  case "$1" in
    --code) CODE="$2"; shift 2 ;;
    --state) STATE_TGZ="$2"; shift 2 ;;
    --env) ENV_FILE="$2"; shift 2 ;;
    --tailscale) TAILSCALE=1; shift ;;
    *) echo "unknown option $1"; exit 2 ;;
  esac
done
[[ $EUID -eq 0 ]] || { echo "run with sudo"; exit 1; }
[[ -f "$CODE" ]] || { echo "--code archive missing"; exit 1; }

APP=/opt/autobot/app
VENV=/opt/autobot/venv
STATE=/var/lib/autobot/state
USER_=autobot

echo "== packages"
export DEBIAN_FRONTEND=noninteractive
apt-get update -qq
apt-get install -y -qq python3 python3-venv python3-pip ca-certificates curl tar >/dev/null

echo "== user and folders"
id -u "$USER_" >/dev/null 2>&1 || useradd --system --home /opt/autobot --shell /usr/sbin/nologin "$USER_"
mkdir -p "$APP" "$STATE"

echo "== swap (small machines need it for model training)"
MEM_MB=$(awk '/MemTotal/ {print int($2/1024)}' /proc/meminfo)
if [[ $MEM_MB -lt 4000 && ! -f /swapfile ]]; then
  fallocate -l 4G /swapfile && chmod 600 /swapfile && mkswap /swapfile >/dev/null && swapon /swapfile
  echo "/swapfile none swap sw 0 0" >> /etc/fstab
fi

echo "== code"
command -v systemctl >/dev/null && systemctl stop autobot autobot-dashboard 2>/dev/null || true
rm -rf "$APP.new" && mkdir -p "$APP.new"
tar --no-same-owner -xzf "$CODE" -C "$APP.new"
[[ -f "$APP/.env" ]] && cp -p "$APP/.env" "$APP.new/.env"
rm -rf "$APP.old" && { [[ -d "$APP" ]] && mv "$APP" "$APP.old" || true; } && mv "$APP.new" "$APP"

if [[ -n "$ENV_FILE" && -f "$ENV_FILE" ]]; then
  cp "$ENV_FILE" "$APP/.env"
fi
touch "$APP/.env"

echo "== state"
if [[ -n "$STATE_TGZ" && -f "$STATE_TGZ" ]]; then
  rm -rf "$STATE.prev" && { [[ -d "$STATE" ]] && mv "$STATE" "$STATE.prev" || true; }
  mkdir -p "$STATE" && tar --no-same-owner -xzf "$STATE_TGZ" -C "$STATE"
  rm -f "$STATE"/*.pid "$STATE"/daemon_status.json
fi
chown -R "$USER_:$USER_" /opt/autobot /var/lib/autobot
chmod 600 "$APP/.env"

echo "== python environment"
[[ -x "$VENV/bin/python" ]] || python3 -m venv "$VENV"
"$VENV/bin/pip" install -q --upgrade pip
"$VENV/bin/pip" install -q -r "$APP/requirements-autobot.txt"
chown -R "$USER_:$USER_" "$VENV"

# Use every core the machine has, but keep ~600 MB of memory per worker.
CPUS=$(nproc)
WORKERS=$(( MEM_MB / 600 )); [[ $WORKERS -gt $CPUS ]] && WORKERS=$CPUS; [[ $WORKERS -lt 1 ]] && WORKERS=1
[[ $WORKERS -gt 12 ]] && WORKERS=12

if [[ $TAILSCALE -eq 1 ]]; then
  echo "== tailscale (private network so your phone/laptop can open the dashboard)"
  command -v tailscale >/dev/null || curl -fsSL https://tailscale.com/install.sh | sh
  if ! tailscale ip -4 >/dev/null 2>&1; then
    echo ">>> Open the link below on your phone or PC to add this server to your Tailscale account:"
    tailscale up
  fi
  TS_IP=$(tailscale ip -4 | head -1)
  if ! grep -q '^AUTOBOT_DASH_PASSWORD=' "$APP/.env"; then
    echo "AUTOBOT_DASH_PASSWORD=$(head -c 24 /dev/urandom | base64 | tr -dc 'A-Za-z0-9' | head -c 20)" >> "$APP/.env"
  fi
  sed -i '/^AUTOBOT_DASH_HOST=/d' "$APP/.env"
  echo "AUTOBOT_DASH_HOST=$TS_IP" >> "$APP/.env"
fi

if [[ ! -d /run/systemd/system ]]; then          # containers / test machines
  echo "== no systemd here: start manually with"
  echo "   sudo -u $USER_ env AUTOBOT_STATE=$STATE AUTOBOT_WORKERS=$WORKERS $VENV/bin/python -m autobot.daemon"
  exit 0
fi

echo "== services"
cat > /etc/systemd/system/autobot.service <<EOF
[Unit]
Description=Autobot MES/MNQ research, paper and live trading daemon
After=network-online.target
Wants=network-online.target

[Service]
User=$USER_
WorkingDirectory=$APP
Environment=AUTOBOT_STATE=$STATE
Environment=AUTOBOT_WORKERS=$WORKERS
Environment=PYTHONUNBUFFERED=1
ExecStart=$VENV/bin/python -m autobot.daemon
Restart=always
RestartSec=30
KillMode=control-group
TimeoutStopSec=60

[Install]
WantedBy=multi-user.target
EOF

cat > /etc/systemd/system/autobot-dashboard.service <<EOF
[Unit]
Description=Autobot dashboard (read-only)
After=network-online.target tailscaled.service

[Service]
User=$USER_
WorkingDirectory=$APP
Environment=AUTOBOT_STATE=$STATE
ExecStart=$VENV/bin/python -m autobot.dashboard
Restart=always
RestartSec=10

[Install]
WantedBy=multi-user.target
EOF

systemctl daemon-reload
systemctl enable --now autobot autobot-dashboard >/dev/null
sleep 5
systemctl --no-pager --lines=0 status autobot autobot-dashboard | grep -E "Loaded|Active"

echo
echo "Autobot is installed and running ($WORKERS research workers on $CPUS cores, ${MEM_MB} MB RAM)."
echo "State: $STATE    Code: $APP    Logs: $STATE/daemon.log, research.log"
if [[ $TAILSCALE -eq 1 ]]; then
  echo "Dashboard (from any device on your Tailscale): http://$TS_IP:8765"
  echo "Dashboard password: $(grep '^AUTOBOT_DASH_PASSWORD=' "$APP/.env" | cut -d= -f2)"
else
  echo "Dashboard: from your PC run deploy\\open_dashboard.ps1 (SSH tunnel)."
fi
