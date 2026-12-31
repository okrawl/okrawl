#!/usr/bin/env bash
# OKrawl VPS setup (Ubuntu 22.04 / 24.04, run as root)
#   1) Copy this folder to the server, e.g. scp -r okrawl root@SERVER_IP:/root/
#   2) cd /root/okrawl && bash deploy/setup.sh
set -euo pipefail

APP_DIR=/opt/okrawl
DATA_DIR=/var/lib/okrawl
SRC_DIR="$(cd "$(dirname "$0")/.." && pwd)"

echo "==> System packages"
apt-get update -y
apt-get install -y python3 python3-venv python3-pip debian-keyring debian-archive-keyring apt-transport-https curl ufw

echo "==> Caddy (automatic HTTPS)"
if ! command -v caddy >/dev/null; then
  curl -1sLf 'https://dl.cloudsmith.io/public/caddy/stable/gpg.key' | gpg --dearmor -o /usr/share/keyrings/caddy-stable-archive-keyring.gpg
  curl -1sLf 'https://dl.cloudsmith.io/public/caddy/stable/debian.deb.txt' > /etc/apt/sources.list.d/caddy-stable.list
  apt-get update -y && apt-get install -y caddy
fi

echo "==> User and folders"
id okrawl >/dev/null 2>&1 || useradd --system --create-home --home-dir /home/okrawl --shell /usr/sbin/nologin okrawl
mkdir -p "$APP_DIR" "$DATA_DIR"
cp -r "$SRC_DIR"/. "$APP_DIR"/
rm -rf "$APP_DIR/.git"
rm -rf "$APP_DIR/data"
chown -R okrawl:okrawl "$APP_DIR" "$DATA_DIR"

echo "==> Python environment and Chromium"
sudo -u okrawl python3 -m venv "$APP_DIR/.venv"
sudo -u okrawl "$APP_DIR/.venv/bin/pip" install --upgrade pip
sudo -u okrawl "$APP_DIR/.venv/bin/pip" install -r "$APP_DIR/requirements.txt"
"$APP_DIR/.venv/bin/python" -m playwright install-deps chromium
sudo -u okrawl "$APP_DIR/.venv/bin/python" -m playwright install chromium

echo "==> Settings file"
if [ ! -f /etc/okrawl.env ]; then
  cp "$APP_DIR/deploy/okrawl.env.example" /etc/okrawl.env
fi
# root only: systemd reads it as root for each service (EnvironmentFile), so the okrawl user never needs to.
# Applied on every run, so an update also fixes a file made with older, looser permissions.
chown root:root /etc/okrawl.env && chmod 600 /etc/okrawl.env

echo "==> Services"
cp "$APP_DIR"/deploy/okrawl-*.service "$APP_DIR"/deploy/okrawl-*.timer /etc/systemd/system/
cp "$APP_DIR/deploy/Caddyfile" /etc/caddy/Caddyfile
systemctl daemon-reload
systemctl enable --now okrawl-web okrawl-crawler okrawl-chain.timer okrawl-rewards.timer
systemctl restart okrawl-web okrawl-crawler   # picks up new code when the script is run again to update
systemctl reload caddy || systemctl restart caddy

echo "==> Firewall: SSH, HTTP and HTTPS only"
ufw allow OpenSSH && ufw allow 80/tcp && ufw allow 443/tcp
ufw --force enable

echo
echo "Setup complete. To check:"
echo "  systemctl status okrawl-crawler okrawl-web"
echo "  journalctl -u okrawl-crawler -f"
echo "  curl -s https://okrawl.fun/api/stats | head -c 300"
