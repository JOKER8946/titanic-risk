#!/usr/bin/env bash
# EC2 bootstrap for the Titanic risk stack.
#
# Usage on a fresh Ubuntu 24.04 instance:
#   curl -sL <raw-url-of-this-file> -o setup.sh && bash setup.sh <your-repo-url>
# or after cloning:
#   bash deploy/ec2-setup.sh
#
# Safe to re-run.
set -euo pipefail

REPO_URL="${1:-}"
APP_DIR="$HOME/titanic-risk"

echo "==> 1/5  Swap (t2.micro has 1GB RAM; the build needs more)"
if ! swapon --show | grep -q /swapfile; then
  sudo fallocate -l 2G /swapfile
  sudo chmod 600 /swapfile
  sudo mkswap /swapfile
  sudo swapon /swapfile
  echo '/swapfile none swap sw 0 0' | sudo tee -a /etc/fstab >/dev/null
  echo "    2GB swap enabled"
else
  echo "    swap already present, skipping"
fi
free -h

echo "==> 2/5  Docker engine + compose plugin"
if ! command -v docker >/dev/null 2>&1; then
  sudo apt-get update -qq
  sudo apt-get install -y -qq docker.io docker-compose-v2 git
  sudo systemctl enable --now docker
  sudo usermod -aG docker "$USER"
  echo "    installed"
else
  echo "    docker already installed, skipping"
fi

echo "==> 3/5  Source"
if [ -d "$APP_DIR/.git" ]; then
  git -C "$APP_DIR" pull --ff-only
elif [ -n "$REPO_URL" ]; then
  git clone "$REPO_URL" "$APP_DIR"
else
  echo "    no repo URL given and $APP_DIR is not a git checkout" >&2
  exit 1
fi
cd "$APP_DIR"

echo "==> 4/5  Build and start (5-10 min on t2.micro, be patient)"
sudo docker compose up -d --build

echo "==> 5/5  Health check"
for i in $(seq 1 30); do
  if curl -sf http://localhost:8000/health >/dev/null; then break; fi
  sleep 5
done
curl -s http://localhost:8000/health || echo "    API not up yet - check: sudo docker compose logs api"

IP=$(curl -s --max-time 5 http://169.254.169.254/latest/meta-data/public-ipv4 || echo "<ec2-public-ip>")
cat <<EOF

Done.
  API docs   http://$IP:8000/docs
  Dashboard  http://$IP:8501

If either is unreachable, the security group is missing an inbound rule for
that port. Logs:  sudo docker compose logs -f
Stop:            sudo docker compose down
EOF
