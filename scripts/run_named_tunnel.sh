#!/usr/bin/env bash
# Run the named Cloudflare Tunnel for cnn.arnr.dev
cd "$(dirname "$0")/.."

if [ -f .tunnel.pid ]; then
  kill $(cat .tunnel.pid) 2>/dev/null || true
fi

# Use the saved token or export TUNNEL_TOKEN before running
if [ -f .tunnel_token ]; then
  source .tunnel_token
fi

if [ -z "$TUNNEL_TOKEN" ]; then
  echo "Set TUNNEL_TOKEN or ensure .tunnel_token exists"
  exit 1
fi

echo "Starting tunnel cnn-ethnic-classifier..."
nohup /usr/local/bin/cloudflared tunnel run --token "$TUNNEL_TOKEN" > cloudflared.log 2>&1 &
echo $! > .tunnel.pid
echo "PID: $(cat .tunnel.pid)"
