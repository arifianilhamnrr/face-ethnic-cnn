#!/usr/bin/env bash
# Helper: Jalankan Gradio app + Cloudflare Tunnel untuk domain cnn.arnr.dev
set -e

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_DIR"

echo "=== [1/2] Starting Gradio CNN App on port 7860 ==="
source /root/.venv/bin/activate || true

# Stop old processes if PIDs known
if [ -f .gradio.pid ]; then
  kill "$(cat .gradio.pid)" 2>/dev/null || true
  rm -f .gradio.pid
fi
if [ -f .tunnel.pid ]; then
  kill "$(cat .tunnel.pid)" 2>/dev/null || true
  rm -f .tunnel.pid
fi

# Start Gradio (uses the code that already binds 0.0.0.0:7860)
nohup python app/gradio_app.py --port 7860 > gradio.log 2>&1 &
GR_PID=$!
echo $GR_PID > .gradio.pid
echo "Gradio PID: $GR_PID (log: gradio.log)"

# Wait for Gradio to be ready
sleep 5
echo "Gradio should be up."

echo ""
echo "=== [2/2] Starting Cloudflare Tunnel (token for cnn.arnr.dev) ==="
CF_TOKEN="<SECRET_REMOVED>"

# cloudflared binary we installed earlier
CF_BIN="/usr/local/bin/cloudflared"

nohup "$CF_BIN" tunnel --token "$CF_TOKEN" run > cloudflared.log 2>&1 &
TUNNEL_PID=$!
echo $TUNNEL_PID > .tunnel.pid
echo "Tunnel PID: $TUNNEL_PID (log: cloudflared.log)"

echo ""
echo "✅ Done!"
echo "   Web app should be reachable at: https://cnn.arnr.dev"
echo "   (CF provides the domain + full SSL/TLS)"
echo ""
echo "Useful commands:"
echo "   tail -n 50 -f gradio.log"
echo "   tail -n 50 -f cloudflared.log"
echo "   kill $(cat .gradio.pid)   # stop gradio"
echo "   kill $(cat .tunnel.pid)   # stop tunnel"
echo ""
