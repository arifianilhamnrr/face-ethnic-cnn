# Cloudflare Tunnel Setup - COMPLETE (cnn.arnr.dev)

## Tunnel Details (created & running)
- Tunnel Name: cnn-ethnic-classifier
- Tunnel ID: bcc05a64-a5c6-4933-b08e-66f28b9f9a4f
- Status: Connector running (multiple edge connections registered)
- Token saved securely in: .tunnel_token
- Helper restart script: scripts/run_named_tunnel.sh

## What was done
- Validated Account ID: d63ada033477b8f094345bda9dd0487f
- Used your cfat_ token (it worked for tunnel API operations)
- Created the named tunnel via Cloudflare API
- Started `cloudflared tunnel run --token ...` on the server
- Gradio app remains running on port 7860

## To activate https://cnn.arnr.dev NOW
Since you said "udah di update buat cfnya", go to the dashboard:

1. Cloudflare Dashboard → Zero Trust → Networks → Tunnels
2. Find and open the tunnel **cnn-ethnic-classifier**
3. Go to the **Public Hostnames** tab
4. Add / edit public hostname:
   - Subdomain: `cnn`
   - Domain: `arnr.dev`  (full: cnn.arnr.dev)
   - Service: HTTP
   - URL: `localhost:7860`
5. Save

Within 30-60 seconds, https://cnn.arnr.dev should proxy to your Gradio app with full Cloudflare SSL.

## Current access while configuring
The named tunnel is active but only serves configured hostnames.
Quick fallback was stopped. If you need a temp public URL, run:
  /usr/local/bin/cloudflared tunnel --url http://localhost:7860

## Restart tunnel later
cd /root/face-ethnic-cnn
./scripts/run_named_tunnel.sh

Or manually:
  kill $(cat .tunnel.pid) 2>/dev/null || true
  nohup /usr/local/bin/cloudflared tunnel run --token "$(cat .tunnel_token | cut -d= -f2-)" > cloudflared.log 2>&1 &
  echo $! > .tunnel.pid

## Gradio App
- Running on 0.0.0.0:7860
- Updated UI with 5 Etnis branding + cnn.arnr.dev mention
- Webcam + upload ready

Everything for CF side on the server is now using the proper named tunnel.
Just finish the Public Hostname in the dashboard and cnn.arnr.dev will be live.
