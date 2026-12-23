#!/bin/bash
set -eu
: "${MONITOR_TUNNEL_CONFIG:?Set an external cloudflared configuration file}"
: "${MONITOR_TUNNEL_NAME:?Set the tunnel name}"
while true; do
  cloudflared tunnel --config "$MONITOR_TUNNEL_CONFIG" run "$MONITOR_TUNNEL_NAME" || true
  echo "$(date -Is) tunnel exited, restarting in 5s"
  sleep 5
done
