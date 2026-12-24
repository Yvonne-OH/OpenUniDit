#!/bin/bash
while true; do
  cloudflared tunnel --config /root/train-monitor/config.yml run train-monitor >> /root/train-monitor/tunnel.log 2>&1
  echo "$(date -Is) tunnel exited, restarting in 5s" >> /root/train-monitor/tunnel.log
  sleep 5
done
