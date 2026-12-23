#!/bin/bash
# 训练监控统一守护：每分钟检查 静态服务 / 隧道守护 / 数据更新循环，掉线自动拉起。
umask 077
MON=$(cd "$(dirname "$0")" && pwd)
DIR=${MONITOR_STATE_DIR:-"$HOME/.local/state/train-monitor"}
export DIR MON
: "${MONITOR_EXP_ROOT:?Set the experiment root (absolute path)}"
LOG=$DIR/watchdog.log
mkdir -p "$DIR"

while true; do
  ts=$(date '+%F %T')

  # 1) 本地静态服务（127.0.0.1:18080）
  if ! curl -s -o /dev/null --max-time 5 http://127.0.0.1:18080/index.html; then
    echo "$ts restart http.server" >> "$LOG"
    ( cd "$MON" || exit 1; nohup python3 -m http.server 18080 --bind 127.0.0.1 >> "$DIR/serve.log" 2>&1 & echo $! > "$DIR/serve.pid" )
  fi

  # 2) Optional tunnel
  if [ -n "${MONITOR_TUNNEL_CONFIG:-}" ] && [ -n "${MONITOR_TUNNEL_NAME:-}" ]; then
    tpid=$(cat "$DIR/tunnel.pid" 2>/dev/null || echo 0)
    if ! ( kill -0 "$tpid" 2>/dev/null && grep -q "run-tunnel" "/proc/$tpid/cmdline" 2>/dev/null ); then
      echo "$ts restart tunnel wrapper" >> "$LOG"
      nohup "$MON/run-tunnel.sh" >> "$DIR/tunnel.log" 2>&1 &
      echo $! > "$DIR/tunnel.pid"
    fi
  fi

  # 3) 数据更新循环（每分钟重算 metrics.json）
  upid=$(cat "$DIR/update.pid" 2>/dev/null || echo 0)
  if ! ( kill -0 "$upid" 2>/dev/null && grep -q "update.py" "/proc/$upid/cmdline" 2>/dev/null ); then
    echo "$ts restart update loop" >> "$LOG"
    nohup bash -c 'while true; do python3 "$MON/update.py" >> "$DIR/update.log" 2>&1; sleep 60; done' >/dev/null 2>&1 &
    echo $! > "$DIR/update.pid"
  fi

  sleep 60
done
