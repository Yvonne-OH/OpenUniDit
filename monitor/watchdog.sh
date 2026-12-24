#!/bin/bash
# 训练监控统一守护：每分钟检查 静态服务 / 隧道守护 / 数据更新循环，掉线自动拉起。
DIR=/root/train-monitor
MON=/home/jovyan/pfs/users/zhanqian.wu/code/model_exp/monitor
LOG=$DIR/watchdog.log
mkdir -p "$DIR"

while true; do
  ts=$(date '+%F %T')

  # 1) 本地静态服务（127.0.0.1:18080）
  if ! curl -s -o /dev/null --max-time 5 http://127.0.0.1:18080/index.html; then
    echo "$ts restart http.server" >> "$LOG"
    ( cd "$MON" && nohup python3 -m http.server 18080 --bind 127.0.0.1 >> "$DIR/serve.log" 2>&1 & echo $! > "$DIR/serve.pid" )
  fi

  # 2) 隧道守护循环（run-tunnel.sh）
  tpid=$(cat "$DIR/tunnel.pid" 2>/dev/null || echo 0)
  if ! ( kill -0 "$tpid" 2>/dev/null && grep -q "run-tunnel" "/proc/$tpid/cmdline" 2>/dev/null ); then
    echo "$ts restart tunnel wrapper" >> "$LOG"
    nohup "$DIR/run-tunnel.sh" >/dev/null 2>&1 &
    echo $! > "$DIR/tunnel.pid"
  fi

  # 3) 数据更新循环（每分钟重算 metrics.json）
  upid=$(cat "$DIR/update.pid" 2>/dev/null || echo 0)
  if ! ( kill -0 "$upid" 2>/dev/null && grep -q "update.py" "/proc/$upid/cmdline" 2>/dev/null ); then
    echo "$ts restart update loop" >> "$LOG"
    nohup bash -c "while true; do python3 $MON/update.py >> $DIR/update.log 2>&1; sleep 60; done" >/dev/null 2>&1 &
    echo $! > "$DIR/update.pid"
  fi

  sleep 60
done
