#!/bin/bash
# 训练监控：本地静态服务 + Cloudflare Tunnel + 数据定时重算 的统一启动脚本
set -e
DIR=/root/train-monitor
MON=/home/jovyan/pfs/users/zhanqian.wu/code/model_exp/monitor
mkdir -p "$DIR"

# 1) 本地静态服务
if [ -f "$DIR/serve.pid" ] && kill -0 "$(cat $DIR/serve.pid)" 2>/dev/null; then
  echo "静态服务已在运行 pid=$(cat $DIR/serve.pid)"
else
  cd "$MON"
  nohup python3 -m http.server 18080 --bind 127.0.0.1 > "$DIR/serve.log" 2>&1 &
  echo $! > "$DIR/serve.pid"
  echo "静态服务启动 pid=$(cat $DIR/serve.pid)"
fi

# 2) Tunnel 守护
if [ -f "$DIR/tunnel.pid" ] && kill -0 "$(cat $DIR/tunnel.pid)" 2>/dev/null; then
  echo "tunnel 守护已在运行 pid=$(cat $DIR/tunnel.pid)"
else
  nohup "$DIR/run-tunnel.sh" > /dev/null 2>&1 &
  echo $! > "$DIR/tunnel.pid"
  echo "tunnel 守护启动 pid=$(cat $DIR/tunnel.pid)"
fi

# 3) 数据定时重算（每 60 秒）
if [ -f "$DIR/update.pid" ] && kill -0 "$(cat $DIR/update.pid)" 2>/dev/null; then
  echo "数据循环已在运行 pid=$(cat $DIR/update.pid)"
else
  nohup bash -c "while true; do python3 $MON/update.py >> $DIR/update.log 2>&1; sleep 60; done" > /dev/null 2>&1 &
  echo $! > "$DIR/update.pid"
  echo "数据循环启动 pid=$(cat $DIR/update.pid)"
fi
