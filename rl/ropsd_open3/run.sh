#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")"
source env.sh
trap 'echo "$(date) exit=$? line=$LINENO"' EXIT
[[ "$JUPYTER_URL" == */dv-6445761e/* ]]
for f in STOP ../STOP ../../STOP_FP8 COMPLETE; do test ! -e "$f"; done
exec 7>>../single.lock; flock -n 7
exec 8>>../../extend/single.lock; flock -n 8
exec 9>>../../train.lock; flock -n 9
test "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | grep -cx 0)" = 8
test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"
export LOCKOWNER=$$ NCCL_IB_DISABLE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
echo $$ > supervisor.pid
date; echo "locked $$"
python -B -u -m torch.distributed.run --standalone --nproc-per-node=8 --max-restarts=0 \
  --log-dir "$PWD/logs/torch" --redirects 3 train.py "${1:-60}"
