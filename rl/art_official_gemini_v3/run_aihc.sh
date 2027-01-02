#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")"
export PATH=/home/jovyan/pfs/users/zhanqian.wu/env/gwp/bin:$PATH
export LD_LIBRARY_PATH=/usr/lib/x86_64-linux-gnu:${LD_LIBRARY_PATH:-}
export PYTHONPATH=$PWD:/home/jovyan/pfs/users/zhanqian.wu/code/model_exp
export OMP_NUM_THREADS=2 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONDONTWRITEBYTECODE=1
export NCCL_IB_DISABLE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

mkdir -p checkpoints eval logs/torch logs/swanlog logs/judge_cache
test ! -e STOP
test ! -e COMPLETE
echo "JOB_START $(date '+%F %T') host=$(hostname)" | tee -a logs/job.log
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader | tee -a logs/job.log

python -B -u -m torch.distributed.run --standalone --nproc-per-node="$(nvidia-smi --query-gpu=index --format=csv,noheader | wc -l | tr -d " ")" --max-restarts=0 \
  --log-dir "$PWD/logs/torch" --redirects 3 train_art_gemini_v3.py "${1:-80}" 2>&1 | tee -a logs/job.log
