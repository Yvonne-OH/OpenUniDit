set -eu
cd "$(dirname "$0")"
[[ "$JUPYTER_URL" == */dv-6445761e/* ]]
export PATH=/home/jovyan/pfs/users/zhanqian.wu/env/gwp/bin:$PATH
export LD_LIBRARY_PATH=/usr/lib/x86_64-linux-gnu:${LD_LIBRARY_PATH:-}
export PYTHONPATH=$PWD:/home/jovyan/pfs/users/zhanqian.wu/code/model_exp
export OMP_NUM_THREADS=2 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONDONTWRITEBYTECODE=1
