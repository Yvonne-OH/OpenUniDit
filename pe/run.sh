#!/usr/bin/env bash
set -eo pipefail
root=/home/jovyan/pfs/users/zhanqian.wu
here="$(cd "$(dirname "$0")" && pwd)"
exec 3>&1 1>&2
export PE_RESULT_FD=3
if [[ "${CONDA_PREFIX:-}" != "$root/env/gwp" ]]; then
    source "$root/code/env/gwp.sh"
fi
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES-0,1}"
exec "$root/env/qwen4-pe/bin/python" -u "$here/inference.py" "$@"
