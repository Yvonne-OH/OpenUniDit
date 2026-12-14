#!/usr/bin/env bash
set -eo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
base=/home/jovyan/pfs/users/zhanqian.wu
source "$base/code/env/gwp.sh"
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
kernels="$base/env/gwp_qwen35_fast/lib/python3.12/site-packages"
if [[ -d "$kernels/fla" && -d "$kernels/causal_conv1d" ]]; then
    export PYTHONPATH="$kernels${PYTHONPATH:+:$PYTHONPATH}"
fi
exec 3>&1 1>&2
export PE_RESULT_FD=3 CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1}"
exec "$base/env/qwen4-pe/bin/python" -u "$here/expand.py" "$@"
