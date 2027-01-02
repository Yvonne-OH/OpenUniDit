#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/../.."
gwp=/home/jovyan/pfs/users/zhanqian.wu/env/gwp
# The platform's conda subprocess can print plugin banners into its activation output.
# Reuse an outer gwp setup, including when the wrapper selected it through PATH.
if [[ "${CONDA_PREFIX:-}" != "$gwp" && "$(command -v python || true)" != "$gwp/bin/python" ]]; then
  source /home/jovyan/pfs/users/zhanqian.wu/code/env/gwp.sh || {
    echo "Failed to initialize gwp" >&2
    exit 1
  }
fi
export PATH="$gwp/bin:$PATH"
export PYTHON_EXEC="$gwp/bin/python"
config="$(dirname "$PWD")/configs/stage_1_5b_qwen35_9b_tar_7hd_copy17.yaml"
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$PWD:$PWD/thirdparty:${PYTHONPATH:-}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}" MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
export NCCL_DEBUG="${NCCL_DEBUG:-WARN}" PYTORCH_ALLOC_CONF="${PYTORCH_ALLOC_CONF:-expandable_segments:True,garbage_collection_threshold:0.6}"
export YISU_IMAGE_TIMEOUT_SECONDS=48 YISU_IMAGE_SAMPLE_TIMEOUT_SECONDS=120
export YISU_IMAGE_PERSISTENT_DECODER="${YISU_IMAGE_PERSISTENT_DECODER:-1}"
export YISU_TAR_MAX_OPEN_FILES="${YISU_TAR_MAX_OPEN_FILES:-8}"
# Decoder IPC stays on node-local storage, never the shared training output dir.
export YISU_IMAGE_TMP_DIR="${YISU_IMAGE_TMP_DIR:-/tmp/giga-image-decode-${UID}}"
mkdir -p "$YISU_IMAGE_TMP_DIR"

# 与 stage_1_5b_qwen35_4b_mhc_tar.sh 一致：百度注入的 RANK 表示节点编号，WORLD_SIZE 表示节点数。
gpus=${NPROC_PER_NODE:-${GPUS:-8}}
rank=${RANK:-${NODE_RANK:-}}
if [[ -n "$rank" ]]; then
  nodes=${WORLD_SIZE:-${NNODES:-1}}
else
  nodes=1
  rank=0
fi
MASTER_ADDR=${MASTER_ADDR:-127.0.0.1}
port=${MASTER_PORT:-29545}

# CPU preflight also works on a login node. Ignore platform banners when reading output_dir.
preflight=$("$PYTHON_EXEC" - "$config" <<'PY' | grep -E '^/|^connections=|^inline=1$'
import json
import sys
from pathlib import Path
import yaml

from scripts.train.swanlab_config17 import load_config
cfg, inline = load_config(sys.argv[1])
if inline:
    print("inline=1")
del inline
tc = cfg["components"]["text_encoder"]
encoder = Path(tc["pretrained_path"])
manifest = json.loads((encoder / "download_manifest.json").read_text())
assert manifest["revision"] == tc["revision"], "9B encoder revision mismatch"
for name, size in manifest["files"].items():
    path = encoder / name
    assert path.is_file() and (size is None or path.stat().st_size == size), path
width = json.loads((encoder / "config.json").read_text())["text_config"]["hidden_size"]
assert cfg["model"]["text_dim"] == width == 4096
training = cfg["training"]

init = training.get("init_from")
if init is not None or training.get("initial_resume_from") is not None or training.get("resume_mode") != "state":
    raise ValueError("copy17 requires full state, no initialization")
assert all(type(training[k]) is bool for k in ("overlap_second_micro_cpu_plan", "async_snapshot_export"))
assert "api_key" not in cfg["logging"]["swanlab"]
assert not cfg["logging"]["swanlab"].get("new_run_on_restart")
out = Path(cfg["output_dir"])
assert out.is_absolute()
local_cache = out / "dataset_index_cache"
from cached185 import CachedSampler
from data.datasets.image_database import parse_bucket
import numpy as np
ds=cfg['dataset']
fast=cfg['fast_185']
plan=fast['plan']
order=Path(plan['path'])
assert order.is_relative_to(local_cache) and (order/'plan.json').is_file()
assert ds['buckets']==list(ds['bucket_sampling_weights']) and training['max_epochs']==1
assert training['data_cursor_start']==0 and training['init_from_strict'] and training['resume_mode']=='state' and init is None
assert training['mixed_precision']=='bf16' and training['bos_resume_policy']=='strict'
assert ds['bos_dataset']['async_prefetch']['mode']=='fixed_quota'
assert not ds.get('task_sample_weights') and cfg['model']['packed_dit']
assert cfg['ema']['enabled'] and cfg['ema']['sharded'] and cfg['ema']['dtype']=='float32'
assert fast['request_images_per_rank']==4
assert fast['legacy_micro_batch']==4 and fast['legacy_gradient_accumulation']==1
assert all(p['micro_batch']==2 for p in fast['profiles'].values())
opts=ds['bos_dataset']['async_prefetch']
assert opts['fixed_quota_node_download'] and opts['decode_window']==24 and not opts['ordered_lookahead']
assert fast['legacy_overlap_comm'] and training['resume_optimizer'] and training['resume_lr_scheduler']
assert cfg['distributed']['zero_optimization']['reduce_bucket_size']==256000000 and training['manual_gc_interval']==500
assert opts['pfs_start8']['size']==2000 and training['ready_min_batches']==2
assert 'communication' not in fast and 'comm_base_only' not in fast
assert opts['ready_tag_span']==256 and opts['ready_switch'] and not opts['pfs_backfill']
assert training['checkpointing_steps']==2000
assert opts['lookahead_batches']==256 and opts['bos_io_window']==64 and opts['split_ready_batches']==dict(bos=24,pfs=24) and opts['transient_cooldown_cycles']==1 and opts['download_concurrency_per_node']==48
from data.datasets.large185 import LargeImages
large=LargeImages(ds['bos_dataset']['large_images_185'])
assert len(large.rows)==597
assert opts['rescue_after_ms']==30000
from data.datasets.reserve185 import Reserve
assert Reserve(ds['bos_dataset']['reserve185'],0).capacity >= 128
assert opts['download_concurrency_per_node']==48 and training['ready_min_batches']<=4
for k,v in fast['profiles'].items():
    assert tuple(parse_bucket(k))==(v['width'],v['height']) and v['micro_batch']*v['gradient_accumulation']==4
root=order.parent
off=np.load(root/'bucket_off.npy')
data=np.load(root/'bucket_vals.npy',mmap_mode='r')
pools={k:data[a:b] for k,a,b in zip(ds['buckets'],off,off[1:])}
sampler=CachedSampler(pools,plan=plan,batch_size=4,bucket_batch_sizes=dict.fromkeys(pools,4),
                      rank=0,world_size=cfg['distributed']['world_size'],seed=cfg['seed'],
                      weights=ds['bucket_sampling_weights'],drop_last=True)
print(f"Validated plan: {len(sampler)} updates, {sampler.quotas}",file=sys.stderr)
if cfg["dataset"].get("freeze_index_signature", False):
    # Frozen mode must continue to reject absent or incomplete copied caches.
    cache = Path(cfg["dataset"]["index_cache_dir"]).resolve(strict=True)
    assert all(any(cache.glob(f"signature_{kind}_*.json")) for kind in ("tar", "t2i")), cache
    if not local_cache.is_dir():
        raise RuntimeError(f"Missing copied index cache at {local_cache}")
else:
    # A new data branch builds its own mmap index; never copy or link the old
    # output's cache just to satisfy preflight.
    assert local_cache.is_dir()
    print(f"Mutable dataset index: load/build in {local_cache}", file=sys.stderr)
assert out.is_dir()
connections = cfg.get("distributed", {}).get("cuda_device_max_connections")
if connections is not None:
    if type(connections) is not int or not 1 <= connections <= 32:
        raise ValueError("cuda_device_max_connections must be an integer in [1, 32]")
    print(f"connections={connections}")
print(out)
PY
)
output=$(printf '%s\n' "$preflight" | grep '^/' | tail -1)
# Set before torchrun starts workers, including when the platform exports 1.
if [[ "$preflight" == *connections=* ]]; then
  export CUDA_DEVICE_MAX_CONNECTIONS=$(printf '%s\n' "$preflight" | sed -n 's/^connections=//p')
  echo "CUDA_DEVICE_MAX_CONNECTIONS=$CUDA_DEVICE_MAX_CONNECTIONS"
fi
if [[ "${GIGA_CHECK_ONLY:-0}" == 1 ]]; then
  echo "9B encoder, checkpoint and index cache configuration validated: $output"
  exit 0
fi

export GIGA_NODE_RANK="$rank"
export GIGA_RUN_LOG_DIR="$output/logs/${GIGA_RUN_ID:-multi_${MASTER_ADDR}_${port}}"
# A running pre-upgrade guard reopens this script on every recovery attempt.
# It has no static flag, so its retries use the ordered ib_members.json too.
if [[ -n "${IB_GUARD_CHILD:-}" && "${IB_GUARD_STATIC:-1}" == 1 ]]; then
  cmd=("$PYTHON_EXEC" scripts/train/ib_static.py)
else
  cmd=("$PYTHON_EXEC" -m torch.distributed.run --nnodes "$nodes" --nproc_per_node "$gpus" --node_rank "$rank"
       --master_addr "$MASTER_ADDR" --master_port "$port")
fi
cmd+=(scripts/train/train_giga_exp.py --config "$config")
if [[ "${GIGA_DRY_RUN:-0}" == 1 ]]; then
  printf '%q ' "${cmd[@]}"
  printf '\n'
  exit 0
fi

# Inline keys are installed inside each rank, never printed or passed as argv.
if [[ "$preflight" == *inline=1* ]]; then
  unset SWANLAB_API_KEY
else
  : "${SWANLAB_API_KEY:?copy17 requires SwanLab credentials}"
fi
driver=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | sed -n '1p')
libcuda="/usr/lib/x86_64-linux-gnu/libcuda.so.$driver"
if [[ -f "$libcuda" ]]; then
  export LD_PRELOAD="$libcuda${LD_PRELOAD:+:$LD_PRELOAD}"
fi
# Keep Triton compilation traffic off shared PFS.
export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-/tmp/giga_qwen35_9b_tar_${UID}/triton}"
export TORCHINDUCTOR_CACHE_DIR="${TORCHINDUCTOR_CACHE_DIR:-/tmp/giga_qwen35_9b_tar_${UID}/inductor}"
# Detect an interactive terminal before tee turns the worker's stderr into a pipe.
if [[ -t 1 && "${TERM:-}" != dumb ]]; then
  export GIGA_DATA_COLOR="${GIGA_DATA_COLOR:-always}"
fi
mkdir -p "$GIGA_RUN_LOG_DIR" "$TRITON_CACHE_DIR" "$TORCHINDUCTOR_CACHE_DIR"
printf 'Launching %s node(s), %s GPU(s)/node, node rank %s with %s\n' "$nodes" "$gpus" "$rank" "$PYTHON_EXEC"
"${cmd[@]}" 2>&1 | tee -a "$GIGA_RUN_LOG_DIR/console.node-$rank.log"
