#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
export CONFIG="${CONFIG:-${1:-configs/panda_video_overfit.yaml}}"
export MASTER_PORT="${MASTER_PORT:-29647}"
export GPUS="${GPUS:-8}"
gwp=/home/jovyan/pfs/users/zhanqian.wu/env/gwp
if [[ "${CONDA_PREFIX:-}" != "$gwp" && "$(command -v python || true)" != "$gwp/bin/python" ]]; then
  source /home/jovyan/pfs/users/zhanqian.wu/code/env/gwp.sh
fi
export PATH="$gwp/bin:$PATH"
# Catch broken PFS symlinks and short clips before initializing the 5B model.
"$gwp/bin/python" - "$CONFIG" <<'PY'
import os
import sys
import yaml
from data.datasets.panda_video_overfit import PandaVideoOverfitDataset

with open(sys.argv[1]) as f:
    cfg = yaml.safe_load(f)
ds = PandaVideoOverfitDataset(cfg["dataset"])
nodes = int(os.getenv("WORLD_SIZE", os.getenv("NNODES", "1"))) if (os.getenv("RANK") or os.getenv("NODE_RANK")) else 1
gpus = int(os.getenv("NPROC_PER_NODE", os.getenv("GPUS", "8")))
global_microbatch = nodes * gpus * cfg["training"]["batch_size_per_device"]
if global_microbatch < 1 or len(ds) % global_microbatch:
    raise ValueError(f"{len(ds)} clips must divide evenly into global microbatches of {global_microbatch}")
for idx in range(len(ds)):
    row = ds[idx]
    print(f"sample={row['sample_id']} CTHW={row['pixel_values'].shape} {row['image_path']}")
PY
exec bash scripts/train/train_giga_exp_stage_1_5b_qwen35_9b_tar.sh "$CONFIG"
