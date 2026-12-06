#!/usr/bin/env bash
# stage_1 5B (Qwen3.5-9B 冻结文本编码器 + dense DiT) 本地权重推理入口: 与
# train_giga_exp_stage_1_5b_qwen35_9b_tar.sh / configs/stage_1_5b_qwen35_9b_tar.yaml 配套。
# checkpoint 缺省取 <config output_dir>/checkpoints/weights 下 step 最大的 step-*.safetensors;
# 若该 run 尚无本地权重 (如 giga_dataset_20261201 新分支), 回退到 config training.init_from
# 指向的继承权重。prompt 清单/采样循环全部复用 infer_giga_exp.sh。
# 用法: bash infer_giga_exp_5b_qwen35_9b.sh
# 可选环境变量 (透传 infer_giga_exp.sh: GPU/BATCH_SIZE/STEPS/CFGS/SHIFTS/HEIGHT/WIDTH 均生效):
#   USE_PE=1    使用 PE 扩写三组提示词。默认新建独立输出目录。
#   CONFIG      模型配置      (默认 <model_exp>/configs/stage_1_5b_qwen35_9b_tar.yaml)
#   CHECKPOINT  显式指定权重  (缺省: output_dir 最新 step-*, 否则 training.init_from)
#   OUTPUT_DIR  推理输出目录  (缺省 <model_exp>/outputs/pretrain_5b_qwen35_9b/<ckpt 名>)
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"

# ── conda 环境 (推理依赖: torch/transformers/diffusers, 与 infer_giga_exp_bos.sh 一致) ──
source /home/jovyan/pfs/users/zhanqian.wu/code/env/gwp.sh

# CUDA 803 修复: 预加载与驱动同版本的 libcuda (与 train_giga_exp_stage_1_wan5b_tar.sh 一致)
DRIVER_VER="$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | sed -n '1p')"
LIBCUDA="/usr/lib/x86_64-linux-gnu/libcuda.so.${DRIVER_VER}"
if [[ -f "$LIBCUDA" && ":${LD_PRELOAD:-}:" != *":$(basename "$LIBCUDA"):*" ]]; then
  export LD_PRELOAD="${LD_PRELOAD:+${LD_PRELOAD}:}${LIBCUDA}"
fi

CONFIG="${CONFIG:-${ROOT}/configs/stage_1_5b_qwen35_9b_tar.yaml}"

# ── 解析 checkpoint (与 infer_giga_exp.sh 同一逻辑, 提前到此以拼输出目录) ──
# 启动时一次性选定, 避免推理期间训练写入新权重导致各 prompt 组对比不一致。
# grep '^/' 过滤平台 ftelasticagent 钩子向 stdout 打印的提示行。
CKPT_PATH="$(python - "$ROOT" "$CONFIG" "${CHECKPOINT:-}" <<'PY' | grep '^/'
import sys
from pathlib import Path
import yaml
root, config, checkpoint = sys.argv[1:]
config = Path(config)
if not config.is_absolute():
    config = Path(root) / config
cfg = yaml.safe_load(config.read_text())
if checkpoint:
    target = Path(checkpoint)
else:
    target = Path(cfg["output_dir"]) / "checkpoints" / "weights"
    if target.is_dir():
        candidates = list(target.glob("step-*.safetensors")) + list(target.glob("step-*.pt"))
        if candidates:
            target = max(candidates, key=lambda p: int(p.stem.split("-")[1]))
        else:
            # 新分支尚无本地权重: 回退到 training.init_from 指向的继承权重
            init_from = cfg.get("training", {}).get("init_from")
            if not init_from:
                raise FileNotFoundError(f"目录里没有 step-* 权重文件且 config 未配置 init_from: {target}")
            target = Path(init_from)
if not target.is_file():
    raise FileNotFoundError(f"权重不存在: {target}")
print(target.resolve())
PY
)"
CKPT_NAME="$(basename "$CKPT_PATH")"
CKPT_BASE="${CKPT_NAME%.*}"

# ── 输出目录: 与 stage_1 / XL / 5B 主实验区分, 单独放 outputs/pretrain_5b_qwen35_9b/<ckpt 名> ──
if [[ "${USE_PE:-0}" == 1 && -z "${OUTPUT_DIR:-}" ]]; then
  pe_parent="${ROOT}/outputs/pretrain_5b_qwen35_9b"
  mkdir -p "$pe_parent"
  OUTPUT_DIR="$(mktemp -d "${pe_parent}/${CKPT_BASE}_pe_$(date +%Y%m%d_%H%M%S)_XXXX")"
fi
OUTPUT_DIR="${OUTPUT_DIR:-${ROOT}/outputs/pretrain_5b_qwen35_9b/${CKPT_BASE}}"

# 训练 scheduler.validation_shift=3.0、验证 guidance=3.0: 采样默认对齐训练,
# 需要扫其它组合时用 SHIFTS/CFGS (空格分隔) 覆盖。
export SHIFTS="${SHIFTS:-3}"
export CFGS="${CFGS:-3 6 9}"

printf '5B(qwen35-9b) 推理: config=%s\ncheckpoint=%s (%s)\n输出目录=%s\n采样: shift=[%s] cfg=[%s] steps=%s size=%s\n' \
  "$CONFIG" "$CKPT_PATH" "$CKPT_NAME" "$OUTPUT_DIR" \
  "${SHIFTS}" "${CFGS}" "${STEPS:-40}" "${HEIGHT:-512}x${WIDTH:-512}"

export CONFIG CHECKPOINT="$CKPT_PATH" OUTPUT_DIR
exec bash "${SCRIPT_DIR}/infer_giga_exp.sh"
