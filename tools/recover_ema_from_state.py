#!/usr/bin/env python3
"""从 state/step-N 的 ema-rank 分片恢复完整 EMA safetensors。

背景: checkpoints/ema/step-*.safetensors 误删后，若 state/step-N/ 中仍有
ema-rank-XXXXX.safetensors（Zero2EMA sharded 保存，与 optim fp32 分片布局
完全一致），可按 zero_to_fp32.py 的合并协议离线还原，无需重跑训练。

用法:
    python3 recover_ema_from_state.py <state/step-N 目录> <输出 .safetensors>
        [--verify-weights <weights/latest.pt>]   # 数值校验（EMA 应≈weights）

原理:
    ema-rank-XXXXX.safetensors: 每个 rank 一份，keys 为分组序号 "0","1",..，
    值为该 rank 的 flat FP32 分片；metadata 含 spec(step/world/layout/decay)。
    合并 = 按 rank 顺序 cat -> 依 model_states 的 param_shapes 顺序展开
    (组间 offset 按 2*world_size 对齐)。非可训练参数(frozen/buffers)取自
    model_states，与 EMA 保存时 module.state_dict() 补充项等价。
"""

import json
import math
import sys
from collections import OrderedDict
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

PARAM_SHAPES = "param_shapes"
FROZEN_PARAM_SHAPES = "frozen_param_shapes"
FROZEN_PARAM_FRAGMENTS = "frozen_param_fragments"
SHARED_PARAMS = "shared_params"
BUFFERS = "buffers"


def load_ema_spec(state_dir: Path):
    with safe_open(state_dir / "ema-rank-00000.safetensors", framework="pt", device="cpu") as f:
        meta = f.metadata()
    spec = json.loads(meta["spec"])
    assert meta["rank"] == "0"
    return spec


def load_model_states(state_dir: Path):
    files = list(state_dir.glob("*model_states.pt"))
    assert len(files) == 1, f"expect 1 model_states file, got {files}"
    sd = torch.load(files[0], map_location="cpu", mmap=True, weights_only=False)
    shapes = sd[PARAM_SHAPES]          # list[OrderedDict[name -> shape]]，按参数组
    buffers = sd.get(BUFFERS, {})
    frozen_shapes = sd.get(FROZEN_PARAM_SHAPES, None)
    frozen_frags = sd.get(FROZEN_PARAM_FRAGMENTS, None)
    shared = sd.get(SHARED_PARAMS, [])
    print(f"model_states: {len(shapes)} param groups, "
          f"{sum(len(s) for s in shapes)} trainable params, "
          f"{len(buffers)} buffers, frozen={frozen_shapes is not None}")
    return shapes, buffers, frozen_shapes, frozen_frags, shared


def merge_ema_groups(state_dir: Path, world: int, num_groups: int):
    """逐 rank 流式读取，按组 cat 成完整 flat FP32 向量。"""
    groups = None
    for rank in range(world):
        path = state_dir / f"ema-rank-{rank:05d}.safetensors"
        with safe_open(path, framework="pt", device="cpu") as f:
            assert f.metadata()["rank"] == str(rank), f"rank mismatch in {path}"
            parts = [f.get_tensor(str(i)) for i in range(num_groups)]
        if groups is None:
            groups = [p.clone() for p in parts]
        else:
            for i in range(num_groups):
                groups[i] = torch.cat([groups[i], parts[i]], 0)
        if rank % 32 == 0 or rank == world - 1:
            print(f"  merged rank {rank + 1}/{world}")
    return groups


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("state_step_dir", type=Path)
    ap.add_argument("output", type=Path)
    ap.add_argument("--verify-weights", type=Path, default=None,
                    help="同 step 的纯权重 safetensors/pt 用于数值校验")
    args = ap.parse_args()

    state_dir: Path = args.state_step_dir
    spec = load_ema_spec(state_dir)
    world, step = spec["world"], spec["step"]
    print(f"spec: step={step} world={world} decay={spec['decay']} updates={spec['updates']}")

    shapes, buffers, frozen_shapes, frozen_frags, shared = load_model_states(state_dir)
    num_groups = len(shapes)

    print("merging EMA shards ...")
    flat_groups = merge_ema_groups(state_dir, world, num_groups)

    state_dict = OrderedDict()
    state_dict.update(buffers)
    if frozen_shapes:
        for name, shape in frozen_shapes.items():
            state_dict[name] = frozen_frags[name]

    align_to = 2 * world
    for shapes_g, flat in zip(shapes, flat_groups):
        offset = 0
        for name, shape in shapes_g.items():
            n = shape.numel()
            state_dict[name] = flat.narrow(0, offset, n).view(shape)
            offset += n
        offset = align_to * math.ceil(offset / align_to)
        if offset != align_to * math.ceil(flat.numel() / align_to):
            raise ValueError(f"offset {offset} != avail {flat.numel()} (aligned) — 布局不匹配")
    for pair in shared:
        if pair[1] in state_dict:
            state_dict[pair[0]] = state_dict[pair[1]]

    # 与原 export 一致：可训练参数转 bf16
    for name, t in list(state_dict.items()):
        if t.dtype == torch.float32:
            state_dict[name] = t.bfloat16()
    print(f"reconstructed {len(state_dict)} tensors")

    if args.verify_weights is not None:
        print("verifying against weights ...")
        from safetensors.torch import load_file
        ref = load_file(args.verify_weights)
        names = [n for n in state_dict if n in ref][:5]
        for n in names:
            a = state_dict[n].float().flatten()
            b = ref[n].float().flatten()
            cos = torch.nn.functional.cosine_similarity(a, b, dim=0).item()
            print(f"  {n}: cos={cos:.6f}")
            assert cos > 0.99, f"EMA 与权重差异过大，布局可能不匹配: {n}"

    semantic = {}
    latest_json = state_dir.parent / "weights" / "latest.json"
    if latest_json.is_file():
        semantic = json.loads(latest_json.read_text()).get("giga_semantic_metadata", {})

    meta = {"format": "pt", "step": str(step), "ema": json.dumps(spec, sort_keys=True),
            "giga_semantic_metadata": json.dumps(semantic, sort_keys=True)}
    out: Path = args.output
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(out.suffix + ".tmp")
    save_file(state_dict, str(tmp), metadata=meta)
    tmp.rename(out)
    print(f"saved: {out}")


if __name__ == "__main__":
    main()
